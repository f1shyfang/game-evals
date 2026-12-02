"""Render instruction following and resource use from a saved live pilot."""

from .markdown_common import joined_values, number, table


def render_operating(report, game_name):
    shared = report.get("shared", report)
    game = next((game for game in shared.get("games", ()) if game.get("game") == game_name), {})
    scopes = []
    overall = game.get("operating") or shared.get("operating")
    if overall:
        scopes.append((("All seats", None, None), overall))
    for row in game.get("operating_by_model", ()):
        scopes.append(((row.get("model"), row.get("role"), row.get("partner")), row))
    return operating_tables(scopes)


def operating_tables(scopes, heading_level=2):
    heading = "#" * heading_level
    subheading = heading + "#"
    if not scopes:
        return f"{heading} Operating statistics\n\nOperating statistics were unavailable in this scoring pass."

    actions, requests, costs = [], [], []
    for scope, stats in scopes:
        first = stats.get("first_attempt_legality") or {}
        retry = stats.get("retry_recovery") or {}
        actions.append((
            *scope, first.get("denominator"), stats.get("first_attempt_legality_observed"),
            first.get("numerator"), number(first.get("rate")), retry.get("denominator"),
            stats.get("retry_legality_observed"), retry.get("numerator"), number(retry.get("rate")),
            stats.get("fallback_actions"), stats.get("fallback_games"),
        ))
        for stream in ("acting", "evaluator"):
            usage = stats.get(stream)
            if not usage:
                continue
            requests.append((
                *scope, stream, usage.get("requests"), usage.get("requests_with_attempts"),
                usage.get("attempts"), usage.get("retried_requests"),
                usage.get("invalid_forecast_requests") if stream == "evaluator" else None,
                joined_values(usage.get("returned_models")),
            ))
            costs.append((
                *scope, stream, usage.get("requests_with_complete_cost"),
                usage.get("cost_usd_attempts_reported"), number(usage.get("cost_usd"), 6),
                number(usage.get("cost_usd_per_request"), 6), joined_values(usage.get("pricing_basis")),
            ))
    identity = ("Model", "Role", "Partner")
    sections = [
        f"{heading} Operating statistics", f"{subheading} Action legality and engine moves",
        table((*identity, "Action requests", "First attempts assessed", "Legal first attempts",
               "First-attempt legal fraction", "Illegal first attempts", "Retries assessed",
               "Legal retries", "Recovery fraction", "Engine moves", "Games with engine moves"), actions),
    ]
    if requests:
        sections.extend([
            f"{subheading} Requests and retries",
            table((*identity, "Stream", "Requests", "Requests with attempts", "Attempts",
                   "Retried requests", "Requests with invalid forecasts", "Returned model IDs"), requests),
            f"{subheading} Inference cost",
            "Recorded cost includes priced attempts. Cost per request requires complete cost coverage.",
            table((*identity, "Stream", "Fully priced requests", "Priced attempts", "Recorded USD",
                   "USD per request", "Pricing basis"), costs),
        ])
    return "\n\n".join(sections)
