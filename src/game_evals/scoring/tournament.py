"""Field and mixed-lineup reports over frozen schedules and saved outcomes."""

from collections import defaultdict
from itertools import combinations, product

from ..games.hanabi.bot import BOT_VERSION
from ..games.hanabi.schedule import first_encounter_fields
from .metrics import average, clustered, index_rows, matched
from .pilot import outcome, outcome_summary, pilot_report
from .replay import BENCHMARK_MODELS


def _completed_scores(rows):
    return {(row["deal_id"], row.get("repeat", 1)): value
            for row in rows if (value := outcome(row)) is not None}


def _field_view(matchups, *, samples, seed):
    available = {
        matchup: _completed_scores(rows) for matchup, rows in matchups.items()
    }
    means = {name: average(values.values()) for name, values in available.items()}
    missing = [name for name, score in means.items() if score is None]
    common = set.intersection(*(set(values) for values in available.values())) if available else set()
    interval = clustered(
        ((key[0], average(values[key] for values in available.values())) for key in sorted(common)),
        samples=samples, seed=seed,
    )
    return {
        "eligible_matchups": list(matchups),
        "matchups_missing_completed_games": missing,
        "equal_matchup_score": None if missing else average(means.values()),
        "complete_deal_estimate": interval,
        "matchup_counts": [
            {
                "matchup": name,
                "scheduled_games": len(rows),
                "completed_games": len(available[name]),
                "excluded_games_from_interval": len(available[name]) - len(common),
                "score": means[name],
            }
            for name, rows in matchups.items()
        ],
    }


def _matching_hanabi_deals(rows):
    schedules = {}
    for row in rows:
        settings = tuple(row.get(field) for field in (
            "deal", "seed", "starting_seat", "rules_version", "playability_every",
            "prompt_version", "reasoning_effort", "settings_id", "hint_budget",
        ))
        deal_id = row["deal_id"]
        if deal_id in schedules and schedules[deal_id] != settings:
            raise ValueError(f"Hanabi deal or game settings changed on {deal_id!r}")
        schedules[deal_id] = settings
    return schedules


def _seat_view(rows_by_pair, candidate, partner, *, samples, seed):
    ordered = [(candidate, partner)]
    if candidate != partner:
        ordered.append((partner, candidate))
    rows_by_direction = [rows_by_pair.get(pair, ()) for pair in ordered]
    by_deal = [_completed_scores(rows) for rows in rows_by_direction]
    common = set.intersection(*(set(values) for values in by_deal))
    direction_means = [average(values.values()) for values in by_deal]
    outcome_estimate = clustered(
        ((key[0], average(values[key] for values in by_deal)) for key in sorted(common)),
        samples=samples, seed=seed,
    )
    return {
        "partner": partner,
        "ordered_pairs": [list(pair) for pair in ordered],
        "scheduled_games_by_direction": [len(rows) for rows in rows_by_direction],
        "completed_games_by_direction": [len(values) for values in by_deal],
        "score": average(direction_means) if None not in direction_means else None,
        "complete_deal_estimate": outcome_estimate,
    }, {key: average(values[key] for values in by_deal) for key in common}


def _across_partners(partners, paired, *, samples, seed):
    if not partners:
        common = set()
    else:
        common = set.intersection(*(set(paired[row["partner"]]) for row in partners))
    missing = [row["partner"] for row in partners if row["score"] is None]
    return {
        "eligible_partners": [row["partner"] for row in partners],
        "partners_missing_completed_directions": missing,
        "equal_partner_score": None if missing else average(row["score"] for row in partners),
        "complete_deal_estimate": clustered(
            ((key[0], average(paired[row["partner"]][key] for row in partners))
             for key in sorted(common)),
            samples=samples, seed=seed,
        ),
        "excluded_deals_by_partner": {
            row["partner"]: len(paired[row["partner"]]) - len(common) for row in partners
        },
    }


def _seat_difference(rows_by_pair, left, right, partner, left_scores, right_scores, **settings):
    def scores(candidate, seat):
        pair = (candidate, partner) if seat == 0 else (partner, candidate)
        return _completed_scores(rows_by_pair[pair])

    return {
        "left": left, "right": right, "partner": partner, "comparison": "left minus right",
        "by_seat": [
            {"candidate_seat": seat, **matched(scores(left, seat), scores(right, seat), **settings)}
            for seat in range(2)
        ],
        **matched(left_scores, right_scores, **settings),
    }


def _common_partner_scores(scores):
    common = set.intersection(*(set(values) for values in scores.values()))
    return {key: average(values[key] for values in scores.values()) for key in common}


def _bot_partner_comparison(paired, left, right, bot, partner, **settings):
    """Compare both candidates with the bot and a third model on identical setups."""
    common = (paired[left][bot].keys() & paired[right][bot].keys()
              & paired[left][partner].keys() & paired[right][partner].keys())
    comparisons = {}
    for control in (bot, partner):
        a, b = paired[left][control], paired[right][control]
        comparisons[control] = {
            **matched({key: a[key] for key in common}, {key: b[key] for key in common}, **settings),
            "left_setups_outside_common": len(a) - len(common),
            "right_setups_outside_common": len(b) - len(common),
        }
    bot_order = comparisons[bot]["ordering"]
    partner_order = comparisons[partner]["ordering"]
    agreement = "unresolved"
    if "unresolved" not in (bot_order, partner_order):
        agreement = "same_direction" if bot_order == partner_order else "opposite_directions"
    return {
        "left": left, "right": right, "bot": bot, "partner": partner,
        "comparison": "left minus right", "unit": "team points",
        "bot_difference": comparisons[bot], "partner_difference": comparisons[partner],
        "direction_agreement": agreement,
    }


def _first_encounter_report(rows_by_pair, ordered, candidates, split, **settings):
    partners = split["held_out_partners"]
    by_pair = {tuple(row["lineup"]): row for row in ordered}
    models, paired, field_scores = {}, {}, {}
    for candidate in candidates:
        matchups = []
        paired[candidate] = {}
        for partner in partners:
            summary, scores = _seat_view(rows_by_pair, candidate, partner, **settings)
            paired[candidate][partner] = scores
            matchups.append({
                "partner": partner,
                "by_seat": [
                    {"candidate_seat": seat, **by_pair[tuple(pair)]}
                    for seat, pair in enumerate(summary["ordered_pairs"])
                ],
                "seat_balanced_outcome": summary["complete_deal_estimate"],
                "unmatched_completed_games_by_seat": [
                    completed - len(scores) for completed in summary["completed_games_by_direction"]
                ],
            })
        common = _common_partner_scores(paired[candidate])
        field_scores[candidate] = common
        models[candidate] = {
            "partner_scores": matchups,
            "equal_partner_outcome": clustered(
                ((key[0], value) for key, value in sorted(common.items())), **settings,
            ),
            "partners_missing_matched_cases": [
                partner for partner in partners if not paired[candidate][partner]
            ],
            "excluded_matched_cases_by_partner": {
                partner: len(paired[candidate][partner]) - len(common) for partner in partners
            },
        }
    return {
        **split,
        "unit": "team points",
        "direction": "higher",
        "models": models,
        "paired_differences": [
            _seat_difference(rows_by_pair, left, right, partner,
                             paired[left][partner], paired[right][partner], **settings)
            for left, right in combinations(candidates, 2) for partner in partners
        ],
        "field_differences": [
            {"left": left, "right": right, "comparison": "left minus right",
             **matched(field_scores[left], field_scores[right], **settings)}
            for left, right in combinations(candidates, 2)
        ],
    }


def hanabi_tournament_report(games, *, requests=(), candidates=BENCHMARK_MODELS,
                             fixed_field=BENCHMARK_MODELS, current_field=None, bot=None,
                             first_encounter=None, model_versions=None, samples=2000, seed=0):
    """Report ordered seats, equal-weight cross-play, and paired bench comparisons."""
    games = list(games)
    requests = list(requests)
    candidates, fixed_field = tuple(candidates), tuple(fixed_field)
    current_field = candidates if current_field is None else tuple(current_field)
    settings = {"samples": samples, "seed": seed}
    deals = _matching_hanabi_deals(games)
    index_rows(games, lambda row: (row["deal_id"], row.get("repeat", 1), tuple(row["lineup"])))
    rows_by_pair = defaultdict(list)
    for row in games:
        if row["game"] != "hanabi" or len(row["lineup"]) != 2:
            raise ValueError("Hanabi tournaments require two-player Hanabi records")
        rows_by_pair[tuple(row["lineup"])].append(row)
    bot_versions = sorted({row["bot_version"] for row in games if row.get("bot_version")})
    if bot is None and len(bot_versions) == 1:
        bot = bot_versions[0]
    bot_ids = {bot, BOT_VERSION, *bot_versions}
    non_bot_models = tuple(model for model in candidates if model not in bot_ids)
    split = first_encounter_fields({
        **(first_encounter or {}), "format": "tournament", "models": non_bot_models,
    })
    tracked = tuple(dict.fromkeys((*candidates, *fixed_field, *current_field)))
    expected_pairs = set(product(tracked, repeat=2))
    if bot:
        expected_pairs.update((model, bot) for model in candidates)
        expected_pairs.update((bot, model) for model in candidates)
    ordered = [
        {"lineup": list(pair), **outcome_summary(rows_by_pair[pair], **settings)}
        for pair in sorted(expected_pairs | rows_by_pair.keys())
    ]
    summaries, paired = {}, {}
    for candidate in candidates:
        summaries[candidate], paired[candidate] = {}, {}
        partners = dict.fromkeys((candidate, *fixed_field, *current_field, *((bot,) if bot else ())))
        for partner in partners:
            summary, common = _seat_view(rows_by_pair, candidate, partner, **settings)
            summaries[candidate][partner] = summary
            paired[candidate][partner] = common
    fields = {"fixed_reference": fixed_field, "current": current_field}
    field_reports = {
        name: {
            "members": list(members),
            "models": {
                model: _across_partners(
                    [summaries[model][partner] for partner in members if model != partner],
                    paired[model], **settings,
                )
                for model in candidates
            },
        }
        for name, members in fields.items()
    }
    comparisons = [
        _seat_difference(rows_by_pair, left, right, partner,
                         paired[left][partner], paired[right][partner], **settings)
        for left, right in combinations(candidates, 2)
        for partner in dict.fromkeys([*fixed_field, *current_field, *((bot,) if bot else ())])
    ]
    report = {
        "game": "hanabi", "unit": "team points", "direction": "higher",
        "bootstrap": {"unit": "deal", **settings},
        "fields": field_reports,
        "model_versions": dict(model_versions or {}),
        "bot_versions": bot_versions,
        "deal_schedule": [
            {"deal_id": deal_id, "seed": values[1], "starting_seat": values[2],
             "rules_version": values[3], "hint_budget": values[8]}
            for deal_id, values in sorted(deals.items())
        ],
        "ordered_pairings": ordered,
        "candidate_partner_scores": [
            {"candidate": model, "format": "self_play" if model == partner else
             ("bot_control" if partner == bot else "cross_play"), **summary}
            for model, partners in summaries.items() for partner, summary in partners.items()
        ],
        "paired_differences": comparisons,
        "bot_partner_comparisons": [
            _bot_partner_comparison(paired, left, right, bot, partner, **settings)
            for left, right in combinations(non_bot_models, 2)
            for partner in dict.fromkeys((*fixed_field, *current_field))
            if bot and partner not in (left, right) and partner not in bot_ids
        ],
        "field_differences": [
            {
                "field": field, "left": left, "right": right, "comparison": "left minus right",
                "eligible_partners": partners,
                **_partner_difference(paired[left], paired[right], partners, **settings),
            }
            for field, members in fields.items() for left, right in combinations(candidates, 2)
            if (partners := [partner for partner in members if partner not in (left, right)])
        ],
        "measurements": pilot_report(games, requests=requests, models=candidates, **settings),
    }
    if split:
        entrants = tuple(model for model in non_bot_models if model not in split["held_out_partners"])
        report["first_encounter"] = _first_encounter_report(rows_by_pair, ordered, entrants, split, **settings)
    return report


def _partner_difference(left, right, partners, *, samples, seed):
    return matched(
        _common_partner_scores({partner: left[partner] for partner in partners}),
        _common_partner_scores({partner: right[partner] for partner in partners}),
        samples=samples, seed=seed,
    )


def field_report(games, *, fixed_field=BENCHMARK_MODELS, current_field=BENCHMARK_MODELS,
                 model_versions=None, samples=2000, seed=0):
    """Equal-weight arbitrary scheduled matchups, grouped by candidate, role and faction.

    Use normalized outcome records with explicit matchup_id, format and field_members.
    Fixed and current eligibility comes from the membership of the surrounding lineup.
    """
    games = list(games)
    fixed_field, current_field = tuple(fixed_field), tuple(current_field)
    index_rows(
        games, lambda row: (row["game"], row["candidate"], row.get("focal_role"),
                            row.get("faction"), row["matchup_id"], row["deal_id"],
                            row.get("repeat", 1)),
    )
    grouped = defaultdict(list)
    for row in games:
        grouped[row["game"], row["candidate"], row.get("focal_role"), row.get("faction")].append(row)
    settings = {"samples": samples, "seed": seed}
    reports = []
    for (game, candidate, role, faction), rows in grouped.items():
        per_matchup = defaultdict(list)
        for row in rows:
            per_matchup[row["matchup_id"]].append(row)
        for matchup, entries in per_matchup.items():
            membership = (entries[0]["format"], tuple(entries[0]["field_members"]))
            if any((row["format"], tuple(row["field_members"])) != membership for row in entries):
                raise ValueError(f"field membership varied within matchup {matchup!r}")
        fields = {}
        for field, members in (("fixed_reference", fixed_field), ("current", current_field)):
            eligible = {
                name: entries for name, entries in per_matchup.items()
                if entries[0]["format"] == "cross_play" and set(entries[0]["field_members"]) <= set(members)
            }
            fields[field] = {"members": list(members), **_field_view(eligible, **settings)}
        reports.append({
            "game": game, "candidate": candidate, "role": role, "faction": faction,
            "unit": "team points" if game == "hanabi" else "faction win fraction",
            "direction": "higher",
            "fields": fields,
            "matchups": [
                {"matchup": name, "format": rows[0]["format"],
                 "members": list(rows[0]["field_members"]), **outcome_summary(rows, **settings),
                 "first_encounter": outcome_summary(
                     [row for row in rows if row.get("first_encounter_held_out") is True], **settings,
                 )}
                for name, rows in sorted(per_matchup.items())
            ],
        })
    return {
        "fixed_reference": list(fixed_field), "current": list(current_field),
        "model_versions": dict(model_versions or {}),
        "bot_versions": sorted({row["bot_version"] for row in games if row.get("bot_version")}),
        "bootstrap": {"unit": "deal", **settings},
        "deal_schedule": [
            {field: row.get(field) for field in (
                "game", "game_id", "deal_id", "matchup_id", "seed", "rules_version",
                "lineup", "roles", "speaking_order", "focal_seat", "repeat",
            )}
            for row in games
        ],
        "results": reports,
    }


def avalon_tournament_report(games, *, requests=(), ballots=(), models=BENCHMARK_MODELS,
                             model_versions=None, samples=2000, seed=0):
    """Report each composition against its same-deal, seat-share-weighted references."""
    from ..games.avalon.outcomes import tournament_outcomes

    games = list(games)
    models = tuple(models)
    settings = {"samples": samples, "seed": seed}
    index_rows(games, lambda row: row["game_id"])
    matched_sets = defaultdict(list)
    for row in games:
        matched_sets[row["deal_id"], row["match_id"], row.get("repeat", 1)].append(row)
    for key, rows in matched_sets.items():
        first = rows[0]
        seats = set(first["compared_seats"])
        pair = first["model_pair"]
        assignments = set()
        for row in rows:
            fields = ("roles", "speaking_order", "faction", "model_pair", "opposition",
                      "opposing_roles", "compared_seats", "rules_version", "settings_id")
            if any(row.get(field) != first.get(field) for field in fields):
                raise ValueError(f"Avalon matching fields changed in {key!r}")
            fixed = [model for seat, model in enumerate(row["lineup"]) if seat not in seats]
            if fixed != list(first["opposition"]):
                raise ValueError(f"Avalon opposing seats changed in {key!r}")
            assignment = tuple(row["lineup"][seat] for seat in sorted(seats))
            composition = "".join(sorted("AB"[pair.index(model)] for model in assignment))
            if composition != row["composition"] or assignment in assignments:
                raise ValueError(f"invalid or repeated Avalon composition in {key!r}")
            assignments.add(assignment)
        if assignments != set(product(pair, repeat=len(seats))):
            raise ValueError(f"Avalon schedule must include all role rotations in {key!r}")
    winners = {row["game_id"]: row["winner"] for row in games if row["status"] == "complete"}
    return {
        "game": "avalon", "models": list(models), "model_versions": dict(model_versions or {}),
        "unit": "faction win fraction", "direction": "higher", "difference_unit": "percentage points",
        "bootstrap": {"unit": "deal", **settings},
        "deal_schedule": [{field: row.get(field) for field in (
            "game_id", "deal_id", "match_id", "lineup", "roles", "speaking_order",
            "compared_seats", "rules_version", "seed",
        )} for row in games],
        "compositions": tournament_outcomes(
            [{**row, "match_id": (row["deal_id"], row["match_id"], row.get("repeat", 1))}
             for row in games],
            winners, **settings,
        ),
        "measurements": pilot_report(
            games, requests=requests, ballots=ballots, models=models, **settings,
        ),
    }
