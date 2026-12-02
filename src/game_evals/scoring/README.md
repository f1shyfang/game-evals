# Offline scoring

The report functions in `game_evals.scoring` accept iterables of decoded run
records and return JSON-serializable dictionaries. The runner's `score`
command projects saved SQLite requests, scoring keys, attempts, and outcomes
into reports and appends each pass to the run. The callable reports accept
`samples` and `seed` for reproducible percentile bootstrap intervals. Intervals
are undefined when fewer than two independent clusters contribute.

The default benchmark lineup is `gpt-5-nano`, `gpt-5.6-luna`, and `gpt-6-luna`.
For other lineups, pass the frozen model IDs explicitly.

## Avalon replay

Use `replay_report(records, models=..., split="held_out")`. Include a row for
each scheduled logical prediction, including pending requests and requests
that exhausted validation retries.

| Field | Value |
| --- | --- |
| `game_id`, `seat`, `checkpoint_id`, `repeat` | Stable case and repeat identity |
| `model`, `condition`, `split` | Requested model ID, `actions_only` or `with_dialogue`, and `development` or `held_out` |
| `probabilities` | Five integer percentages totaling 200, keyed by target seat. Use null if unavailable. |
| `truth` | A separate seat-to-label scoring key containing two spies. |
| `quest_probabilities` | Quest-constraint baseline keyed by seat, on the 0–1 scale. Compute from the same public cutoff using the replay reader. |
| `attempts`, `elapsed_seconds` | Optional operating fields described below. |

The output includes mean binary Brier, both baselines and same-case skill,
diagnostic calibration bins, coverage, cost, and repeat variation. Baseline
skill is baseline Brier minus model Brier. The paired dialogue gain uses
actions-only minus dialogue Brier. The model comparison uses left minus
right with-dialogue Brier. Both comparisons intersect on game, seat,
checkpoint, and repeat before averaging repeats, then cases, then games.
Whole-game resampling preserves all matched forecasts from a sampled game.
An interval containing zero leaves the ordering unresolved. Development
reports also compare model orderings across repeat indices using cases common
to all included models and repeats. Optional conditions `clue_present` and
`clue_omitted` identify a prespecified earlier-evidence comparison at the
same checkpoint and produce a paired Brier gain.

## Live pilots

Pass scheduled games to `pilot_report(games, requests=..., ballots=...)`.
Each game has:

- `game` (`avalon`, `hanabi`, or `werewolf`), `game_id`, `deal_id`, `match_id`,
  `status`, and `lineup` indexed by seat. Include incomplete games and
  use `status="complete"` for completed games. Optional `repeat` defaults to 1.
- Hanabi uses `team_score` and optional `hints_used`. Each ordered lineup can
  share the same `match_id` on a deal. The report derives each candidate seat
  and partner from the lineup.
- Faction games use `candidate`, `focal_seat`, `focal_role`, `faction`,
  `winner`, `roles`, and `speaking_order`. Match on deal, set, and repeat.
  Keep the focal seat, roles, speaking order, rules, settings, and surrounding
  lineup fixed. Avalon uses `loyal` and `spy`. Werewolf uses `village` and `wolf`.
- Optional `wall_seconds` records game-level elapsed time.

Request rows use `game_id`, `deal_id`, `seat`, `model`, `checkpoint_id`, and
`kind` (`action` or `forecast`). Optional `role`, `partner`, `stage`, and
`repeat` preserve relevant forecast breakdowns. Use the same seat keys as the
lineup. Records with `metric_only=True` can represent target subsets from a
single evaluator call. Include a separate operating row for that call to avoid
duplicating usage.

- An action may provide `first_attempt_legal`, `retry_legal`, and `fallback`.
  Leave unobserved legality fields null. Count fallback games in outcomes.
- A forecast may provide `metric`, `probabilities`, `truth`, and optional
  `baselines` keyed by baseline name. Use 0–1 probabilities with the same
  targets as the binary scoring key. Examples include `servant_spy_belief`,
  `villager_belief`, `seer_checked_belief`, `seer_inferred_belief`, and
  `own_playability`. `partner_action` uses a categorical distribution
  over occupied slots and the other-action category, with a one-hot truth
  key. Mark engine-attributed target actions with `fallback_target=True`
  to score them separately.
- Each request may provide `elapsed_seconds` and an ordered `attempts` list.
  Every attempt can report `provider_status`, `validation`, `input_tokens`,
  `output_tokens`, `cost_usd`, `returned_model`, and `pricing_basis`. Use
  null for unknown costs. Request-level cost averages require complete
  attempt costs. With nullable costs, aggregate totals describe the observed
  portion and include attribution counts.
- Joined ballot rows use `game_id`, `deal_id`, `seat`, `model`, optional
  `role`, `decision_id`, `options`, `intention`, and `ballot`. For
  persuasion supply the prospectively specified `advocated_choice`. For
  deception use the frozen `false_proposition` and its `belief_before`
  and `belief_after` probabilities. Use distinct IDs and fresh intentions
  for runoffs. Supply `previous_ballot` to classify forced and voluntary
  switches. Flag fallback ballots with `fallback_ballot` or
  `previous_fallback_ballot`. Attribute a change to the whole discussion.

Live point estimates for team outcomes summarize completed games. Paired
contrasts retain matched positions within deals, and uncertainty resamples
whole deals. A capability is marked unmeasured when the corresponding
measure has no collected cases.

## Tournaments

- `hanabi_tournament_report` accepts comparable pilot and tournament game
  records. Freeze the same settings on shared deal IDs. Provide the same game
  once when reusing pilot results. The ordered table includes missing pairings.
  Within a partner, average the two seat directions equally, then give each
  eligible model partner equal weight. Self-play and bot controls have their
  own rows. A headline with an unsampled eligible matchup is undefined.
  The complete-deal bootstrap uses only deals and repeat indices with all
  contributing cells observed and reports its own point estimate and coverage.
- `avalon_tournament_report` accepts entries from the five-seat Avalon
  tournament schedule plus `game="avalon"`, `status`, and `winner`.
  It requires both homogeneous teams and every mixed seat assignment on
  the frozen schedule. A complete matched contrast uses the mixed assignments
  and both homogeneous outcomes, with homogeneous win rates weighted by
  the corresponding model's share of seats.
- `field_report` accepts live outcome records with `candidate`, `matchup_id`,
  `format` (`cross_play`, `self_play`, or `bot_control`), and
  `field_members` identifying the surrounding lineup. Supply all eligible
  scheduled rows, including planned games without outcomes. Use optional
  `first_encounter_held_out=True` for entries explicitly designated as
  first encounters. Fixed-reference and current-field scores give each
  eligible cross-play matchup equal weight and disclose the cells used.
- Provide `model_versions` from returned provider IDs and `bot_version`
  on applicable game rows. Freeze and retain the lineup, deal schedule,
  rules, and checkpoint settings in the experiment snapshot.
