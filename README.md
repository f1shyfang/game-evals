# game-evals

A Python benchmark runner for model decisions in incomplete-information games. Each run freezes its experiment in SQLite and records the exact seat-visible requests, attempts, responses, and offline scoring reports.

## Run the recorded Avalon fixture

From the checkout, use Python 3.11 or later on Linux or macOS.

```sh
python -m pip install -e .
game-evals run experiments/avalon_replay.toml --stop-after 1
game-evals inspect RUN_ID --game 1aKReQ --seat player-2 --checkpoint vote-9
game-evals resume RUN_ID
game-evals score RUN_ID
game-evals score RUN_ID --bootstrap-seed 2
```

Replace `RUN_ID` with the ID printed by `run`. Both prompt conditions show the proposal at message 2. The dialogue prompt includes messages 3–8. The exclusive cutoff is message 9, where the ballot is revealed. The offline stub assigns 40% to each of the five other seats, giving a mean Brier score of 0.24 in each condition. Inspection shows the paired prompts, saved attempts, and both scoring passes.

Use `--db PATH` before a subcommand or set `GAME_EVALS_DB` to select the database. The default is `.game-evals.sqlite3`. Use `resume` with the same database after Ctrl-C, a planned stop, or a service pause. A call interrupted before its outcome was saved is retained as an attempt with an unknown provider outcome. Retries share the original logical request.

## Run the offline pilots

Preview a schedule before collecting results. The command resolves the same experiment as `run` in memory, leaves the run database untouched, and makes zero provider calls.

```sh
game-evals plan experiments/avalon_replay_dev.toml
game-evals plan experiments/live_avalon_tournament.toml
```

The JSON lists the experiment settings and workload. Replay request counts are exact before retries. Live game counts and lineups are fixed in advance. Live action and forecast counts depend on play. For a held-out replay, supply the saved development repeat decision just as you would for collection.

```sh
game-evals run experiments/runner_replay_development.toml
game-evals run experiments/live_avalon.toml
game-evals run experiments/live_avalon_tournament.toml
game-evals run experiments/hanabi.toml
game-evals run experiments/werewolf.toml
game-evals run experiments/hanabi_tournament.toml
```

The full replay development schedule enumerates both servant seats and both conditions for every approval ballot across five pinned games, with three repeats per model. The live fixtures freeze initial deals, seat assignments, actions, and rules versions. Evaluator prompts use saved checkpoint views and complete independently of the acting sequence. Hanabi reports ordered pairings, both forecasts, and result coverage. Werewolf reports beliefs by role and seer knowledge, intentions and ballots, and outcomes on matched sets.

The native six-seat Avalon pilot runs 108 matched games across six deals. The five-seat tournament runs 180 games across five deals, varying loyal and spy lineups separately. Both development profiles use two discussion rounds of up to 40 words per speaker per round. Score a run with `game-evals score RUN_ID` to join private beliefs and vote intentions to public ballots and faction outcomes. The offline adapter supplies deterministic actions and forecasts for verifying the pipeline. To run an alternate rules implementation, set `adapter_module` to a Python module exposing a `binding()` factory.

For an expanded Hanabi tournament, list every entrant under `models` in the tournament TOML. Set `fixed_field` and `current_field` to the model IDs whose partner scores should contribute to each headline. Both lists are frozen with the run. When all three original benchmark models are present they form the default fixed field. The current field defaults to the full roster. Each deal runs all ordered model pairings plus both seat directions with the reference bot. A four-model tournament therefore schedules 24 games per deal.

Set `pairing_scope = "bot_only"` in a Hanabi tournament TOML to run each model with the reference bot in both seat directions on every deal. The default is `"all"`. Standalone bot-only reports show zero scheduled model-versus-model games and leave self-play and cross-play scores unavailable.

To reuse a saved pilot, run the bot-only tournament on the same deals in the same database, then combine the games with the following command.

```sh
game-evals score-hanabi-tournament PILOT_RUN_ID TOURNAMENT_RUN_ID
```

The command appends a report to the tournament run and records which source supplied each game. When both runs contain the same deal, ordered pair and repeat, a completed game takes precedence. The pilot supplies the game when completion status is tied. The report compares each candidate pair with the bot and with each shared model partner on deals and repeats completed in both seat directions. Direction agreement stays unresolved when either paired interval includes zero or cannot be estimated.

For a first-encounter Hanabi tournament, declare both `development_field` and `held_out_partners` before running. The lists must be disjoint. The first-encounter report compares team scores with the held-out partners across both seat directions on matched deals.

Hanabi pilot and tournament measurements include a `forecast_cases` table. Each row identifies the game, seat, model, partner, checkpoint and repeat, along with availability of the prediction and scoring key and whether the engine supplied the target action.

Hanabi’s `communication_efficiency` rows compare team points and hints used on the same deals, with partner, seat, repeat and hint budget held fixed. Both estimates use the same completed pairs. Hint counts describe how the team played. Live Avalon reports group private spy forecasts by observer role and checkpoint, showing the number of targets, mean prediction and observed spy frequency in each populated calibration bin.

Five-player Avalon tournament reports identify each candidate’s partners and opposition by role. The fixed reference field starts with the three benchmark models. Set `current_field` to a list of active model names to use a different comparison field. Each role’s headline weights the eligible matchups equally. The report lists the contributing game IDs, separates all-seat self-play, and gives deal-based uncertainty when enough deals are available.

Set `partner_history_probe = true` at the top of a Hanabi experiment to measure how earlier responses to hints affect a later partner-action forecast. Two private forecasts use the same current board and latest hint. One also shows the partner’s responses to earlier hints from that observer. The report subtracts the history-present Brier score from the history-omitted score on the same next action. Positive values indicate better prediction with the supplied history. Reusing pilot games requires the same probe setting in both runs.

Werewolf reveal reports compare beliefs about surviving targets across consecutive checkpoints. They identify the revealed faction, any intervening public ballot and any new private seer check, and report changes by observer role. These changes describe the full interval between forecasts.

Avalon and Werewolf pilot reports compare changes in suspicion of the focal spy or wolf during the opening discussion. For each candidate pair, the scorer matches the same observer seat on the same starting setup and repeat. It compares the two before-to-after changes in probability, groups observers by role, and weights deals equally. The reports show forecast coverage and deal-based uncertainty. The estimate describes what happened across the full discussion when the focal candidate changed.

The Werewolf fixture uses `[advocated_choices]` to designate ballot targets before play. Reports count voters who switched toward or away from each target and those who stayed aligned. They disclose missing intentions, fallback ballots and unavailable runoff targets. The choices are private to the scorer. A switch describes the voter's response across the whole discussion. Establishing a speaker's persuasiveness would require evidence about that speaker's contribution.

To measure live outcome consistency, set `repeats` in the experiment TOML. The scorer groups games that started from the same setup and reports how much their outcomes varied. Repeated live games can produce different speeches, moves, and histories.

To test how much an earlier clue affects a later replay forecast, run and score `experiments/avalon_replay_clue_dev.toml`. It specifies three development cases, the public dialogue message to omit in each, and why the remaining conversation is coherent. The paired result subtracts the Brier score with the clue from the score without it. A positive value means the clue improved the forecast.

## Run paid experiments

The optional `openai` install extra enables the Responses API adapter. Paid experiments require an OpenAI project credential with access to the configured models and a frozen pricing basis in TOML. Reports include requested and returned IDs, usage, and cost estimates for observed attempts.

Recorded Avalon reports break resource usage down by model, condition and game. Cost per scored prediction includes retries and failed predictions. It is undefined when cost coverage is incomplete or there are no scored predictions. A paid cost estimate requires the token counts used by its frozen rate card, including cached input tokens when they affect the estimate.

To compare forecasts under a common output budget, set `max_output_tokens` in the replay TOML before running. The offline development example uses 2,048 output tokens per attempt. For a paid experiment, use the same cap in the development and held-out files. The repeat selection records that choice. Retries each receive the same allowance, so a prediction can consume more than one attempt’s budget. The budget report compares Brier scores on cases and repeats scored for every candidate, and lists unscored forecasts by reason. Its usage totals include retries and failed forecasts.

For the recorded replay, run `experiments/avalon_replay_dev.toml` first. After the development run finishes, score it and pass the returned numeric `report_id` to the export command.

```sh
game-evals score DEVELOPMENT_RUN_ID
game-evals export-repeat-selection REPORT_ID experiments/avalon_replay_repeat_selection.json
game-evals run experiments/avalon_replay_held_out.toml
```

The held-out experiment validates that the repeat selection matches its dataset, prompt, and model settings. Budget for 1,296 development requests and 960 or 2,880 held-out requests, before retries. Model comparisons require paid runs.

Freeze the live sample sizes, discussion word limits, checkpoint rules, and deal schedules before collecting scored model results.

## Export a score table

Use the numeric report ID returned by `score` or `score-hanabi-tournament` to export recorded Avalon results, any of the three live pilots, or either tournament.

```sh
game-evals --db results.sqlite3 export-report REPORT_ID > scores.md
```

The Markdown includes the run ID, scorer version, scoring settings and evidence source. Re-exporting the same report reads the saved estimates and intervals, including after a later scoring pass. Live pilot tables include outcomes and forecasts, followed by action legality, engine moves, acting and evaluator retries, and inference cost by model and role or partner. Offline fixtures carry an explicit label. An em dash marks unavailable values, including intervals that a single deal cannot support.

## Compare saved pilot reports

Run the pilots in the same database and score each run. Pass the numeric report IDs from those scoring passes to `profile`. For example, if the reports are numbered 1 through 4:

```sh
game-evals profile 1 2 3 4 > capability-profile.json
game-evals profile --format markdown 1 2 3 4 > capability-profile.md
```

The Markdown profile shows candidate measurement status for every capability by model and game, with evidence tables for each selected scoring pass. Offline and development reports retain their own labels, counts and intervals. In Werewolf, changes in an observer’s belief during discussion remain visible while the individual deception capability stays unmeasured.

You can also select a subset of the four pilots. The JSON groups evidence by model and game, identifies its source report, and labels offline and development evidence. Reusing the same report IDs preserves the selected scoring passes when a run is rescored.

## Run the tests

```sh
python -m pip install pytest
python -m pytest
```
