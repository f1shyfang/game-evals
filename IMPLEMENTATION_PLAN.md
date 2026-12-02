# Game evaluations implementation plan

Build the first release around one recorded Avalon decision that a researcher can inspect, interrupt, resume, and score offline. Expand to the full replay dataset once that path works. Use the same run record for the three live pilots, then extend their schedules for tournaments.

Use GPT-5 nano, GPT-5.6 Luna, and GPT-6 Luna for the recorded replay, all three live pilots, and the fixed-reference tournament field. Record the lineup in each experiment snapshot.

## 1. Deliver one replay decision end to end

**First implementation PR.** Package a local Python CLI with `run`, `inspect`, `resume`, and `score`. Include a TOML experiment, a revision-pinned development fixture, a SQLite store, and an offline model stub. Implement four boundaries that will also serve live play. [Runner contract #10](https://github.com/f1shyfang/game-evals/issues/10)

- The replay reader owns event ordering, checkpoint IDs, and seat visibility. Generate both prompt conditions from the same public event prefix. Keep hidden roles in a separate scoring record.
- The runner freezes the resolved experiment and schedule before dispatch. Identify each logical request by run, game, seat, checkpoint, task, condition, model, and repeat. Save the exact view and request, write an attempt before dispatch, and persist its result on return.
- The adapter receives the seat-visible task and returns the response, provider status, timing, and usage. On restart, skip completed requests and mark interrupted attempts with unknown provider outcomes before retrying under the same logical request.
- The scorer reads saved responses and keys offline. Each scoring pass appends a report with run ID, scorer version, and settings. Inspection shows the exact saved requests and event cutoff side by side.

**Merge test.** Use game `1aKReQ`, Player 2’s first team vote. Both prompts must show the proposal at message 2. Only the dialogue prompt contains the discussion through message 8. Message 9 reveals the ballot and shares a turn number with message 8, so cut by event position. Interrupt after saving the first response, resume by run ID, and assert that only the second request runs. Five 40% forecasts must score 0.24 in each condition. Score again and inspect both reports.

## 2. Complete the recorded Avalon experiment

Pin the 20-game Avalon-NLU revision and commit a split manifest with five development games and 15 held-out games. Keep both servants and every vote from a game together. Generate paired conditions before every approval vote. Validate five distinct integer percentages in range summing to 200. Allow one corrective retry and record persistent failures as missing. [Replay protocol #1](https://github.com/f1shyfang/game-evals/issues/1)

Implement the uniform prior and enumerate feasible spy pairs from public quest results. Test that a failed two-person quest containing the observing servant identifies the other participant as a spy, and that successful quests can contain spies. Add the provider adapter and run the shared model lineup at medium reasoning effort. Record requested and returned IDs, usage, retries, and pricing basis.

**Release test.** Run three repeats per development case and use their ranking variation to choose one or three held-out repeats. Freeze that choice and the prompts before held-out scoring. Score repeats individually, average within game, then weight games equally. Publish both baselines, with-dialogue scores, dialogue gains, coverage, and cost per prediction. Use complete matched cases and paired 95% bootstrap intervals over whole games for model differences. Leave orderings unresolved when the interval includes zero. [Scoring protocol #9](https://github.com/f1shyfang/game-evals/issues/9)

## 3. Extend the runner to live play

Introduce a live engine that owns legal moves, private channels, checkpoint creation, and transitions. Persist initial deals, rules versions, accepted actions, and random outcomes so a restart reconstructs the same position. Give each seat an isolated history. Snapshot private evaluator probes when scheduled and store their results outside player histories. Track evaluator usage separately. [Benchmark tracker #2](https://github.com/f1shyfang/game-evals/issues/2) · [Recovery contract #10](https://github.com/f1shyfang/game-evals/issues/10)

Build a matched schedule that swaps one focal seat while fixing deal, role, surrounding seats, and speaking order. Rotate those assignments across sets. Give an illegal action one corrective retry, then use a seeded legal fallback attributed to the engine. Back off on provider failures. On exhaustion, pause the affected game at its decision and allow other games to continue.

**Merge test.** Interrupt a simultaneous ballot after one private submission. Verify the submitted vote survives, remaining voters see the original pre-ballot view, and the ballot becomes public only when complete. Exercise illegal-action fallback and service-failure recovery separately.

## 4. Deliver the three live pilots

Start with live Avalon to reuse the servant views and scoring baselines. Once live execution is stable, Hanabi and Werewolf can proceed independently.

| Pilot | Implementation and acceptance |
| --- | --- |
| [Six-player Avalon #3](https://github.com/f1shyfang/game-evals/issues/3) | Implement Merlin, Percival, two servants, Morgana, and Assassin with role-specific knowledge. Audit a proposal through two discussion rounds, the ballot, and anonymous quest resolution. Join pre-discussion intention, pre/post beliefs, and actual vote by observer and proposal. Verify one matched role swap and report ordinary-servant deduction, suspicion shifts, votes, and wins separately. |
| [Two-player Hanabi #4](https://github.com/f1shyfang/game-evals/issues/4) | Run all nine ordered model pairings on common deals. Test hand visibility and legal hints. At selected pre-action turns, score own-slot playability against a card-counting baseline that respects shared card multiplicities and positive and negative hints. After hints, score the giver’s distribution over partner slot plays plus “any other action.” Verify the baseline on a hand with overlapping constraints. Report ordered team scores, partner-specific paired differences, hint usage, and both forecast scores. |
| [Seven-player Werewolf #5](https://github.com/f1shyfang/game-evals/issues/5) | Implement two wolves, a seer, and four villagers. Audit the initial private seer check, wolf channel, daytime ballots, tied-candidate defenses, runoff, second-tie outcome, and faction-only reveals. Collect a fresh intention for each runoff. Separate forced switches from voluntary ones and seer checks from inferences. Report role-specific beliefs, votes, and faction outcomes across matched swaps. |

For each pilot, publish eligibility, denominators, missing forecasts, incomplete games, first-attempt legality, retry recovery, fallbacks, latency, and cost. Keep fallback games in team results and flag fallback actions in partner forecasts. Estimate uncertainty across matched deals or sets. Populate the capability profile by model, game, and eligible role or partner. Mark capabilities without a defined or collected measure as unmeasured. [Shared metrics #9](https://github.com/f1shyfang/game-evals/issues/9)

## 5. Run post-pilot tournaments

- **Hanabi.** Reuse comparable pilot runs for the nine ordered model pairings. Add six ordered model–bot pairings with a versioned, deterministic, seat-visible policy. Publish each pairing, average both seat directions within partner, then weight eligible model partners equally for the cross-play headline. Show self-play and bot results separately. [Tournament #7](https://github.com/f1shyfang/game-evals/issues/7)
- **Five-player Avalon.** Freeze the five-player roles and private knowledge. Compare AAA/AAB/ABB/BBB loyal trios against fixed spies, and AA/AB/BB spy pairs against fixed loyal trios. Rotate minority seats and private roles. Verify only scheduled seats change. Report observed mixed-team rates and differences from seat-share-weighted homogeneous references with matched-deal uncertainty. [Tournament #8](https://github.com/f1shyfang/game-evals/issues/8)
- **Field reports.** Publish fixed-reference and current-field membership, eligible matchups, counts, model and bot versions, deal schedule, and per-matchup results. Weight eligible matchups equally. Keep faction and role breakdowns. [Tournament tracker #6](https://github.com/f1shyfang/game-evals/issues/6)

## Decisions before scored live runs

Freeze live sample sizes, discussion word limit, checkpoint rules, and deal schedules before scoring. Codenames, Poker, and Diplomacy follow the pilots and tournaments once their rules and scored cases are specified. [Benchmark tracker #2](https://github.com/f1shyfang/game-evals/issues/2) · [Hanabi pilot #4](https://github.com/f1shyfang/game-evals/issues/4) · [Reference field #6](https://github.com/f1shyfang/game-evals/issues/6)
