# Avalon-NLU recordings

The 20 JSON files are byte-for-byte copies of the Avalon-NLU dataset at commit
`5d69036c22cf57be45877182f80b65b93e5d33f6`. The [manifest](manifest.json)
records their SHA-256 digests and a fixed 5-game development and 15-game held-out
split. `1aKReQ` is a development game. The other four development games were
selected to cover shorter and longer games with both successful and failed
quests. Every servant and every ballot in a game stays in its assigned split.
[Source revision](https://github.com/sstepput/Avalon-NLU/tree/5d69036c22cf57be45877182f80b65b93e5d33f6/dataset)

Please cite Simon Stepputtis et al., “Long-Horizon Dialogue Understanding for
Role Identification in the Game of Avalon with Large Language Models,”
Findings of EMNLP 2023. The upstream [MIT license](LICENSE) is included.
[Paper](https://aclanthology.org/2023.findings-emnlp.748/)

The replay reader orders messages by the numeric source key. For ballot
`vote-9` in `1aKReQ`, the exclusive cutoff is message 9, the current proposal
is message 2, and the *with-dialogue* condition includes messages 3–8. Each
recorded quest reveals success or failure. The JSON release provides neither
individual quest cards nor public fail-card counts. Player messages are treated
as public utterances, including false role claims. The private belief
annotations and role assignments are held outside the views.

The manifest records one proposal correction in `3YjxjN`. Immediately before
ballot 55, the proposing player names a replacement team in message 54. The
system transcript omits that replacement. The replay reconstructs the team
from the pre-ballot announcement for both conditions and quotes the
announcement only in the dialogue view. The subsequent quest uses that
replacement team. The original recording is included verbatim.

## Offline fixture

```sh
game-evals --db replay.sqlite3 run experiments/avalon_replay.toml --stop-after 1
game-evals --db replay.sqlite3 resume RUN_ID
game-evals --db replay.sqlite3 score RUN_ID
game-evals --db replay.sqlite3 inspect RUN_ID --game 1aKReQ --seat player-2 --checkpoint vote-9
```

The stub dispatches two logical requests for GPT-5 nano and returns five
40% forecasts for each condition. Score both conditions at 0.24.

## Full experiment

The development schedule contains 1,296 predictions before retries. Once
every development request has a terminal outcome, freeze the held-out repeat
selection from SQLite.

```sh
python -m game_evals.replay --db replay.sqlite3 --development-run DEV_RUN_ID \
  --output experiments/avalon_replay_repeat_selection.json
```

The selector averages with-dialogue Brier scores within each game and gives
the five development games equal weight. It chooses one held-out repeat if
each of the three repeats yields the same strict model ordering with complete
coverage. A tie, reversal, or missing prediction selects three. The decision
records development run ID, prompt hash, dataset revision, requested model
IDs, and the per-repeat rankings. The held-out TOML requires that decision
before its 960 or 2,880 predictions can be scheduled.

The real-run profiles freeze OpenAI Standard text-token rates and use
`gpt-5-nano-2025-08-07` as the GPT-5 nano snapshot. They require paid model
access. OpenAI lists 11 December 2026 as the shutdown date for GPT-5 nano.
The Luna profiles use the published API model IDs.
[GPT-5 nano](https://developers.openai.com/api/docs/models/gpt-5-nano)
[GPT-5.6 Luna](https://developers.openai.com/api/docs/models/gpt-5.6-luna)
[GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna)
[OpenAI deprecations](https://developers.openai.com/api/docs/deprecations)

## Runner interface

`game_evals.replay.resolve_schedule(config, directory)` returns a frozen
snapshot, logical request rows, and normalized event streams. The runner
persists the views and exact model requests before dispatch. Pass only each
row's `payload` to the model request builder, and persist `scoring_key`
privately. `validate_forecast(response, targets)` raises a correction message
on invalid output. The runner gives the forecast one corrective retry and
records a second invalid result as missing.

The replay package also exposes `new_game(game_id, recording)`,
`checkpoints(state)`, `seat_view(state, seat, checkpoint, condition)`,
`legal_actions(state, seat)`, and `apply_action(state, seat, action)`. Replay
actions advance an immutable cursor through projected recorded events.
