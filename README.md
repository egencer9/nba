# NBA full-game score model

Projects each team's points as expected possessions × the average of its offensive efficiency and the opponent's defensive efficiency, with recent games weighted more. It then adjusts for injured, resting or traded players and turns the margin and total into fair odds. The formulas are in `model.tex` and the results of each round of testing are in `findings.md`.

## Use

```bash
python3 pipeline.py              # fetch data, project games in the next 3 days
python3 pipeline.py --days 7     # wider window
python3 evaluate.py              # walk-forward test: availability adjustment and comparison with closing lines
```

Outputs go to `data/predictions_<date>.csv` and `.html`. Pages from Basketball-Reference are cached in `data/cache/` (not in git), with about 3.5 s between requests.

## Inputs you can edit

- `lines.csv` (`date,away,home,home_spread,total`): market lines for upcoming games. When a game is listed, the output adds spread and total odds.
- `availability.csv` (`date,team,player,status`): late scratches and rest days that the injury list doesn't show yet. Status is `out`, `doubtful`, `questionable`, `probable`, `available` or a number from 0 to 1.

## Files

| File | What it does |
|---|---|
| `pipeline.py` | Data fetch, model and outputs |
| `players.py` | Box scores, player values (BPM), injury list, availability adjustment |
| `evaluate.py` | Walk-forward evaluation against results and closing lines |
| `data/market_lines.csv` | ESPN closing spread, total and moneyline for every game played so far |
| `data/box_games.csv`, `data/player_games.csv` | Team and player box-score data |
| `model.tex`, `findings.md` | Model write-up and test results |
| Other `*.py` | Earlier research rounds (Q1 models, v2 ridge model) |

## How it compares with the market

On 247 games, the closing line beat the model on margin (10.66 vs 10.86 MAE), on total (14.17 vs 14.81) and on win probability. The model adds no proven information to the line. See `findings.md`, round 8.
