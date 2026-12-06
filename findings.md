# Q1 score projection: backtest findings

## Claim (from goal.txt)
Projected Q1 score for team A = (Q1 possessions x A's Q1 offensive efficiency + Q1 possessions x B's Q1 defensive efficiency) / 2. Repeat for team B.

## Data
- Source: ESPN NBA scoreboard pages (quarter scores and the "NBA Cup" label per game).
- Range: 2026-27 season, Oct 22 to Nov 21, 2026. 137 games: 101 normal, 36 Cup.
- Not every day in that range was pulled, so team histories have gaps.
- Raw data: `q1_games.csv`. Code: `backtest.py`.

## Method
- Projection per side = (team's average Q1 points scored + opponent's average Q1 points allowed) / 2.
- Uses earlier games only (no lookahead). A game is scored once both teams have at least 4 prior games: 66 games, 132 team-quarters.
- Possessions: ESPN gives no Q1 possession counts, so raw Q1 points replace "possessions x efficiency". This is equivalent only if pace is the same for all teams. Real possession data could change the result.
- Cup flag: CUP if ESPN's game label contains "NBA Cup", otherwise N. The 36 Cup games (Oct 31, Nov 7, Nov 14, Nov 21) are higher than I'd expect for group play and were not checked against the official schedule. Knockout games (December) are outside the range.

## Results

| Set | Games | Avg error per team (pts) | Bias | Correlation | Avg error on Q1 total | Within 5 pts |
|---|---|---|---|---|---|---|
| All | 66 | 4.46 | +0.17 | 0.27 | 5.94 | 64% |
| Normal | 43 | 4.65 | -0.13 | 0.21 | 6.22 | 62% |
| Cup | 23 | 4.10 | +0.72 | 0.39 | 5.42 | 67% |

Baselines:
- Using the team's own Q1 average only: 4.80 pts error.
- Always guessing the league average (28.25 pts): about 4.75 pts error.
- Q1 points per team: standard deviation about 6.0. Mean 28.4 in Cup games, 28.2 in normal games.

## Conclusion
- The formula is unbiased and beats the team's own average slightly (4.46 vs 4.80).
- It is only about 0.3 pts better than guessing the league average. Q1 scoring is mostly noise, so the claim is not clearly supported.
- Cup games look a little better (4.10 vs 4.65), but with 23 games that could be chance.

## Next steps
- Pull box scores to get real possessions and test the claim as written.
- Add a home-court adjustment.
- Pull every day of the season for a larger sample.
- Check the Cup flag against the official schedule and include December knockout games.

---

# Round 2: attempts to improve accuracy (full season data)

## Data
- Re-pulled every day Oct 22 to Nov 21, 2026 (ESPN treats Nov 21 as "today", so nothing later has finished): 238 games, 14 to 18 per team. Includes full-game totals and overtime flags. Files: `season_games.csv`, `improve.py`.
- 173 games are testable (both teams have 4+ prior games). Parameters were tuned on the first 86 and scored on the last 87, so tuning doesn't flatter the results.

## What was tested
Ridge-regression team ratings (opponent-adjusted offence and defence per team, a home-court term, shrinkage toward the league mean, optional recency weighting), optionally blended with full-game ratings.

| Model | Tune MAE | Holdout MAE |
|---|---|---|
| Always guess league-mean Q1 | 4.756 | 4.758 |
| Team's own Q1 average | 5.175 | 4.687 |
| Original formula | 4.993 | 4.686 |
| Best improved model (heavy shrinkage, recency, opp-adjusted, home term) | 4.753 | 4.733 |

Ablations on holdout:
- No home term: 4.751. No recency weighting: 4.724.
- No shrinkage: 4.874, which is worse.
- Blending in full-game ratings: w_q1 = 1.0 / 0.5 / 0.25 / 0 gave 4.706 / 4.711 / 4.721 / 4.734, so it doesn't help.

Cup vs normal (best model, holdout): Cup 4.04 MAE over 18 games, normal 4.92 MAE over 69 games. Cup looks better again, but the sample is small.

## Why it can't be improved much
- Team Q1 scoring has no persistence this season. Split-half correlation of team Q1 points scored (odd vs even games) is -0.10. Full-game scoring per quarter is 0.31.
- So a team's Q1 history says almost nothing about its next Q1. The tuner confirms it by picking maximum shrinkage, which collapses the model to the league mean.
- All differences in the table (4.69 to 4.76) are within noise (a standard error of roughly 0.3 on 87 games). No model reliably beats guessing the league average.
- Opponent adjustment, home term, recency, shrinkage and full-game blending were tested. None gave a reliable gain.

## Not done
- Real possessions: need per-game box scores (hundreds of page loads). Pace could help the Q1 total, but Q1 scoring is mostly noise anyway.
- Rest and travel: the scoreboard date labels are inconsistent (the label date and URL date differ), so back-to-backs can't be derived reliably.

## Recommendation
- Predict full-game scores instead (about 4x the signal, team ratings persist at r about 0.3), then derive Q1 as roughly one quarter of that plus a small home bump.
- For Q1 itself, use league-average Q1 plus about +0.5 for home and -0.5 for away, and don't expect to beat about 4.7 pts MAE.

---

# Round 3: full-game score prediction (all techniques)

Script: `fullgame.py` (data: `season_games.csv`). Targets are final team points, with OT scores scaled to 48 minutes. Walk-forward with no lookahead. A game is scored once both teams have 5+ prior games: 159 games, tuned on the first 79 and reported on the last 80.

## Techniques used
- **C:** opponent-adjusted offence and defence ratings per team (ridge regression) plus a home-court term.
- **D:** margin ratings (one rating per team) plus a separate total/pace model, combined into both teams' scores.
- Shrinkage strength and recency half-life tuned on the first half.
- **+rest +cup:** back-to-back flags and a Cup indicator added to both C and D.
- **Ensemble:** average of C and D.

## Holdout results (last 80 games)

| Model | Avg error per team (pts) | Q1-total-style: error on game total | Error on margin | Winner right |
|---|---|---|---|---|
| League mean | 10.32 | 16.87 | 11.66 | 50% |
| Original formula (avg offence + opp defence)/2 | 9.74 | 16.01 | 10.79 | 64% |
| C: off/def ridge + home | **9.56** | **15.04** | 11.78 | 65% |
| D: margin + total ridge | 9.75 | 15.36 | 12.20 | 64% |
| Ensemble C + D | 9.65 | 15.16 | 11.97 | 65% |
| C or D + rest + cup | 9.73 to 9.83 | 15.2 to 15.4 | 12.1 to 12.5 | 64 to 65% |

Ensemble holdout: correlation of predicted vs actual margin 0.29, total 0.35; bias -0.17 pts.

## Takeaways
- Full-game scores do carry signal (unlike Q1). Every rating model beats the league mean (10.3 to 9.6 MAE, winner pick 50% to about 65%).
- The gain over the simple original formula is small (9.74 to 9.56). With 80 holdout games the standard error is about 0.4 pts on MAE and about 5% on winner accuracy, so the ranking among C, D, the ensemble and the original is not distinguishable.
- Rest/back-to-back and the Cup indicator made results slightly worse. Back-to-backs derived from the scoreboard dates are noisy (the label dates are inconsistent), so this is not a clean test of rest.
- Cup games: ensemble error 9.47 on 18 games vs 9.86 on 62 normal games; too few games to say anything.
- The noise floor is high: single-game NBA score error stays around 9 to 10 pts per team even for good models. 65% winner accuracy is a typical level for rating-based picks.

## To improve further
- Real possessions and four-factor data (needs box scores per game).
- More games: ratings stabilise with a larger sample. Re-run as the season progresses.
- Injury and lineup information, which this score-only data can't capture.
- Proper rest/travel data from the schedule.

---

# Round 4: more data from the web, verified, plus real pace

Files: `season_games_full.csv` (all games), `team_pace.csv`, `pace_test.py`. Earlier scripts re-run on the new file unchanged.

## Data
- Added Nov 22 to Dec 3 (84 games) and opening night Oct 20 (3 games, missing before). Total: **325 games, every game played through Dec 3**, 20 to 23 per team.
- Verified: every team's W-L from the file matches ESPN's standings exactly (e.g. Spurs 18-5, Kings 2-19).
- Cup flag verified: exactly 60 Cup games = full group stage (30 teams x 4 / 2).
- Dates: the scoreboard URL date is the true US game date. No team appears twice on one date. The label on the page is often one day later, which caused the "inconsistent dates" issue in rounds 2-3. Rest days from the `slate` column are now reliable.
- Pace, ORtg, DRtg per team: Basketball-Reference season advanced stats as of Dec 3 (`team_pace.csv`).

## Q1 results (improve.py on 325 games, holdout = last 132)
| Model | Holdout MAE |
|---|---|
| League mean | 4.712 |
| Original formula | 4.727 |
| Team own avg | 4.818 |
| Best ridge (lam 20, 50% full-game blend) | 4.663 |
- Correlation of predictions with actual Q1 points: 0.03 to 0.06.
- Team Q1 scoring persistence (split-half): **-0.16** (full-game: 0.41). Same conclusion with 37% more data.

## Claim tested as written: Q1 possessions x Q1 efficiency (pace_test.py)
Q1 possessions = average of both teams' season pace / 4. Efficiency = Q1 points per estimated Q1 possession in earlier games. Season pace includes the test games, which favours this model, so the test is generous to it.

| Model (holdout 124 games) | MAE | vs league mean (95% range) |
|---|---|---|
| League mean | 4.620 | - |
| Pace x league efficiency | 4.594 | -0.03 (±0.04) |
| Original formula (points only) | 4.643 | +0.02 (±0.13) |
| **Claim as written** | 4.647 | +0.03 (±0.14) |
| As written, efficiency shrunk 50% to league | 4.586 | -0.03 (±0.08) |

- Pace spread is small (94.2 Hornets to 101.2 Hawks, about ±3.5%), worth about ±1 Q1 point. Noise is about 6.
- Expected possessions correlate 0.17 with the Q1 game total, so pace is the only real signal, and it is small.
- **The claim as written is no better than the points-only version, and neither beats the league average.**

## Full game (fullgame.py on 325 games, holdout = last 124)
- Original formula: 9.12 MAE, 60% winners. Ridge C/D/ensembles: 9.16 to 9.24, 55 to 58%. League mean: 9.34.
- With more data the simple original formula is the best full-game model on the holdout. The differences are inside noise (about ±0.4).
- Rest/back-to-back still doesn't help, even with correct dates.

## Bottom line
- More data, verified data and real pace all confirm round 2: **Q1 points can't be predicted much better than about 4.6 pts MAE**, and team-specific Q1 ratings add nothing.
- Best practical Q1 projection: league-average Q1 points (28.0 per team over 325 games), adjusted slightly by pace: Q1 pts ≈ 28.0 x (avg pace of the two teams / 98.1).

---

# Round 5: the formula for the full game, plus extra variables

Script: `fullgame_formula.py` (data: `season_games_full.csv`, `team_pace.csv`). Final scores, OT scaled to 48 min. Walk-forward; tuned on the first 123 testable games, scored on the last 124. "vs orig" is the paired difference from the original points-only formula, with a 95% range.

## Formula
- Possessions = average of both teams' season pace (Basketball-Reference).
- Off efficiency A = points A scored per 100 possessions in earlier games. Def efficiency B = points B allowed per 100.
- Projected pts A = possessions x (off eff A + def eff B) / 2 / 100.

## Holdout results (last 124 games)
| Model | Team MAE | vs orig | Total | Margin | Winner |
|---|---|---|---|---|---|
| League mean | 9.34 | +0.23 | 15.17 | 10.42 | 48% |
| Original, points only | 9.12 | 0 | 15.03 | 9.73 | 60% |
| **Formula with possessions** | 9.09 | -0.03 ±0.08 | 14.89 | 9.73 | 60% |
| **+ recency (30-day half-life)** | **9.05** | -0.06 ±0.10 | 14.83 | 9.79 | 59% |
| + home | 9.05 | -0.06 ±0.14 | 14.83 | 9.90 | 60% |
| + home + back-to-back | 9.14 | +0.03 | 14.88 | 9.99 | 58% |
| + home + b2b + rest days | 9.15 | +0.04 | 14.88 | 9.99 | 58% |
| + all incl. Cup | 9.05 | -0.06 | **14.65** | 9.99 | 58% |
| Opponent-adjusted regression (+ extras) | 9.18 to 9.32 | worse | | | 56 to 59% |
| Same without pace | 9.39 | +0.27 | | | 56% |

Shrinkage toward the league average was tuned and not chosen (k = 0).

## Measured effects (all 325 games, points per team)
- Home vs away: +1.3 (about +0.65 home, -0.65 away). Own back-to-back: -0.5. Opponent on back-to-back: +0.7. Each extra rest day vs opponent: +0.4. Cup game: -2.1.
- These are small next to about 9 pts of noise per team, so adding them doesn't reliably improve the holdout. Back-to-back and rest made it slightly worse. Cup slightly improves the game total.

## Conclusion
- Writing the formula with possessions and weighting recent games is the best version: 9.05 vs 9.12 for points only. The gain is small and within noise, but it is consistent in direction.
- Pace matters in the regression models (removing it costs about 0.2 pts). The pace snapshot includes the test games, so part of that may be lookahead.
- Recommended full-game formula:
  - poss = (pace A + pace B) / 2
  - weight each earlier game by 0.5^(days ago / 30)
  - pts A = poss x (weighted off eff A + weighted def eff B) / 2 / 100, then optionally +0.65 home / -0.65 away
- Expected error: about 9 pts per team, about 15 on the game total, about 60% of winners right.

---

# Round 6: backtest of the v2 model (box-score possessions, opponent-adjusted ratings, priors)

Script: `backtest_v2.py`. New data: `box_games.csv` (FGA, ORB, TOV, FTA for both teams in all 325 games, from Basketball-Reference team game logs; matches the ESPN file exactly on teams, scores and dates) and `ratings_2025_26.csv` (last season's adjusted ORtg/DRtg for the priors).

## Model tested
- Poss = average of both teams' FGA − ORB + TOV + 0.44·FTA.
- Weighted ridge: e = μ + O_i − D_j + h·s + β·b, shrunk toward last season's ratings × prior weight.
- PossHat = Pace_A + Pace_B − Pace_league. All pace values come from past games only.
- Targets are regulation-equivalent points (OT removed by minutes). Tuned on 123 games (T, λ, prior weight), scored on the last 124.

## Holdout (last 124 games)
| Model | Team MAE | vs R5 (95%) | Total | Margin | Winner | Brier |
|---|---|---|---|---|---|---|
| League mean | 9.35 | +0.31 | 15.21 | 10.29 | 49% | |
| Round-5 formula | **9.04** | 0 | **14.86** | **9.70** | **62%** | **0.231** |
| Round-5, no lookahead (box-score pace) | 9.09 | +0.05 ±0.12 | 15.05 | 9.71 | 62% | 0.231 |
| **v2 tuned (T=15, λ=5, prior 0.5)** | 9.22 | +0.18 ±0.21 | 15.03 | 10.25 | 57% | 0.241 |
| v2 without priors | 9.17 | | 15.03 | 10.09 | 57% | |
| v2 without home | 9.16 | | 15.03 | 9.94 | 60% | |
| v2 without back-to-back | 9.17 | | 14.98 | 10.21 | 58% | |
| v2 without recency | 9.40 | | 15.33 | 10.25 | 61% | |

- σ_m = 15.1 and σ_T = 17.9 (from the tune half). Total bias -0.2.
- v2 is overconfident: when it said 73% the team won 62%. The 80% range for totals held 71% of games.
- Fitted on all games: μ 111.1, h +0.54 per side (about +1.1 pts home edge per 100 poss), β +0.25 (back-to-back shows no penalty).

## Conclusion
- The v2 model is not better than the simpler round-5 formula. It is slightly worse on every measure, but within noise (±0.2).
- Pace lookahead in round 5 was harmless: rebuilding it from past box scores only moved MAE from 9.04 to 9.09.
- Opponent adjustment, last-season priors, home and back-to-back terms each add parameters that about 20 games per team can't support yet. Recency is the one ingredient that clearly helps (no recency: 9.40).
- Recommended: keep round 5 (now with box-score pace, no lookahead), σ_m ≈ 14 to 15. Re-test v2 in about 2 months, when opponent adjustment should start to pay.

---

# Round 7: v2 tuned over the user's parameter ranges

Script: `tune_v2.py`. Grid: T ∈ {20, 30, 45, 60, 90}, λ ∈ {3, 5, 8, 12, 20}, prior weight ∈ {0, .25, .5, .75}. σ_m ∈ 11–15 chosen by win log-loss; σ_T ∈ 15–22 chosen by normal log-likelihood of totals. All tuning is on the first 123 testable games; scoring is on the last 124.

- **Chosen settings:** T = 60, λ = 8, prior 0.25, σ_m = 11.0 (lower edge of the range), σ_T = 18.0.
- **T barely matters** within 20–90 (best tune MAE 9.399 to 9.407). **λ = 8 is clearly best** (3 → 9.45, 20 → 9.45).

| Holdout | Team MAE | Total | Margin | Winner | Win log-loss | Brier | 80% total range |
|---|---|---|---|---|---|---|---|
| v2 tuned | 9.28 | 15.16 | 9.98 | 60% | 0.681 | 0.243 | 73% |
| Round 5 (box-score pace) | **9.09** | **15.05** | **9.71** | **62%** | **0.657** | **0.233** | 77% |

- v2 minus round 5: +0.19 (±0.21). It's still a tie within noise, but round 5 is ahead again.
- **σ_m:** the tune half prefers 11, but that overfits. On the holdout, v2 at σ_m = 11 said 77% and won 63%. Holdout log-loss keeps improving up to σ_m ≈ 15–17 for v2, and is best at 14 for round 5. **Use σ_m ≈ 14–15**, which matches the residual SD of 15.3. Early-season games were more predictable than later ones, which misled the tuning.
- **σ_T = 18** fits both halves (residual SD 17.8).
- Final fit on all games: μ = 111.1, h = +0.64 per side (about 1.3 total), β = −0.40 (small back-to-back penalty).

---

# Round 8: injuries, rest and roster changes; comparison with the betting market (2026-12-06)

Scripts: `players.py` (box scores, player values, injury list), `evaluate.py` (walk-forward test), `pipeline.py` (now applies the adjustment).
Data: all 325 Basketball-Reference box scores (7,181 player-games, minutes and per-game BPM); last season's BPM as a prior; ESPN closing spread, total and moneyline for every game (`data/market_lines.csv`).

## Availability adjustment
Each player's value is v = (BPM − (−2)) × MPG / 48, with BPM shrunk toward last season (400-minute prior). A team's ratings already reflect who played in its recent games, so the adjustment is Δ = K · Σ v × (available tonight − recency-weighted share of recent games played). This one formula covers injuries, rest days and trades (a traded player counts for his new team). Who is available comes from the Basketball-Reference injury list plus `availability.csv`.

Walk-forward test on 247 games, using who actually played (an upper bound):

| K | Holdout team MAE | Margin MAE | Winner | Log-loss |
|---|---|---|---|---|
| 0 | 9.09 | 9.70 | 62% | 0.653 |
| 0.5 | 9.02 | 9.54 | 60% | 0.646 |
| 1.0 | 8.98 | 9.50 | 61% | 0.649 |

- The tune half preferred K = 0.25 and the holdout K = 0.75–1, so **K = 0.5** is used.
- The gain is small (about 0.2 margin MAE), because long absences are already in the ratings. It matters most for players who are newly out.

## Against the closing line (same 247 games, raw final scores)

| | Margin MAE | Total MAE | Win log-loss |
|---|---|---|---|
| **Closing line** | **10.66** | **14.17** | **0.607** |
| Model | 10.91 | 14.81 | 0.628 |
| Model + availability | 10.86 | 14.81 | 0.625 |

- Best blend weight on the model: margin +0.20 ± 0.21; total −0.43 ± 0.31. **The model adds nothing reliable to the closing line.**
- Correlation between the model's disagreement with the line and the actual result vs the line: margin +0.05, total −0.09.
- Against the spread: 132–115 (53.4%). With a disagreement of 3+ points: 67–49 (57.8%, p ≈ 0.07). That's not proven; it needs a few hundred more games.
- Totals: 103–144 (41.7%). Removing the model's +0.3 bias gives 45%. Don't use model totals against the market.
- Market favourites won 67% of games; the model's picks won 62%.

## Conclusion
- The market is clearly better than the model. Treat the model as a cross-check, not a source of bets.
- Re-run `python3 evaluate.py` every few weeks. The spread record at 3+ points is the number to watch.
- Closing lines for new games: ESPN game pages show them after the game. Collecting them needs Chrome, because ESPN blocks shell requests and betting sites don't load on this network.

## Addendum: Brier score and the second half (249 games, Dec 4 games added)

| | Whole season Brier | Holdout Brier | Holdout margin MAE | Holdout log-loss |
|---|---|---|---|---|
| Closing line | **0.2100** | 0.2365 | 9.74 | 0.666 |
| v1 (K=0) | 0.2183 | 0.2274 | 9.54 | 0.645 |
| v2 (K=0.5) | 0.2169 | **0.2246** | **9.39** | **0.639** |

- The market dominated the first half (Brier 0.183 vs 0.209; favourites won 73%). From 16 Nov, v2 beat the line on margin and probability, but the 95% bootstrap intervals include zero (margin [−0.25, 0.93], Brier [−0.004, 0.028]). Favourites won only 58% in that stretch.
- v2 against the spread on the holdout: 74–51 (59.2%).
- Report: `report_v1_vs_v2.tex`.

---

# Round 9: answers to the external review (2026-12-06)

Script: `review.py`. All errors use raw final scores. The earlier 15.19 vs 15.39 total MAE came from mixing per-48-minute and raw scores. Report rewritten: `report_v1_vs_v2.tex`.

1. **K selection was optimistic.** K = 0.5 was chosen after looking at the holdout. A nested walk-forward K (lowest margin MAE on earlier games) gives a mean K of 0.21 with perfect information and 0.44 with pre-game information; the latest choice is 0.5. The live pipeline keeps 0.5 on that basis.
2. **v1 vs v2, paired bootstrap:** every interval includes zero. Season, nested K, pre-game: Δ margin MAE +0.01 [−0.19, +0.22], Δ Brier −0.0012 [−0.006, +0.004]. In games with a large adjustment (|Δ| ≥ 3 or 5) the results go both ways. **v2 is not proven better than v1.**
3. **Pre-game information** (who played in the team's previous game) did no worse than perfect information. Its correlation with perfect information is only 0.27, so it's a rough proxy. Pre-game injury status should be recorded from now on.
4. **Betting records:** none is significant over the season (v2 ATS 137–112, z = 0.8). The first half was 61–63. The best-looking splits (z ≈ 2–2.7) are post-hoc. The market is significantly better in the first half (Brier +0.027 [+0.008, +0.047]). In the holdout the model is ahead, but not significantly, and favourites won only 58% in that stretch.
5. **Totals:** v1 = v2 by design, since the adjustment changes the margin only. 103–146 is a level lag: the model was 1.1 points too low in the first half and 3.4 too high in the holdout, as scoring fell. Its disagreement with the line has no information (corr −0.05 / −0.10). Fix to try: a faster league-level estimate.
6. **σ:** fitted walk-forward at 14.8–14.9, which doesn't improve Brier. The 12–13 figure applies around the market line (13.4 here).
7. **Minutes-based presence** was the best variant (holdout Δ MAE −0.31 [−0.69, +0.10]). It's promising and worth tracking on new games.
8. Vig removal: proportional.

**Decision:** keep v2 (K = 0.5), with its benefit unproven. No bets: sides follow the market blend (w ≈ 0.2), totals follow the market. Re-test after 300–400 more games.
