# Results: does match history add information beyond the current state?

Test set: 1,539 matches, 36,004 match-minutes (minutes 1 to 25). Neural models are averaged over 3 seeds.

## Overall (all test rows)

| Model | Log loss | Brier | AUC | Accuracy | ECE |
|---|---|---|---|---|---|
| LR (gold + minute) | 0.5462 | 0.1852 | 0.795 | 71.3% | 0.026 |
| LR (all features) | 0.5373 | 0.1819 | 0.800 | 71.5% | 0.017 |
| MLP (2 x 64) | 0.5376 | 0.1821 | 0.799 | 71.5% | 0.011 |
| GRU (2 x 64) | 0.5350 | 0.1810 | 0.801 | 71.7% | 0.006 |

## Bootstrap (1,000 resamples of test matches)

| Comparison | Log-loss gap | 95% CI | Excludes zero |
|---|---|---|---|
| MLP minus GRU, overall | +0.0027 | [+0.0002, +0.0051] | yes |
| LR (all) minus GRU, overall | +0.0024 | [-0.0008, +0.0054] | no |
| LR (all) minus MLP, overall | -0.0003 | [-0.0041, +0.0032] | no |
| MLP minus GRU, minute 10 | +0.0030 | [-0.0009, +0.0067] | no |
| MLP minus GRU, minute 15 | +0.0028 | [-0.0009, +0.0070] | no |
| MLP minus GRU, minute 20 | +0.0044 | [-0.0009, +0.0092] | no |
| MLP minus GRU, minute 25 | +0.0122 | [+0.0035, +0.0213] | yes |

Per-minute gaps for every minute are in `results/gap_by_minute.json` and `results/fig_gap_by_minute.png`.

## Reading

- The GRU clears the pre-registered test against the MLP, but only just: the gap is 0.0027 and the interval's lower end is 0.0002.
- Against the strongest snapshot model (the all-features logistic regression) the GRU's edge is the same size (0.0024) but the interval includes zero.
- Most of the GRU's late-game edge over the MLP mirrors the logistic regression's edge over the MLP: the MLP is best before minute 12 and worst after minute 15. The GRU roughly matches the better snapshot model at each minute, so part of the "history" gain is the MLP's late-game weakness rather than history.
- The GRU is the best-calibrated model (ECE 0.006) and its three seeds agree closely (0.5355 to 0.5359); the MLP's seeds spread more (0.5370 to 0.5409).
- Overall: the observable per-minute state carries almost all of the information; history adds at most a small amount, detectable against the MLP control and not against the linear model on this test set.

Full numbers (per minute, the past-25 cohort, by tier group): `results/results.json`.
