# Sequence Model Results

## Summary

The GRU, which sees each game's full history, beats the MLP control, which sees only the current state, by a small but statistically reliable margin: test log loss 0.5211 vs 0.5238 and AUC 0.8132 vs 0.8109. Nearly all of the gain comes from long games. Before minute 20 the two models are indistinguishable; after minute 30 the GRU is clearly better.

## Model

A 2-layer GRU (hidden size 64, dropout 0.1 between layers, 40,577 parameters) reads a game one minute at a time and outputs a win probability at every minute through a linear head. Its prediction at minute t depends only on minutes 1 through t. It uses the same 15 features, the same rows, the same scaler and the same 70/15/15 game-level split as the baselines.

Training: Adam (learning rate 1e-3, weight decay 1e-4), batches of 64 games, gradient clipping at norm 1.0, binary cross-entropy averaged over every minute in the batch, up to 50 epochs with early stopping (patience 5 on validation log loss). Seeds 0, 1 and 2 stopped after 13, 16 and 10 epochs (best epochs 8, 11 and 5), taking 4 to 6 minutes each on a laptop CPU (AMD Ryzen 5 5500U).

## Test set performance (all minutes)

| Model | Log loss | AUC | Accuracy | Brier |
|---|---|---|---|---|
| MLP (current state), mean ± SD of 3 seeds | 0.5238 ± 0.0002 | 0.8109 ± 0.0002 | 0.7232 ± 0.0003 | 0.1770 ± 0.0001 |
| GRU (history), mean ± SD of 3 seeds | 0.5211 ± 0.0011 | 0.8132 ± 0.0009 | 0.7250 ± 0.0007 | 0.1760 ± 0.0004 |

**Paired comparison.** Averaging each model's predictions over its three seeds and resampling test games 1,000 times (all minutes of a game kept together):

- Log loss improvement: 0.0027, 95% CI [0.0012, 0.0042]
- AUC improvement: 0.0023, 95% CI [0.0012, 0.0034]

Both intervals exclude zero, and the GRU had lower log loss in all 1,000 resamples.

## Where the gain comes from

| Game minutes | Test rows | Log loss improvement per row | Share of total gain |
|---|---|---|---|
| 1 to 10 | 31,700 | -0.0007 | -9% |
| 11 to 20 | 30,439 | 0.0013 | 16% |
| 21 to 30 | 21,158 | 0.0036 | 32% |
| 31 to 40 | 5,685 | 0.0167 | 39% |
| 41 and later | 694 | 0.0770 | 22% |

At fixed minutes, the log loss difference is within noise at minutes 5, 10, 15, 20 and 25 (every 95% CI includes zero) and is significant at minute 30: an improvement of 0.0098, CI [0.0027, 0.0170], with AUC 0.885 vs 0.879.

## Interpretation

- **History adds information, but not where expected.** The hypothesis was that history would matter most early, when a snapshot carries little information. The data show the opposite: early on, the current state already captures what the timeline knows.
- **Long games are where the path matters.** Rows after minute 30 are 7% of the test set but produce 62% of the gain. One plausible reason: late in a long game, the cumulative differences (kills, gold) reflect the whole back-and-forth, while the GRU can see who has been gaining recently.
- **The effect is small in absolute terms.** A log loss gain of 0.0027 overall is real but modest. For most of a game, a well-chosen snapshot is nearly sufficient.

## Caveats

- The GRU has about 8 times as many parameters as the MLP (40,577 vs 5,249). The fact that the gain is concentrated in long games rather than spread evenly argues against capacity alone explaining it, but a larger MLP was not tested.
- Long games are a minority of the training data, so the late-game comparison rests on fewer games (1,301 test games reach minute 30).
- Results are from one random split; the bootstrap captures variation over test games but not over training sets.
