# Baseline Results

## Purpose

The project asks whether the history of a League of Legends match adds information about the winner beyond the current game state. The baselines answer the "current state only" half of that question. Each baseline sees a single snapshot of the game at minute t and never the path that led there. The proposed sequence model will see the full timeline up to minute t, so any improvement it shows over these baselines is the value of match history.

## Setup

- **Data:** 21,127 ranked solo/duo games (NA 7,183, KR 6,983, EUW 6,955, EUNE 6) collected from the Riot Games Match-V5 API. Games shorter than 10 full minutes (remakes and early surrenders) are excluded.
- **Unit of prediction:** one (game, minute) pair. For each game, every full minute from 1 to the last full minute before the game ends is a row. The final partial minute is excluded because it contains the nexus destruction and would leak the result.
- **Label:** 1 if blue side won, 0 otherwise. Blue side won 49.6% of games.
- **Features (15):** blue minus red differences in total gold, experience, creep score, champion levels, damage to champions, kills, towers, turret plates, inhibitors, dragons, Voidgrubs, Rift Heralds, Barons and Elder Dragons, plus the minute itself.
- **Split:** 70/15/15 by game (14,788 / 3,169 / 3,170 games; 417,163 / 90,415 / 89,676 rows). No game appears in more than one split.

## Models

1. **Logistic regression, gold only:** gold difference and minute. A naive floor.
2. **Logistic regression, all features:** the standard linear baseline.
3. **MLP, all features:** the "standard approach" control. Two hidden layers of 64 units, trained with three random seeds.

## Results on the test set (all minutes)

| Model | Log loss | AUC | Accuracy | Brier |
|---|---|---|---|---|
| Logistic regression (gold + minute) | 0.5482 | 0.7919 | 0.7095 | 0.1859 |
| Logistic regression (all features) | 0.5297 | 0.8068 | 0.7207 | 0.1791 |
| MLP (all features), mean ± SD of 3 seeds | 0.5238 ± 0.0002 | 0.8109 ± 0.0002 | 0.7232 ± 0.0003 | 0.1770 ± 0.0001 |

Lower is better for log loss and Brier score; higher is better for AUC and accuracy.

## Results by game minute

AUC:

| Model | Min 5 | Min 10 | Min 15 | Min 20 | Min 25 | Min 30 |
|---|---|---|---|---|---|---|
| Logistic regression (gold + minute) | 0.689 | 0.775 | 0.839 | 0.857 | 0.872 | 0.851 |
| Logistic regression (all features) | 0.681 | 0.779 | 0.849 | 0.873 | 0.889 | 0.877 |
| MLP (all features) | 0.691 | 0.782 | 0.849 | 0.874 | 0.890 | 0.879 |

Accuracy:

| Model | Min 5 | Min 10 | Min 15 | Min 20 | Min 25 | Min 30 |
|---|---|---|---|---|---|---|
| Logistic regression (gold + minute) | 0.644 | 0.702 | 0.747 | 0.771 | 0.785 | 0.772 |
| Logistic regression (all features) | 0.636 | 0.703 | 0.758 | 0.787 | 0.805 | 0.800 |
| MLP (all features) | 0.640 | 0.713 | 0.760 | 0.787 | 0.808 | 0.795 |

Log loss:

| Model | Min 5 | Min 10 | Min 15 | Min 20 | Min 25 | Min 30 |
|---|---|---|---|---|---|---|
| Logistic regression (gold + minute) | 0.646 | 0.579 | 0.493 | 0.467 | 0.447 | 0.483 |
| Logistic regression (all features) | 0.649 | 0.570 | 0.480 | 0.443 | 0.419 | 0.441 |
| MLP (all features) | 0.635 | 0.561 | 0.479 | 0.443 | 0.415 | 0.439 |

Test games still in progress at each minute: 3,170 (min 5), 3,170 (min 10), 3,152 (min 15), 2,821 (min 20), 2,247 (min 25), 1,301 (min 30).

## Observations

- **The MLP beats logistic regression, but only slightly.** The gap is 0.006 in log loss and 0.004 in AUC overall. Most of the predictable signal in the current state is close to linear.
- **Gold alone gets most of the way.** Gold difference and minute reach an AUC of 0.792, compared with 0.811 for the MLP using every feature.
- **Early minutes are hard for every model.** At minute 5, AUC is about 0.69 and accuracy about 64%. This is where match history has the most room to help, since the current state carries little information.
- **Accuracy levels off after minute 25.** The games still going at minute 30 are the close ones, which are harder to call from any snapshot.
- **The MLP is stable across seeds.** Standard deviations are below 0.001 on every metric. It reaches its best validation loss within 1 to 3 epochs, so early stopping ends training after 6 to 8 epochs.

## Target for the proposed model

To show that history adds information, the sequence model needs to beat the MLP's test log loss of **0.524** and AUC of **0.811**, given the same features, rows and split. The gains are most likely in the minute 5 to 15 range. The per-minute tables above are the comparison points.
