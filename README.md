# La Primitiva January ML study

A small study (January 2026) that asks one question: can machine learning models predict the next La Primitiva draw better than random guessing?

**Short answer: no.** No model beat random in a stable or significant way. Results changed a lot from run to run, and no p-value was below 0.05. This repo makes no claim of predictive power.

## Who did what

I chose the models and the test setup, ran the experiments and analysed the results. The code was written with an AI assistant (Claude), and I ran it myself on my Mac.

## Question

Given past January draws, can a model predict the 6 numbers of the next January draw with more matches than a random ticket? A random 6-number ticket matches about 6 x 6 / 49 = 0.735 numbers on average.

## Data

- Source file: a CSV of the full La Primitiva history (4,080 draws). It is not included in this repo, and I did not record where I downloaded it from.
- Columns: date, the 6 winning numbers, complementario, reintegro, joker. Read as `latin-1`.
- Only January draws are kept: 344 draws, from 1986 to 2026.
- The scripts read the file from a local path on my Mac. Change `PATH` in `main()` to run them on your own copy.

## Method

Each model predicts the 6 sorted numbers of the next draw as a regression problem. Predictions are rounded to whole numbers from 1 to 49, and the score is the average number of predicted numbers found in the real draw (out of 6).

| Model | Input | Training |
|---|---|---|
| ResNet (residual MLP) | previous draw | Adam, lr 0.001, MSE, 2,000 epochs |
| LSTM (2 layers, hidden 128) | last 5 draws | Adam, lr 0.001, MSE, 1,500 epochs |
| Transformer (2 encoder layers, d_model 64) | last 5 draws | Adam, lr 0.0005, MSE, 1,500 epochs |
| Random Forest (200 trees, depth 10) | 16 features from the previous draw | 5-fold time-series cross-validation |
| Gradient Boosting (one model per ball) | same 16 features | 80/20 chronological split, scored by MAE |

- Neural networks use a chronological 80/20 split (69 test draws for ResNet, 68 for LSTM and Transformer).
- Baseline: 1,000 random tickets for the neural networks (this number changes every run), a fixed 0.73 for Random Forest.
- Early stopping uses the training loss.

## Files

| File | What it does |
|---|---|
| `complete_ml_lottery_v1.py` | First full script. Crashed at the ensemble step. |
| `complete_ml_lottery_v2.py` | Same as v1, first fix of `EnsemblePredictor.predict()`. Ensemble still failed. |
| `complete_ml_lottery_v3.py` | Same as v1, second fix. Runs without errors. |
| `complete_ml_lottery_stability.py` | v3 with a new `main()`: trains ResNet, LSTM and Transformer 5 times each (1,000 epochs) and runs a t-test. |

## Results

Exact output from two full runs of `complete_ml_lottery_v3.py` (average matches out of 6):

| Model | Run 3 | Baseline (run 3) | Run 4 | Baseline (run 4) |
|---|---|---|---|---|
| ResNet | 0.551 | 0.728 | 0.768 | 0.684 |
| LSTM | 0.721 | 0.744 | 0.632 | 0.747 |
| Transformer | 0.794 | 0.756 | 0.735 | 0.733 |
| Random Forest | 0.705 | 0.730 | 0.705 | 0.730 |

Random Forest fold scores: 0.719, 0.579, 0.649, 0.754, 0.825. Gradient Boosting MAE: 5.896 in both runs.

The same model beats the baseline in one run and loses in the next (ResNet: -24% then +12%). That is noise, not signal.

Stability run (5 runs per model, 1,000 epochs, t-test against 0.73). These numbers come from my notes of the output, not from a saved log:

| Model | Mean | Std | Range | p-value |
|---|---|---|---|---|
| ResNet | 0.748 | 0.037 | 0.696 - 0.797 | 0.39 |
| LSTM | 0.788 | 0.051 | 0.721 - 0.853 | 0.09 |
| Transformer | 0.724 | 0.058 | 0.647 - 0.794 | 0.84 |

No model passed p < 0.05.

## Conclusion

No model beat random chance in a stable or significant way. An earlier run showed LSTM at 0.926, but later runs did not repeat it. A lottery draw is random, and these results fit that.

## Known weak points

- Rounding can give the same number twice, which lowers the match score.
- The random baseline is itself random, so improvement percentages are noisy.
- No fixed random seed for PyTorch, so every run differs.
- Early stopping uses training loss, not a validation set.
- The 10 frequency features are chosen using all data, including the test years (small look-ahead).
- The stability test has only 5 runs per model and one test split.
