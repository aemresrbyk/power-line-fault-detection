# Local files

The notebooks read and write their files here. Git ignores everything in this folder except this page, because the competition rules do not allow passing on the data or files made from it.

| File | Made by | Used by |
|---|---|---|
| `power_line_features.csv` | notebook 01 | notebooks 02 and 03 |
| `small_signals.npy` | notebook 02 | notebook 02 |
| `scores.csv` | notebook 02 | `scripts/confidence.py` |
| `part3_progress.pkl.gz` | notebook 03 | notebook 03, to continue in a new session |
| `small_signals.npz`, `part3_scores.csv` | notebook 03 | notebook 03 |
| `submission.csv` | notebook 03 | Kaggle |

The signals themselves are downloaded by `kagglehub` into its own folder.
