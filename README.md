# Power line fault detection

When a tree branch touches a covered power line, small electrical sparks called **partial discharge** appear in the insulation. They damage it over time. The line can fail, and a failing line can start a fire. The sparks are hard to see: they are tiny, very fast spikes on top of the normal 50 Hz wave, and radio signals make spikes too.

**The question:** can a model find partial discharge in the voltage signal of the line?

**Main result: a Matthews correlation coefficient (MCC) of 0.664** on the private test signals of the Kaggle competition [VSB Power Line Fault Detection](https://www.kaggle.com/c/vsb-power-line-fault-detection). It comes from one single, late submission, sent years after the competition ended, so it has no place in the ranking.

MCC is `1` for a perfect model and `0` for guessing. It was also the score of the competition. Accuracy would say little here: a model that always answers "healthy" is right 94% of the time and finds nothing.

## Results

![MCC of the models on three different sets of data](images/scores.png)

**The three panels use different data. They are not steps of one improvement.**

| Model | MCC | Measured on |
|---|---|---|
| **Improved model** | **0.664** | **Kaggle, private score: about 43% of the 20,337 test signals. The independent test** |
| Improved model | 0.638 | Kaggle, public score: the rest of the test signals |
| Improved model | 0.736 | 5-fold cross-validation on 6,969 labelled signals. Also used for the choices, so too optimistic |
| First neural network | 0.672 | The same cross-validation |
| First neural network | 0.619 | Own test part: 1,743 labelled signals, opened once |

- The Kaggle score is clearly below the cross-validation score. **0.664 is the number to trust.**
- The model and its threshold were frozen before the submission, and nothing was changed after seeing the score.
- The first network was not sent to Kaggle, so it is not known how much better the improved model is there.

## Data

The competition has 8,712 labelled signals from 2,904 measurements. In each measurement, the three wires of a line were recorded at the same moment. One signal covers 20 ms, one cycle of the 50 Hz grid, in 800,000 points. 525 signals (6.0%) are faulty.

The competition rules do not allow passing the data on. The signals, and the files made from them, are therefore **not in this repository**. Plots of single signals were left out of the notebooks as well, because the rules do not clearly allow them. The cells that draw them are still there.

## Method

**1. Look at the signals** ([notebook 01](notebooks/01_explore_signals.ipynb)). A high-pass filter removes the slow wave and leaves the spikes. Five numbers are measured for each signal, for example how many spikes there are. The simplest rule, "more than 220 spikes means faulty", is the score to beat.

**2. Train the first models** ([notebook 02](notebooks/02_train_model.ipynb)). Boosted trees on the measured numbers, and a small 1D convolutional network that looks at the signal itself. The data is split into 60% training, 20% validation and 20% test. The test part was opened once, after models and thresholds were fixed:

| Method | Test MCC | 95% range | Precision | Recall | Found | Missed | False alarms |
|---|---|---|---|---|---|---|---|
| One-number rule | 0.375 | 0.259 to 0.479 | 30.7% | 59.6% | 65 | 44 | 147 |
| Boosted trees | 0.564 | 0.415 to 0.694 | 63.2% | 55.0% | 60 | 49 | 35 |
| **Neural network (average of 3)** | **0.619** | **0.498 to 0.720** | **61.9%** | **67.0%** | **73** | **36** | **45** |

The network is clearly better than the rule: the difference is 0.244 (95% range 0.133 to 0.346). Network or trees is not settled: the difference is 0.055 (-0.056 to 0.171). The ranges come from drawing whole measurements at random, 10,000 times ([`confidence.py`](scripts/confidence.py)).

**3. Improve the model** ([notebook 03](notebooks/03_improve_model.ipynb)). The old test part was left out completely. One change was tried at a time, with 5-fold cross-validation on the other 6,969 signals (416 faulty). A change was kept only if the average MCC rose by at least 0.01 and at least 4 of the 5 folds got better. All attempts are shown, also the ones that did not help:

![Cross-validation scores of all attempts](images/attempts.png)

- **The final model** is LightGBM, the average of five random starts, on 174 numbers per signal. They describe the cleaned spikes, their shape, their position on the wave, the energy in frequency bands and the other two wires.
- **What helped most** was removing spikes that are not partial discharge, such as radio signals (+0.073).
- **What did not help:** three changes to the network, more numbers for LightGBM, and combining both models.
- **Compared with the first network**, false alarms fell from 176 to 77, but missed faults rose from 106 to 121 of 416.
- **Is the gain real?** Both models were trained again on two new divisions into folds. LightGBM was ahead each time, by 0.077 (95% range 0.026 to 0.127) and 0.056 (0.007 to 0.105). The new divisions use the same measurements, so this rules out a lucky division, not every kind of luck.

The three wires of one measurement look alike. In every split they stay together, so the model is never tested on a measurement it has already seen.

## Limits

- **Not suitable for safety decisions.** In cross-validation the final model misses more than one fault in four, and about one in five of its alarms is false. The lower Kaggle score suggests that it does worse on new signals.
- All signals come from one competition data set. The results say nothing about other lines or sensors.
- The 95% ranges do not include the luck of a different split or a different training run.
- The model looks at single recordings of 20 ms. It does not say where on the line the damage is, or how bad it is.

## How to run it

The results come from Google Colab. To run the notebooks on your own computer, install the libraries with `pip install -r requirements.txt` and start Jupyter in `notebooks/`. The files are then read from and written to [`data/`](data/README.md). This way was only tested with a small set of made-up signals.

1. **Accept the rules.** Sign in to Kaggle, open the [competition page](https://www.kaggle.com/c/vsb-power-line-fault-detection/rules), read the rules and accept them (button **Late Submission**).
2. **Create a token.** On Kaggle under **Settings → API**. In Colab, click the key icon, save the token as a secret named `KAGGLE_API_TOKEN` and allow the notebook to use it. On your own computer, set it as an environment variable with the same name. Never write the token into a cell.
3. **Run the notebooks in order.** On Colab, upload `power_line_features.csv` from notebook 01 before running 02 and 03.

| Notebook | What it does | Download | GPU |
|---|---|---|---|
| [`01_explore_signals`](notebooks/01_explore_signals.ipynb) | Looks at the signals, measures them, makes the split, finds the simple rule | 3 GB | No |
| [`02_train_model`](notebooks/02_train_model.ipynb) | Trains the first trees and network, opens the test part | 3 GB | Yes |
| [`03_improve_model`](notebooks/03_improve_model.ipynb) | Tries the improvements, freezes the best model, writes the file for Kaggle | 3 GB + 7 GB | For the network only |

Reading all signals once takes about 25 minutes on Colab in notebook 01. The Kaggle test signals took about 77 minutes in notebook 03.

`python scripts/figures.py` draws the two charts again. It needs no data.

## Files

```
notebooks/   the three notebooks, with their outputs
scripts/     95% ranges of the test scores, and the charts of this page
images/      the charts
data/        your local files (not in git)
```

## Credits

The data was recorded by the ENET Centre at VSB, Technical University of Ostrava, and published for the [Kaggle competition](https://www.kaggle.com/c/vsb-power-line-fault-detection). The code is under the [MIT license](LICENSE). The license does not cover the data.
