# eeg_emotion_decoding

Cross-session EEG emotion decoding with an evaluation harness built to keep the reported number honest.

The package (`eegdecode`) turns ragged EEG trials into log band-power features and evaluates classifiers with nested
leave-one-session-out cross-validation. Every result is reported under several normalization modes, from fully
inductive to transductive, next to a deliberately leaky random-fold contrast, a within-session permutation null, and
both trial-level and session-level bootstrap intervals.

## Install

Python 3.11 or later.

```bash
conda env create -f environment.yml      # pinned environment, installs the package in editable mode
conda activate eeg_emotion_decoding
```

or, in any virtual environment:

```bash
pip install -e ".[dev]"          # add ,seq for the torch sequence models
```

## Quickstart on synthetic data

No data download is needed. The synthetic generator produces class-dependent band-power differences on top of
per-session shifts that are larger than the class effect, which is the structure that makes cross-session EEG hard.

```bash
eegdecode list
eegdecode run all --config configs/synthetic.toml --out results/synthetic
pytest -q
```

`run all` builds features and runs the `ladder`, `leaky`, and `null` experiments. Outputs land in the `--out`
directory: `features.npz` (with provenance metadata), `ladder.csv`, `leaky.csv`, `null.csv`, `null_draws.csv`,
`run.log`, and `run_manifest.json`. Expected output from the shipped config (10 sessions, 4 classes, chance 25%):

| configuration | accuracy | session-bootstrap 95% CI |
|---|---|---|
| ridge, no normalization | 42.5% | 35.0 to 50.0 |
| ridge, global z (inductive) | 42.1% | 35.8 to 48.7 |
| ridge, calibration block, k = 6 | 62.5% | 58.3 to 66.7 |
| ridge, per-session z (transductive) | 70.8% | 65.4 to 77.5 |
| no normalization, random 5-fold (leaky) | 58.8% | 51.7 to 64.6 |
| permutation null (100 draws) | 24.9% ± 3.4 | p = 0.0099 |

## Using your own data

Write a loader that returns an `eegdecode.dataset.EEGDataset` and register it:

```python
from eegdecode.dataset import EEGDataset
from eegdecode.experiments import register_dataset

def load_my_data(root):
    ...
    return EEGDataset(trials=trials,            # list of (channels, samples) arrays, lengths may differ
                      labels=labels,            # integer class indices
                      sessions=sessions,        # one id per trial
                      fs=fs, ch_names=ch_names, label_names=label_names,
                      subjects=None, unlabeled=None, info={"source": "my_data"})

register_dataset("my_data", load_my_data)
```

Then set `[dataset] source = "my_data"` in a config. The dataset validates itself on construction (shapes, finite
samples, label range, unique channel names), and nothing downstream hardcodes a channel count, trial length, sampling
rate, or number of classes.

## Evaluation design

**The session is the unit.** EEG recorded in one sitting shares electrode impedances, cap placement, and the
participant's state. A classifier tested on trials from a session it has already seen can recognize the session
instead of the class. Every reported number is therefore leave-one-session-out, and the `leaky` experiment runs the
same features and model under random k-fold so the size of that inflation is measured rather than asserted.

**Hyperparameters are selected inside the training fold.** For every outer fold, the ridge penalty is chosen by an
inner leave-one-session-out over the training sessions only, with normalization re-applied inside each inner fold
exactly as in the outer one. The leakage tests scramble a held-out session's features and labels and check that the
selected penalty and the training-side transform do not change.

**Normalization modes are reported separately because they answer different questions.**

- `global` fits one scaler on the training sessions. It is fully inductive: a new session is scored with nothing but
  the trained model. This is the number for a decoder that must work on the first trial of a new session.
- `calib` z-scores the new session by its first *k* unlabeled trials only. It is inductive for every trial after the
  calibration block and corresponds to a short unlabeled recording at the start of each session.
- `session` z-scores each session, including the held-out one, by all of its own trials. It uses no held-out labels,
  but it does use the held-out session's unlabeled feature distribution, so it is transductive. It also leans on the
  class balance of the session: when every session holds the same number of trials per class, the session mean is a
  class-balanced mean.

Per-session normalization removes most of the session shift and is usually the best number, which is exactly why it
is never reported alone. A transductive figure quoted without its inductive counterpart overstates what a deployed
decoder would see.

**Intervals resample sessions as well as trials.** The trial bootstrap treats trials as independent; the session
(cluster) bootstrap resamples whole sessions and is wider whenever per-session accuracy varies, which it usually does.
Both are written to every result row. The permutation null shuffles labels within each session, preserving the
design, and refits the same estimator with the same fixed hyperparameters.

## Results on the original dataset

The pipeline was developed on a private single-subject challenge dataset (not distributed): 6 emotion classes,
14 labeled sessions, one trial per stimulus clip, class-balanced within each session. Chance is 16.7%.

| evaluation | accuracy (95% CI, trial bootstrap) |
|---|---|
| nested leave-one-session-out, per-session normalization (transductive) | 66.4% (61.3 to 71.4) |
| nested leave-one-session-out, fully inductive normalization | 51.2% |
| chance | 16.7% |

- The 66.4% configuration is ridge on log band power (6 bands, averaged over 2 s windows) with per-session
  z-scoring, which uses the unlabeled statistics of the test session. The fully inductive figure on the same features
  and protocol is 51.2%.
- Both figures exclude a fixed set of three noisy channels chosen by inspecting per-session variance. The automatic
  per-session detector that this repository uses by default scored 68.8% in the same transductive setting.
- On a blind held-out session, the dataset owner reported 17 of 24 trials correct (70%). The labels were never
  released, so this figure is not independently verifiable.
- In that setting, simple log band-power ridge outperformed EEGNet, window-sequence models (GRU and Transformer),
  and linear probes on three frozen pretrained EEG foundation models (CBraMod, EEGPT, and REVE, public weights).

### Planned

A loader for the public FACED dataset (CC-BY-4.0, NEMAR nm000112) will be added. FACED records one session per
person, so its results will use leave-one-subject-out, with per-subject normalization in place of per-session. See [docs/roadmap.md](docs/roadmap.md) for the experiment families still to be ported.

## Layout

```
src/eegdecode/
  dataset.py      EEGDataset and UnlabeledSplit interface, padding helper
  synthetic.py    synthetic generator with session shifts
  preprocess.py   filtering, per-session bad-channel detection, common average reference
  features.py     Welch and windowed PSD, band power, bad-channel masking
  featureset.py   feature builder and provenance-carrying cache
  eval.py         normalization modes, nested LOSO, model registry, leaky contrast, null, bootstrap
  reporting.py    shared result rows and logging
  experiments.py  experiment and dataset registries
  cli.py          `eegdecode` entry point
  seqmodels.py    GRU, Transformer, and residual models over window sequences (optional, torch)
  augment.py      sequence augmentations (optional, torch)
configs/          TOML configs
tests/            unit, leakage, and end-to-end tests on synthetic data
```

## License

MIT, see [LICENSE](LICENSE).
