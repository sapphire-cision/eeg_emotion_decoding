# Roadmap

The core in this repository covers feature building, the ridge baseline ladder across normalization modes, the leaky
random-fold contrast, the permutation null, and trial and session bootstrap intervals. The original analysis ran
several further experiment families on the same evaluation harness. They will be ported as registered experiments,
one family at a time, each with a synthetic-data test.

## Planned dataset loader

- A loader for the public FACED dataset (CC-BY-4.0, NEMAR nm000112), registered in `eegdecode.experiments.DATASETS`
  and returning an `EEGDataset`. Its results will be reported alongside the private-dataset results in the README.

## Experiment families to port

- **Feature and band ablations.** Leave-one-band-out and single-band rows, band weighting, frequency-resolution and
  window-length sweeps, trial-level versus window-mean pooling, high-pass cutoff, referencing (common average versus
  none), and channel-subset studies.
- **Alternative feature families.** Differential entropy, aperiodic (1/f) parameters, hemispheric asymmetry,
  covariance and connectivity features, wavelet and time-domain statistics.
- **Session alignment.** Euclidean and Riemannian alignment of covariances, CORAL-style whitening, shrinkage of the
  per-session scale toward the pooled scale, and the class-balance dependence of the calibration block.
- **Linear and tree baselines beyond ridge.** L1 and elastic-net logistic regression, shrinkage LDA, gradient-boosted
  trees, and small MLPs, all under the same nested protocol (the models are already in the registry).
- **Deep sequence models.** GRU and Transformer models over per-window band-power sequences, a residual model
  initialized from the ridge solution, augmentation ablations, and nested search over their hyperparameters (the
  models and augmentations are already in `eegdecode.seqmodels` and `eegdecode.augment`).
- **Raw-signal convolutional baselines.** EEGNet-style models on band-passed raw windows.
- **Frozen foundation-model probes.** Linear probes on embeddings from public pretrained EEG encoders (CBraMod,
  EEGPT, REVE base weights), including channel-position controls and a light fine-tune.
- **Self-supervised pretraining.** Spectral, masked, and contrastive objectives on the unlabeled pool, probed
  linearly, with a random-initialization control.
- **Ensembles and stacking.** Soft-vote and stacked ensembles across feature views and models, with fold-selection
  safeguards.
- **Robustness and audits.** Leave-one-day-out grouping, learning curves over the number of training sessions,
  drift over calendar time, per-class recall and confusion, and split-reliability checks.

## Infrastructure

- Optional cluster job templates (Slurm) as generic examples for the heavier families.
- Blind prediction for an `UnlabeledSplit`: refit on all labeled sessions and predict the unlabeled ones, under each
  normalization mode.
