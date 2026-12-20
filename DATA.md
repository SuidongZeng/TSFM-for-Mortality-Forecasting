# Data sources and reuse

## Human Mortality Database

HMD. Human Mortality Database. Max Planck Institute for Demographic Research (Germany), University of California, Berkeley (USA), and French Institute for Demographic Studies (France). [Human Mortality Database](https://www.mortality.org/).

The study uses HMD period life tables and the harmonized 1×1 death and exposure series. These aggregate estimates describe population groups. The life tables were converted to SQLite, stripped of local source paths and compressed. The [death and exposure series](replication/training/2004人口加权/inputs/hmd/) retain their original series headers. Header revision dates identify the series vintage, not the download date.

HMD-produced estimates are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [HMD user agreement](https://www.mortality.org/Data/UserAgreement) and [methods overview](https://www.mortality.org/Project/Overview). Original provider inputs retain their respective terms. The HMD licence applies to the HMD products only.

## Population weights

The population series uses the World Bank [Population, total](https://data.worldbank.org/indicator/SP.POP.TOTL) indicator. Historical, forward and sensitivity analyses use different weight years as specified in the [replication guide](replication/README.md). The saved values fix the weighting vintage for each experiment.

## Models and outputs

The archive contains model predictions, evaluation summaries and derived actuarial results for academic research. It excludes base checkpoints and trained neural weights, including validation and refit adapters. The numerical population weights are country shares used in evaluation and pricing.

For optional retraining, obtain the models from the original providers and review their terms before use.

- [TimesFM 3.0](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE)
- [Chronos-2](https://huggingface.co/amazon/chronos-2)
- [Timestral-209M](https://huggingface.co/mistralai/Timestral-209M/blob/main/LICENSE)
