# Replication guide

[Return to the table index](../README.md) · [Data sources](../DATA.md) · [Run script](run.py)

Run commands from the repository root. The score and simulation workflows use saved forecasts. They require no API credentials, pretrained weights or network access after dependency installation. Each invocation creates a separate output directory. The first use expands a local copy of the [compressed life table](data/life.sqlite3.xz).

| Command | Scope |
|---|---|
| python -B replication/run.py data | Redraw Figures 1–2 and copy the architecture diagram |
| python -B replication/run.py historical | Tables 2–9, A.4 and supporting country losses |
| python -B replication/run.py archived5 | Extract Tables 10–14 from stored simulation summaries |
| python -B replication/run.py future | Refit dependence, simulate, price and redraw Figures 4–6 |
| python -B replication/run.py all | Data, historical backtests and forward simulation |

## Historical backtests

The [population forecasts](inputs/population/) cover 17 countries, two sexes, ages 20–100 and 15 forecast years. The annual key is pop, sex, age, year. The point prediction is pred_mx. Nine log mortality quantiles are supplied where available. Country losses average over sexes, ages and forecast years. The main aggregation uses 2004 population shares. ACE is the mean absolute gap in percentage points for 80%, 60%, 40% and 20% central intervals.

- **Tables 2, 5 and 6.** The score and premiums functions in run.py evaluate archived predictions. Age columns report RMSE by issue age across terms 1–15. The annual interest rate is 3%. Term life insurance pays 10,000 at year end.
- **Tables 3 and 4.** The historical command copies archived ablation summaries. Training options appear below. Crossing rates require the original unsorted quantiles.
- **Table 7.** The online CSV covers three mortality losses. The historical command generates T07.csv with both pricing losses as well. Each cell gives the number of countries with lower loss for TimesFM and a two-sided Wilcoxon signed-rank p-value adjusted by Holm within each loss. See paired_detail.csv for the underlying comparisons.
- **Table 8.** [Independent equal-weight forecasts](inputs/equal/) cover five methods. Eight common benchmarks use the same forecasts under both weighting schemes. The three zero-shot models are excluded.
- **Table 9.** The command ranks 13 methods per window. The main window uses saved predictions. Additional windows use the [archived precision](windows/window_scores.md). Detailed records for Timestral and Chronos-2 are in [windows](windows/结果/).
- **Table A.4.** Compare Gaussian intervals with [rolling intervals](inputs/rolling/) for four classical models. TimesFM uses its native quantiles in both comparisons.

## Forward projections

[Forward code](05_future/) uses 2020 population shares for portfolio pricing. The simulation stage needs several GB of free disk space. It works in a copy under output.

1. estimate.py and joint.py build residuals for 67 cohorts and compare 15-year intervals under three country folds. Table 10 reports coverage as a fraction in the archive and as a percentage in generated output. The labels iid, AR, AR_matched and constant denote independence, lag-one AR(1), cumulative-variance matched AR(1) and the persistent factor.
2. persistent.py and price.py use 10,000 paths and seed 20261215. Tables 11 and 12 give equal-sex point estimates and the 5th and 95th percentiles.
3. Table 13 reports fixed rates and premiums in basis points. Table 14 in results contains individual ages. The archived5 and future commands average coefficients across ages 75, 80 and 85. Figures are in work/paper.

## Optional model training

Use a separate working copy and environment for training. The [training sources](training/) include model-specific scripts, configurations and training records. Neural checkpoints and fitted adapter weights are excluded. Paths to checkpoints in training scripts refer to files created or supplied locally. The top-level requirements cover the CPU workflow. Retraining additionally needs compatible CUDA, PyTorch, safetensors and model-specific dependencies. Obtain pretrained models from their respective providers. Supply TIMESFM_RUNTIME and CHRONOS_WEIGHTS locally. Timestral accepts source and weight paths. The ten-year scripts use local configuration templates. Keep machine-specific settings outside published files.

The directories [population weights](training/2004人口加权/) and [equal weights](training/17国等权/) each contain model code (实验代码), configuration (实验配置) and fit records (实验记录). Files with the paper_ prefix implement the study specifications. Historical experiment records are preserved separately. The commands below run from the population-weight directory.

~~~sh
python -B 结果/GroupCal_v1/paper_fit.py
python -B 结果/GroupCal_v1/paper_fit.py --arch last
python -B 结果/GroupCal_v1/paper_fit.py --loss MPC
python -B 结果/GroupCal_v1/paper_fit.py --test-start 2000
python -B 结果/GroupCal_v1/paper_fit.py --test-start 2010
python -B -m 实验代码.paper_timestral_abc SOURCE WEIGHTS B_LR1e4
python -B -m 实验代码.paper_chronos2_front2 --lr 0.0001
python -B -m 实验代码.paper_mt3w
~~~

The architecture choices are front, last, all, plain and shared. Loss options are MP, MPO, MPC and MPOC. M denotes MAPE, P log pinball, O the monotonicity penalty and C the group calibration penalty. The forward fit is in [training/forward](training/forward/). Archived forecasts remain separate from new model outputs. This distribution has undergone static checks only.

