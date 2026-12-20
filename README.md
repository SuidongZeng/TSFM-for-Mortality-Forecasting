# Mortality forecasting and actuarial pricing

**17 countries · 2005–2019 backtest · 2020–2034 projections**

This repository accompanies a study of fine-tuned time series foundation models for mortality forecasting, life insurance, annuities and longevity swaps. Open any table below to inspect archived results directly on GitHub. No installation is needed to read the results.

[All tables](results/) · [All figures](figures/) · [Replication guide](replication/README.md) · [Data and attribution](DATA.md)

## Find a result

| Section | Question | Archived results |
|---|---|---|
| 2 | How did mortality evolve? | [Fig. 1 · Age profiles](figures/Fig2_1.pdf) · [Fig. 2 · Changes since 2019](figures/Fig2_2.pdf) |
| 3 | How is TimesFM adapted? | [Fig. 3 · Architecture](figures/Fig3_1.pdf) |
| 4.3 | How accurate are the 16 forecasts? | [Table 2 · Mortality](results/T02_mortality.csv) |
| 4.4 | Which model components matter? | [Table 3 · Architecture](results/T03_architecture.csv) · [Table 4 · Loss](results/T04_loss.csv) |
| 4.5 | How accurate are historical premiums? | [Table 5 · Annuities](results/T05_annuities.csv) · [Table 6 · Term life](results/T06_term_life.csv) |
| 4.6 | How often does TimesFM win across countries? | [Table 7 · Mortality tests](results/T07_mortality_tests.csv) · [All five tests](replication/README.md#historical-backtests) |
| 4.7 | How sensitive are results to weights, intervals and dates? | [Table 8 · Equal weights](results/T08_equal_weights.csv) · [Table A.4 · Intervals](results/A04_intervals.csv) · [Table 9 · Two additional windows](results/T09_additional_windows.csv) |
| 5.1 | What do the projections look like? | [Fig. 4 · Forecasts](figures/Fig5_1.png) |
| 5.2 | How well do survival intervals perform? | [Table 10 · Dependence](results/T10_dependence.csv) |
| 5.3 | What are the projected premiums? | [Table 11 · Term life](results/T11_term_life.csv) · [Table 12 · Annuities](results/T12_annuities.csv) |
| 5.4 | How does the risk price affect swaps? | [Table 13 · Swap quotes](results/T13_swaps.csv) · [Table 14 · Loadings by age](results/T14_loadings_by_age.csv) · [Fig. 5 · Fixed rates](figures/Fig5_2.pdf) · [Fig. 6 · Premiums](figures/Fig5_3.pdf) |

Table 1 and the descriptive appendices document methods. Numerical files use the precision available in the experiment archives. Empty fields or dashes indicate unavailable measures. The [guide](replication/README.md) identifies the inputs, units and aggregation for each stage.

## Do I need to retrain the models?

**No training is needed to score the saved forecasts or simulate forward prices.** The CPU workflow uses archived predictions. Tables 3 and 4 use archived ablation summaries. Table 9 uses archived scores for the additional windows.

To regenerate neural forecasts from the underlying mortality series, obtain the relevant base models and train the adapters locally. This repository excludes pretrained and fine-tuned neural weights.

## Reproduce a table

Download and extract the repository. From its root, use Python 3.11 in a fresh environment.

~~~sh
python -m pip install -r requirements.txt
python -B replication/run.py historical
~~~

This command uses saved forecasts and runs on CPU. Open the new folder under **output/** for the historical tables and country losses. To inspect projected prices without simulating paths, use **python -B replication/run.py archived5**. For a new dependence fit and simulation, use **python -B replication/run.py future**.

| Directory | Contents |
|---|---|
| [results](results/) | Small CSV files organized by table number |
| [figures](figures/) | Six original figures with document metadata removed |
| [replication](replication/) | Code, data, saved forecasts and training records |
| output | Created on demand for each run |

