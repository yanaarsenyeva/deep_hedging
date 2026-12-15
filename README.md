# Deep hedging with historical SPY options

An empirical adaptation of [Deep Hedging by Buehler et al.](https://arxiv.org/abs/1802.03042) using listed SPY calls. Does optimizing for extreme losses help a neural hedge outperform a simple delta rule?

**Main result.** Training the richer network for CVaR 99% reduced its test CVaR 99% by 43.1% compared with training for CVaR 50%. The fixed band still recorded lower tail losses than either network. The paired 95% interval for the CVaR 50% difference between the fixed band and Full50 includes zero.

## Out-of-sample results

The test set contains 1,472 overlapping trades across 1,336 contracts. P&L is normalized to $100 of initial SPY exposure. Options are sold at the bid and bought back at the ask. The table assumes zero additional stock trading costs. Lower expected shortfall (ES, also called CVaR) is better.

| Strategy | Mean P&L | SD | ES 50% | ES 99% |
|---|---:|---:|---:|---:|
| Unhedged | −0.2736 | 1.7038 | 1.5617 | 6.9422 |
| Delta | 0.0644 | 0.5438 | 0.2804 | 2.7197 |
| Fixed band | 0.0610 | 0.5308 | 0.2740 | 2.5981 |
| Basic50 | 0.0991 | 0.9060 | 0.3928 | 5.3249 |
| Full50 | 0.0732 | 0.8196 | 0.3517 | 5.3402 |
| Basic99 | 0.0144 | 0.7017 | 0.4397 | 3.5030 |
| Full99 | 0.0094 | 0.6020 | 0.3830 | 3.0379 |

![Distribution and worst outcomes](output/losses.png)

## Research design

| Split | Signal years | Trades |
|---|---|---:|
| Training | 2011–2018 | 1,681 |
| Validation | 2019 | 220 |
| Test | 2020–2025 | 1,472 |

- Select one near-the-money call with 25–35 calendar days left per eligible signal date. Enter at the following close and exit after ten trading sessions. Hedge with SPY using lagged signals and include dividends. Drop trades crossing sample boundaries.
- Basic uses log moneyness, days to expiry and trailing 21-session volatility. Full adds implied volatility and spot-scaled gamma. Both use two hidden layers of eight units. The suffix indicates the training CVaR level. Choose a checkpoint and initialization on validation data.
- Compare with vendor delta and a fixed no-trade band. Select the band on 2019 CVaR 50% separately for each cost assumption. Evaluate frozen networks at 0, 1, 5 and 10 basis points per side of stock trading.
- Check sensitivity to overlapping windows, exclusion of 2020 and Newey–West lags. The 99% tail contains only 14.72 effective observations before accounting for dependence. Interpret the tail comparison as descriptive.

![Annual performance and transaction costs](output/stability.png)

## Research questions and evidence

| Question | Test result |
|---|---|
| Does targeting the worst 1% reduce extreme losses? | Full99 reduced ES 99% from 5.3402 to 3.0379 relative to Full50, at the cost of higher ES 50%. |
| Do option features help? | Adding implied volatility and scaled gamma reduced ES 50% by 10.5%. The 95% interval includes zero at lag 42. |
| Does the neural hedge beat delta? | Delta minus Full50 ES 50% was −0.0713. The 95% interval at lag 21 was [−0.2048, 0.0623]. |
| Does 2020 matter? | The gap narrowed to −0.0086 on the 2021–2025 subsample. |

![Initial positions by implied volatility](output/positions.png)

## Reproduce

Use Python 3.12 from the repository root on macOS or Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Source: [Historical SPY options and underlying prices](https://github.com/waterscep/sks-options-dataset-hist). Review the source terms before downloading. The current tree excludes raw quotes and trade-level outputs. If you already have the original real_sample.zip, place it in the repository root and skip preparation. Otherwise allow at least 12 GB free and run once with curl installed.

```bash
python -u prepare_spy.py
```

Train, evaluate and generate the report.

```bash
python -u run.py
python report.py
```

Open the generated `Report.html` locally for a report in Russian. The report narrative and README describe the reference run. Refresh the prose if the data or assumptions change. The upstream download tracks the main branch and may change. The reference archive SHA-256 is `9bef16eb499e0d1c6c4dda2e398a5ed4f32c7c9532435e0b45c5fa86ca9f602d`. Rebuilding ZIP metadata can change the hash even with identical CSV contents.

## Outputs and limits

[Scores](output/scores.csv) · [Annual results](output/annual.csv) · [Paired intervals](output/intervals.csv) · [Robustness](output/robustness.csv) · [Initial positions](output/positions.png)

The historical design uses one hedging asset and early close-out. The original paper's Heston prices are outside the scope of this study. No simulated price paths are used. Repeated IV values in the early sample motivated excluding 2008–2010. Missing-window exclusions can introduce selection bias. Financing, early assignment, execution depth and timestamp mismatches remain limitations.

## Code map

| File | Role |
|---|---|
| prepare_spy.py | Download the upstream database and extract historical quotes |
| run.py | Coordinate sample construction, model training and evaluation |
| src/data_preparation.py | Align observations, remove invalid windows and scale features |
| src/neural_network.py | Compute positions, differentiate CVaR and select Adam checkpoints |
| src/risk_measures.py | Compute fractional-tail expected shortfall and evaluation metrics |
| src/strategies.py | Apply the fixed band and compute net P&L with liquidation |
| src/backtesting.py | Compare models across fees, years and robustness samples |
| src/statistical_tests.py | Estimate paired HAC intervals and select disjoint windows |
| report.py | Build figures and the HTML report |

Run the checks from the repository root with `python -m unittest discover -s tests -v`.
Seven unit tests run without quotes. Three integration tests need the local archive.
The training loop also checks the analytical gradients by finite differences.
