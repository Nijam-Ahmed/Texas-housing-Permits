# Forecasting monthly Texas housing permits

Can a model using recent permit counts beat the rule “use the same month last year”? Over 132 monthly forecasts from January 2015 through December 2025, log SARIMA reduces RMSE by 32.16% and calendar ARIMA by 33.32%. The simple seasonal rule wins the separate experiment that forecasts all of 2025 in December 2024.

[Read the paper]([paper/Texas_Permits_Reviewed.pdf](https://github.com/Nijam-Ahmed/Texas-housing-Permits/blob/33679691f69e2c5f3d328a45abf370b8e1f594f0/paper/Texas%20Housing%20Permits.pdf)) · [Open the dashboard source](https://nijam-ahmed.github.io/Texas-housing-Permits/)

## Reproduce the results

Open the project folder containing this README in Positron and choose **Terminal → New Terminal**. Use Python 3.12. On a Mac, paste the commands below. If `python3.12` is unavailable, install Python 3.12 from [python.org](https://www.python.org/downloads/) first.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_project.py
```

The first command creates a local Python environment. The second selects it. The third installs the project packages. The fourth runs the analysis, builds the figures and creates an offline dashboard preview. On Windows use `py -3.12 -m venv .venv` and run `.venv/Scripts/python.exe -m pip install -r requirements.txt` followed by `.venv/Scripts/python.exe run_project.py`.

Open **output/accuracy.csv**. For 2015–2025, the expected RMSE results are **2,926.27** for seasonal-naïve, **1,985.21** for log SARIMA, **2,563.27** for the broken trend, and **1,951.38** for calendar ARIMA. Differences in the final decimals can occur across numerical platforms. Open **docs/index.html** for the offline dashboard preview or render the Quarto source with `quarto preview dashboard/index.qmd`.

## What the models mean

- **Seasonal-naïve** uses the previous year's value for the same month. It is the comparison rule.
- **Log SARIMA** uses changes from last month and from last year. Its seasonal moving-average term comes close to undoing the annual difference.
- **Calendar ARIMA** keeps the change from last month and estimates a separate seasonal effect for each month. Its small advantage over SARIMA is statistically uncertain in the main test.
- **Broken trend** lets the average level and growth rate change. It helps describe Texas housing history. Some turning points became clear only after more data arrived.

## Data and software

Original saved CSV: U.S. Census Bureau, [TXBPPRIV via FRED](https://fred.stlouisfed.org/series/TXBPPRIV). Monthly units, not seasonally adjusted, January 2000–December 2025. The included file preserves the data used for this paper. New downloads may contain revisions. The [August 2025 Dallas District Beige Book](https://www.federalreserve.gov/monetarypolicy/beigebook202508-dallas.htm) supplies economic context. It is not a model input.

Tested numerical environment: Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, Matplotlib 3.10.8. Python 3.12 is recommended for the pinned package versions. Quarto is required only for rendering the Quarto dashboard. No API key is needed. The model likelihood is implemented using SciPy linear algebra. The independent refit differs slightly from the earlier draft's statsmodels estimates.

## Folder and script guide

| Location | Contents |
|---|---|
| data/raw/ | Original saved Census/FRED CSV |
| data/clean/ | Complete monthly series and its logarithm |
| code/analyze.py | Fits models, refits each forecast origin, checks break selection and unit roots, calculates accuracy and DM tests, and plots the main results |
| code/exhibits.py | Builds the data summary, calendar profile, cumulative losses and prediction-interval figure |
| code/dashboard.py | Builds the interactive display from saved model results |
| output/ | All numerical results and the seven figures cited in the paper |
| paper/ | Written paper as a PDF |
| dashboard/ | Quarto dashboard source and generated panel |
| docs/ | Self-contained offline preview |
| .github/workflows/ | Renders the Quarto dashboard and deploys it when you publish this repository and enable GitHub Pages |

The launcher runs the three analysis scripts in the order shown above. To check a particular result, use the following files.

| Paper exhibit | Numerical source or figure |
|---|---|
| Table 1, Figures 1–2 | summary.csv, raw_trend.png, calendar_profile.csv/.png |
| Table 2 | Four forecast definitions in code/analyze.py |
| Tables 3–4 | break_selection.csv and regimes.csv, rows ending December 2025 |
| Section 5.1, Table 5, Figure 3 | unit_root.csv, diagnostics.csv, differences.png |
| Tables 6–7 | accuracy.csv, period 2015–2025; dm_tests.csv, bandwidth 4 |
| Figures 4–5 | annual_errors.png, cumulative_gain.png; october_check.csv gives October contributions |
| Table 8, Figure 6 | accuracy.csv, periods 2025 updated/fixed; forecast_2025.png |
| Figure 7, Appendix A | calendar_interval.png and forecasts.csv |
| Break sensitivity | break_sensitivity.csv |

## Dashboard

The Quarto source is in `dashboard/index.qmd`. It includes the generated `panel.md`. The display shows raw and transformed permits, residual diagnostics, forecasts and accuracy by evaluation period. GitHub Actions renders the Quarto source for the public GitHub Pages site.
