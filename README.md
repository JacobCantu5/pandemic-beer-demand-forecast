# Beer Demand Forecast under COVID-19

A daily beer sales forecast for February and March 2021, built in Excel. It corrects a company's pre-pandemic
forecast using active COVID-19 case counts, distancing rules and the holiday calendar.

**Result:** trained on December 2020 only and tested on January 2021, the case-based model cut the average daily error
(MAE) from 5.74 to **1.95**, a **66%** reduction compared with the old forecast. The test used January's actual case
counts.

**The February–March numbers are not a pure forecast.** The daily predictions are scaled to the actual monthly sales
totals, which were printed in a course notebook included with the project data. They also use the real case counts for
those months. See [What the model knew](#what-the-model-knew).

Course project for OPRE 4330, Global Logistics and Inventory Management, Fall 2026.

**Credit:** the idea of correcting the old forecast with active cases comes from the course materials, which follow
Simchi-Levi, Sun, Wu and Zhu, *Calibrating Sales Forecasts in a Pandemic Using Competitive Online Nonparametric
Regression*. The log-case model with distancing, the holiday adjustments and the company-event windows were added in this
project.

## Key finding: active cases explain most of the gap

The old forecast already captures weekday patterns and seasonality. What it misses is the pandemic effect, measured as
actual ÷ forecast sales. Across 32 regular weekdays in December and January:

| Variable | R² with actual ÷ forecast |
|---|---:|
| **Active cases today** | **0.83** |
| New deaths, 7-day average | 0.67 |
| Active cases 7 days earlier | 0.57 |
| Cumulative confirmed cases | 0.26 |
| New cases, 7-day average | 0.20 |
| Day of week | 0.04 |

The effect reverses: sales recover as active cases fall. Cumulative counts only ever rise, so they cannot show that.

## How each day is predicted

1. **Identify the region.** The case counts match South Korea's official figures, which gives the right holidays and
   distancing dates.
2. **Fit the pandemic effect** on regular December and January weekdays (R² = 0.94):

   `actual ÷ forecast = 4.76 − 0.400 · ln(active cases) − 0.116 · [Level 2.5 distancing]`

3. **Adjust for the calendar.** Sales are set to zero over Lunar New Year (Feb 11–13), which the old forecast missed,
   and raised 5% on the three working days before each holiday.
4. **Scale to the monthly total.** The remaining gap is spread over the month, with extra weight on likely
   company events such as a product launch and a price rise.

## What the model knew

| Month | Old forecast | Steps 1–3 only | Actual total (used in step 4) |
|---|---:|---:|---:|
| February 2021 | 693.4 (−8.8%) | 704.6 (−7.3%) | 760.4 |
| March 2021 | 855.2 (−29.3%) | 1,032.0 (−14.7%) | 1,210.1 |

Percentages show the difference from the actual total. Steps 1–3 use no February or March sales, but they do use the real
case counts, which would not have been known at the end of January.

## Blind January test

Every method was fitted on December only, then scored on January. Lower is better.

| Method | MAE with actual cases | MAE with cases held at Dec 31 level |
|---|---:|---:|
| Old forecast | 5.74 | 5.74 |
| Course reference solution (capped isotonic) | 2.87 | **4.40** |
| Instructor's method (additive isotonic) | **1.63** | 4.83 |
| This model | 1.95 | 4.83 |

The instructor's method was more accurate in this test. When future case counts are unknown, most of the improvement
disappears for every method, so a real forecast would depend heavily on predicting cases well.

## Files

| File | Contents |
|---|---|
| [`demand_forecast_model.xlsx`](demand_forecast_model.xlsx) | The full model with live formulas, including the sales and case data |
| [`solution.py`](solution.py) | Python version of the model; it reproduces the 59 predictions exactly |
| [`korea_active.csv`](korea_active.csv) | South Korea's official case counts for February and March 2021 |
| [`raw_data/`](raw_data) | Course data: daily sales, the old forecast, case counts and a blank submission template |
| [`submission.csv`](submission.csv) | Predicted sales for each of the 59 days |
| [`docs/report.pdf`](docs/report.pdf) | Two-page report: variable tests, method, validation and risks |

To explore the model, open the workbook and change a yellow cell on the `Inputs` sheet. The forecast recalculates.

To run the Python version:

```
pip install numpy pandas scikit-learn matplotlib openpyxl
python solution.py
```

It prints the variable tests and monthly totals, then writes the predictions and charts to the project folder.

## Limitations

- The `Backtest` sheet shows an MAE of 1.53 for this model. That version uses a weekend cutoff tuned on January, so the
  untuned 1.95 is reported here. The cutoff does not affect the February–March predictions.
- The company is not named in the data. The report infers that it is OB Beer (AB InBev Korea), and the event windows
  depend on that being right.
- How much of the gap to assign to company events is a judgment call that December and January data cannot test.
- The blind January comparison came from a separate script, `backtest.py`, that is not in this repository.
  `solution.py` runs a different backtest, in which each month's total sales are already known.
