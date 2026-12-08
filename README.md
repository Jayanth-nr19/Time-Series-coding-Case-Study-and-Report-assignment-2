# Household Electricity Demand Forecasting

**Assignment 2: Time Series Coding Case Study and Report**  
**Student:** Jayanth Nadipireddy  
**Student ID:** 24137094

## Project Overview

This project predicts household electricity demand for the next 24 hours using time-series forecasting methods. It compares traditional benchmark models, statistical models, machine learning models and a pretrained foundation model to identify which approach gives the most accurate forecasts.

## Dataset

The [UCI Individual Household Electric Power Consumption dataset](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) contains 2,075,259 minute-level records collected between December 2006 and November 2010.

- **Target variable:** `Global_active_power` (kW)
- **Data frequency:** Hourly averages
- **Forecast horizon:** 24 hours
- **Daily and weekly seasonal periods:** 24 and 168 hours
- **Evaluation:** Rolling-origin forecasting
- **Primary metric:** Mean Absolute Error (MAE)

Download the dataset [here](https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip).

## Methodology

| Part | Description |
| --- | --- |
| 1 | Data preparation, missing value handling, exploratory analysis, STL/MSTL decomposition, ADF and KPSS tests, ACF and PACF. |
| 2 | Forecasting problem definition, chronological splitting and evaluation metrics. |
| 3 | Mean, Naive, Daily Seasonal Naive, Weekly Seasonal Naive and Drift benchmarks. |
| 4 | SARIMA modelling with daily seasonality, AIC-based parameter selection and residual analysis. |
| 5 | SARIMAX models using lagged electrical measurements and time-based features. |
| 6 | XGBoost and Random Forest using 14 engineered features. |
| 7 | Zero-shot forecasting using Chronos-Bolt Small, including 80% prediction intervals. |
| 8 | Final comparison of all eleven models on a common testing period. |
| 9–10 | Discussion, limitations, practical recommendations and written report. |

The engineered features include 24-, 48- and 168-hour consumption lags, rolling means and standard deviation, hour and day-of-week features, a weekend indicator, and lagged reactive power, voltage and current intensity. Measurement-based features are shifted by at least 24 hours to avoid using future observations in day-ahead forecasts.

## Model Evaluation

The final comparison in Part 8 uses 14 daily forecast windows (336 hours), of which 320 have valid actual observations. The saved notebook ranks the models by MAE. Lower values are better for all four metrics.

| Rank | Model | MAE (kW) | RMSE (kW) | sMAPE (%) | MASE |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | **Chronos-Bolt** | **0.5087** | 0.7238 | **56.3672** | **0.5761** |
| 2 | SARIMA | 0.5300 | **0.7073** | 60.8706 | 0.6001 |
| 3 | XGBoost | 0.5444 | 0.7167 | 60.1789 | 0.6164 |
| 4 | SARIMAX - Combined | 0.5597 | 0.7313 | 63.5227 | 0.6338 |
| 5 | Weekly Seasonal Naive | 0.5723 | 0.7940 | 60.3678 | 0.6481 |
| 6 | SARIMAX - Measured | 0.5794 | 0.7489 | 65.0488 | 0.6561 |
| 7 | Random Forest | 0.5935 | 0.7503 | 63.6719 | 0.6720 |
| 8 | Daily Seasonal Naive | 0.6485 | 0.8902 | 68.3464 | 0.7343 |
| 9 | Mean | 0.7768 | 0.8950 | 78.2050 | 0.8796 |
| 10 | Drift | 1.4710 | 1.6778 | 99.0085 | 1.6656 |
| 11 | Naive | 1.4745 | 1.6806 | 99.1198 | 1.6696 |

## Key Findings

- Weekly Seasonal Naive was the strongest benchmark, showing the importance of weekly household electricity usage patterns.
- SARIMA achieved the lowest RMSE, making it a useful option when large errors are important.
- XGBoost performed better than Random Forest, although the contribution of each feature group was not tested separately.
- Chronos-Bolt achieved the lowest MAE, sMAPE and MASE, reducing MAE by 11.11% compared with the strongest benchmark.
- Chronos-Bolt is the preferred model based on the primary evaluation metric. SARIMA remains a simpler and more interpretable alternative.

## Project Files

- [Jupyter Notebook](24137094_Jayanth_Nadipireddy_Time_Series%286%29.ipynb) — complete code, exploratory plots, forecast visualisations and evaluation results.
- [Forecasting Report](24137094_Jayanth_Nadipireddy_Time_Series_Report_Final.pdf) — methodology, discussion, results and references.

Upload the notebook and PDF using these filenames, or update the links above if you rename the files.

## Installation and Usage

1. Download and extract the UCI dataset. Place `household_power_consumption.txt` in the same directory as the notebook.
2. Install the required Python libraries in your environment:

   ```bash
   python -m pip install jupyter pandas numpy matplotlib seaborn "statsmodels>=0.14" scikit-learn xgboost joblib tqdm torch chronos-forecasting
   ```

3. Open the notebook with Jupyter:

   ```bash
   jupyter notebook
   ```

4. Run the notebook cells in order. Internet access is needed to download the pretrained `amazon/chronos-bolt-small` model on the first run. The SARIMA grid search can take considerable time and writes its results to the `outputs/` directory.

## Limitations and Future Improvements

The saved outputs show full-dataset EDA but a shorter modelling sample ending in May 2007. The final results are from that shorter sample, not a four-year modelling run. Restart the kernel and run all cells to verify reproducibility; results may differ from the saved outputs. Training periods also differ between model types.

The final testing period is short, hourly averaging may hide sudden peaks, and prediction interval coverage and model runtimes were not compared systematically. Future work could use a longer evaluation period, consistent training windows, weather forecasts, feature-ablation tests and uncertainty evaluation.

## References

- Hebrail, G. and Berard, A. (2012). [Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54). UCI Machine Learning Repository.
- Hyndman, R.J. and Koehler, A.B. (2006). [Another look at measures of forecast accuracy](https://doi.org/10.1016/j.ijforecast.2006.03.001).
- Breiman, L. (2001). [Random forests](https://doi.org/10.1023/A:1010933404324).
- Chen, T. and Guestrin, C. (2016). [XGBoost: A scalable tree boosting system](https://doi.org/10.1145/2939672.2939785).
- Ansari, A.F. et al. (2024). [Chronos: Learning the language of time series](https://arxiv.org/abs/2403.07815).
- [Chronos-Bolt Small model card](https://huggingface.co/amazon/chronos-bolt-small).
