# The Rise of Women's Soccer: A Data-Driven Case Study of Growth Trends and Performance Analytics

**DS 785 Capstone, University of Wisconsin MSDS · Aixa Helbringer-Escobar · Fall 2026**

This repository holds the complete code for my capstone project. It collects women's soccer data from StatsBomb and FBref, cleans and links the two sources, tests which performance metrics are changing over time and which are associated with winning, forecasts league-month goals and xG, and builds a match-win classifier. Every number in my presentations and technical paper is produced by these scripts.

## How the code is organized

Run the scripts in this order. Each one reads what the previous one wrote.

| Order | File | Project stage | What it does |
|---|---|---|---|
| 1 | [`capstone_pipeline.py`](capstone_pipeline.py) | Data collection, cleaning and preprocessing (Presentation 2) | Extracts StatsBomb events, builds team-match metrics, cleans FBref fixtures, links the two sources, preprocesses, loads SQLite, verifies every Presentation 2 figure and runs the SQL layer |
| 2 | [`capstone_sql_pipeline.sql`](capstone_sql_pipeline.sql) | Integration and modeling datasets | Data-quality checks, success variables, the StatsBomb–FBref join, modeling views and a SQL-vs-Python reconciliation. Run automatically by step 1 |
| 3 | [`capstone_eda.py`](capstone_eda.py) | EDA and feature engineering (Presentation 3) | Descriptive and inferential statistics, correlations and VIF, the two-stage metric screen, engineered features, ADF/KPSS stationarity tests, PCA and slide figures |
| 4 | [`capstone_models.py`](capstone_models.py) | Model building and evaluation (Presentation 4) | League-month forecasts (seasonal naive, OLS, ARIMA, Random Forest, XGBoost) and the match-win classifier (logistic regression, Random Forest, XGBoost), with tuning, test-set evaluation, error analysis and feature importance |
| 5 | [`capstone_final_figures.py`](capstone_final_figures.py) | Final presentation | Reads `model_results.json` and draws the two summary charts in the final deck (test RMSE by model; drop in AUC by feature). Fits no models |

### Sections of `capstone_pipeline.py`

| Section | Purpose |
|---|---|
| 0 – Setup | Libraries, folders, download helper with retry and a cache that survives interruptions |
| 1 – Extract | Every women's competition-season in StatsBomb Open Data: 1,310 matches, 4,504,875 events |
| 2 – Transform | Events → one row per team per match (pass %, possession %, shots on target, goals, xG); goals validated against official scores |
| 3 – Extract + clean FBref | Five top-flight leagues, 2013–2025: scope rules, franchise key, points per game and win rate |
| 4 – Integrate | Links StatsBomb and FBref teams by matching fixtures (66/66 teams, 99.56% of team records) |
| 5 – Preprocess | Missing data (no imputation), 1.5 × IQR outlier flags, log and z-score scaling, encoding, season-based train/validation/test split |
| 6 – Load | Writes 6 tables to `data/capstone.db` |
| 7 – Verify | Recomputes all 42 figures quoted in Presentation 2 and prints PASS/FAIL |
| 8 – SQL pipeline | Runs `capstone_sql_pipeline.sql` and prints its checks |

### What `capstone_eda.py` covers

1. Descriptive statistics and distribution shape (skewness, kurtosis, Shapiro–Wilk, Poisson dispersion)
2. Spearman correlations and variance inflation factors
3. Stage 1 of the screen: Mann–Kendall trend test per league and the Regional Kendall test across leagues, α = 0.05
4. Stage 2 of the screen: logistic regression of match win on each metric, match-clustered standard errors, Holm-adjusted α = 0.05
5. Feature engineering (differentials, lag and rolling features for the league-month series)
6. Stationarity of the league-month series (ADF and KPSS)
7. PCA on the standardized match-level features, fit on the training seasons
8. Slide figures and a PASS/FAIL check of every quoted number

### What `capstone_models.py` covers

- **A. Forecasting.** League-month average goals and xG per team-match. Exhaustive grid search scored by mean RMSE over season-blocked, expanding-window folds (k = 5 for goals, k = 3 for xG). Walk-forward test over 82 league-months in seasons ending 2024–25, refitting before each month. Scored with RMSE, MAE, MAPE and MASE, plus a Diebold–Mariano test (Harvey–Leybourne–Newbold correction, Holm-adjusted α = 0.05) against the seasonal naive.
- **B. Match-win classifier.** Nine in-match features (goals and the result excluded). Tuned with 5-fold stratified CV grouped by match, scored by log loss. Trained through 2022, validated on 2023, tested on 2024–25. Scored with ROC AUC, Brier score, log loss, accuracy and F1, plus paired bootstrap 95% CIs (2,000 resamples of matches).
- **Error analysis and interpretability.** Forecast errors by season month, classifier errors by outcome and xG margin, XGBoost SHAP values, permutation importance and logistic odds ratios.

## Data sources

- **StatsBomb Open Data**: https://github.com/statsbomb/open-data. Free for non-commercial research; data provided by StatsBomb.
- **FBref** (Sports Reference), through the pre-scraped pages in https://github.com/JaseZiv/worldfootballR_data. Used instead of scraping fbref.com directly.

Raw and processed data are not stored in this repository; the scripts download everything they need.

## How to run

```bash
pip install -r requirements.txt
python capstone_pipeline.py
python capstone_eda.py
python capstone_models.py
python capstone_final_figures.py
```

On Windows, `py` works in place of `python`. Keep all files in the same folder.

| Script | Runtime (my Windows laptop) | A successful run ends with |
|---|---|---|
| `capstone_pipeline.py` | 10–15 min on the first run (downloads about 300 MB, cached afterward) | `42/42 figures reproduced from the data`, and every Section 8 check shows `OK` |
| `capstone_eda.py` | A few minutes | `7/7 checks passed` |
| `capstone_models.py` | About 14 min | `11/11 checks passed` |
| `capstone_final_figures.py` | A few seconds | `7/7 checks passed` |

**Note on reproducibility:** XGBoost trains with multiple threads, so its results can differ slightly between machines. Every other model reproduces exactly. The numbers in my paper and presentations come from my own run on 11/6/2026.

## Outputs

- `data/capstone.db`: SQLite database with tables `sb_matches`, `sb_team_match`, `fb_team_match`, `team_season`, `team_crosswalk`, `fb_season_completeness`, the EDA feature tables `sb_team_match_features`, `league_month_features` and `league_season_eda`, and the views `v_integrated_team_season`, `v_league_season_trends`, `v_league_month_series` and `v_logistic_screen`
- `data/processed/`: modeling tables as CSV, `summary.json`, `eda_results.json`, `model_results.json`, test-set forecasts (`model_forecast_test_goals.csv`, `model_forecast_test_xg.csv`) and classifier predictions (`model_classifier_test.csv`)
- `figures/`: every figure used in the presentations and the technical paper (`p4_*.png` from the modeling script, `p5_*.png` from the final-figures script)

Read the database from R:

```r
library(DBI)
con <- dbConnect(RSQLite::SQLite(), "data/capstone.db")
trends <- dbGetQuery(con, "SELECT * FROM v_league_season_trends")
```

## Key results

- Only average home attendance trended significantly (Regional Kendall z = 4.14, p < 0.001); goals and xG did not.
- All six on-field metrics tested were significantly associated with winning (Holm-adjusted p < 0.001).
- OLS had the lowest test RMSE for league-month goals (0.23) and xG (0.14).
- Logistic regression was the best match-win classifier (test AUC 0.89); shots on target, xG created and xG conceded made up 52.56% of SHAP importance.
