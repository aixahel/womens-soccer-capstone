"""
===============================================================================
 DS 785 Capstone - The Rise of Women's Soccer
 Final Presentation: Results, Insights and Recommendations
 Author: Aixa Helbringer-Escobar
===============================================================================

Run capstone_pipeline.py, capstone_eda.py and capstone_models.py first. Then:
  py capstone_final_figures.py

This script does not fit any models. It reads the results that
capstone_models.py saved (data/processed/model_results.json) and draws the two
summary charts I use in my final presentation:

  p5_1_forecast_rmse.png            Test RMSE for every forecasting model,
                                    goals and xG side by side
  p5_2_permutation_importance.png   Drop in test AUC when each feature is
                                    shuffled (logistic regression), chance-quality
                                    metrics vs. possession

Both figures are saved to figures/, and the script ends with PASS/FAIL checks
that the numbers it plotted match the ones quoted on my slides.
"""

# =============================================================================
# SECTION 0 - SETUP
# =============================================================================
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = "data/processed/model_results.json"
os.makedirs("figures", exist_ok=True)

with open(RESULTS) as f:
    R = json.load(f)

# Same palette as my other figures so the final deck matches Presentations 3-4
INK, MUTED, GRID, SURFACE = "#16202E", "#6B7684", "#E3E6E4", "#F7F5EF"
ACCENT, GREY = "#177A52", "#A9B1BC"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.titleweight": "bold", "axes.titlesize": 16,
})

CHECKS = []


def check(name, ok):
    CHECKS.append((name, ok))
    print(f"    {'PASS' if ok else 'FAIL'}  {name}")


# =============================================================================
# SECTION 1 - FORECAST ACCURACY (p5_1)
# =============================================================================
print("[1] Forecast RMSE chart...")
MODEL_ORDER = ["Seasonal naive", "Linear regression", "ARIMA", "Random Forest", "XGBoost"]
LABELS = ["Naive", "OLS", "ARIMA", "RF", "XGB"]

fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.6), sharey=True)
for ax, key, title in zip(axes, ["forecast_goals", "forecast_xg"],
                          ["Goals per team-match", "xG per team-match"]):
    met = R[key]["metrics"]
    vals = [met[m]["RMSE"] for m in MODEL_ORDER]
    best = R[key]["best_model"]   # chosen on unrounded test RMSE in capstone_models.py
    colors = [ACCENT if m == best else GREY for m in MODEL_ORDER]
    bars = ax.bar(LABELS, vals, color=colors, width=0.7)
    for b, v, m in zip(bars, vals, MODEL_ORDER):
        lab = f"{v:.2f}\nLowest" if m == best else f"{v:.2f}"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, lab, ha="center", va="bottom",
                fontsize=13, color=ACCENT if m == best else INK,
                fontweight="bold" if m == best else "normal")
    ax.set_title(title, loc="left")
    ax.set_ylim(0, 0.36)
    ax.grid(axis="x", visible=False)
    for t in ax.get_xticklabels():
        if t.get_text() == "OLS":
            t.set_fontweight("bold"); t.set_color(INK)
axes[0].set_ylabel("Test RMSE (lower is better)")
fig.tight_layout()
fig.savefig("figures/p5_1_forecast_rmse.png", dpi=150)
plt.close(fig)

g, x = R["forecast_goals"]["metrics"], R["forecast_xg"]["metrics"]
check("OLS goals RMSE = 0.23", round(g["Linear regression"]["RMSE"], 2) == 0.23)
check("OLS xG RMSE = 0.14", round(x["Linear regression"]["RMSE"], 2) == 0.14)
check("OLS is the lowest-RMSE model for goals and xG",
      R["forecast_goals"]["best_model"] == "Linear regression"
      and R["forecast_xg"]["best_model"] == "Linear regression")

# =============================================================================
# SECTION 2 - PERMUTATION IMPORTANCE (p5_2)
# =============================================================================
print("[2] Permutation importance chart...")
perm = R["clf_permutation_auc_drop"]["Logistic regression"]
FEATURES = ["Shots on target", "xG created", "xG conceded", "Possession %"]
CHANCE_QUALITY = {"Shots on target", "xG created", "xG conceded"}
vals = [perm[f] for f in FEATURES]

fig, ax = plt.subplots(figsize=(10.6, 4.3))
ys = list(range(len(FEATURES)))[::-1]
ax.barh(ys, vals, height=0.55,
        color=[ACCENT if f in CHANCE_QUALITY else GREY for f in FEATURES])
for y_, v in zip(ys, vals):
    ax.text(v + 0.002, y_, f"{v:.3f}", va="center", fontsize=14, color=INK)
ax.set_yticks(ys)
ax.set_yticklabels(["Shots on target", "xG created", "xG conceded", "Possession"])
ax.set_xlim(0, max(vals) * 1.18)
ax.set_xlabel("Drop in test AUC when the feature is shuffled (logistic regression)")
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig("figures/p5_2_permutation_importance.png", dpi=150)
plt.close(fig)

shap = R["clf_shap_share_pct"]
top3 = round(shap["Shots on target"] + shap["xG conceded"] + shap["xG created"], 2)
check("Shots on target AUC drop = 0.141", round(perm["Shots on target"], 3) == 0.141)
check("Possession AUC drop = 0.018", round(perm["Possession %"], 3) == 0.018)
check("Top three chance-quality features = 52.56% of SHAP importance", top3 == 52.56)
check("Logistic regression test AUC = 0.89",
      round(R["clf_test"]["Logistic regression"]["AUC"], 2) == 0.89)

# =============================================================================
# SECTION 3 - SUMMARY
# =============================================================================
print(f"\n{sum(ok for _, ok in CHECKS)}/{len(CHECKS)} checks passed. "
      "Figures in figures/p5_1_forecast_rmse.png and figures/p5_2_permutation_importance.png")
