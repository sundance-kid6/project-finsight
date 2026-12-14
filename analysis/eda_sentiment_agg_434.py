"""
Project FinSight — Full-Scale 434-Company Aggregated Sentiment EDA
===================================================================
Performs exploratory data analysis on data/scored/sentiment_agg.csv —
the (company × year × section) aggregated FinBERT sentiment dataset
produced by consolidate_scores.py (434-company full S&P 500 sample,
2012–2021).

This script supersedes eda_sentiment_agg.py (93-company pilot).

Outputs (all to data/eda/figures/, prefixed f434_)
----------------------------------------------------
  f434_fig01_coverage.png
  f434_fig02_chunk_word_dists.png
  f434_fig03_strategy_iqr.png
  f434_fig04_score_dists_1A.png
  f434_fig04_score_dists_7.png
  f434_fig05_heatmap_1A.png
  f434_fig05_heatmap_7.png
  f434_fig06_label_composition.png
  f434_fig07_yoy_delta.png
  f434_fig08_std_net.png
  f434_fig09_1a_vs_7_scatter.png
  f434_fig10_kruskal.png
  f434_fig11_sector_boxplot.png
  f434_fig12_temporal_trend.png
  f434_fig13_membership_comparison.png
  f434_fig14_tenure_scatter.png
  f434_fig15_deletion_dynamics.png

Usage
-----
  python data/eda/eda_sentiment_agg_434.py
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT     = Path(__file__).resolve().parent.parent
AGG_CSV  = ROOT / "data" / "scored" / "sentiment_agg.csv"
MANIFEST = ROOT / "data" / "scored" / "run_manifest.json"
FIG_DIR  = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────────────────
PALETTE   = {"Item 1A": "#E05C5C", "Item 7": "#5C9BE0"}
NEUTRAL_C = "#9B9BB4"
BG        = "#1A1A2E"
PANEL     = "#16213E"
TEXT      = "#E8E8F0"
GRID      = "#2A2A4A"
GOLD      = "#FFD700"
ORANGE    = "#FF8C00"

def apply_dark_style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PANEL)
    ax.figure.patch.set_facecolor(BG)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.7)
    if title:  ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    if xlabel: ax.set_xlabel(xlabel, fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, fontsize=9)

def save(name: str):
    path = FIG_DIR / name
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=BG, edgecolor="none")
    plt.close("all")
    print(f"  [saved] {path.name}")

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(AGG_CSV)

# Normalize CIK for sector lookup
with open(MANIFEST) as f:
    manifest = json.load(f)

cik_to_sector = {}
for c in manifest["companies"]:
    try:
        key = str(int(str(c["cik"]).lstrip("0") or "0")).zfill(10)
        cik_to_sector[key] = c["sector"]
    except (ValueError, TypeError):
        pass

df["cik_norm"] = df["cik"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(10)
df["sector"] = df["cik_norm"].map(cik_to_sector).fillna("Unknown")

n_rows      = len(df)
n_companies = df["cik"].nunique()
n_years     = df["year"].nunique()
sections    = df["section"].unique().tolist()
years_sorted = sorted(df["year"].unique())

print(f"  Rows: {n_rows:,}  |  Companies: {n_companies}  |  Years: {n_years}  |  Sections: {sections}")

df_1a = df[df["section"] == "Item 1A"]
df_7  = df[df["section"] == "Item 7"]

strategies = [
    ("A_mean_net",    "A — Simple Mean Net"),
    ("B_wt_net",      "B — Length-Weighted Net"),
    ("C_prop_neg",    "C — Prop. Negative"),
    ("D_prop_pos",    "D — Prop. Positive"),
    ("E_net_prop",    "E — Net Proportion"),
    ("F_wt_neg_prob", "F — Wt. Neg. Prob"),
]
strategy_cols  = [s[0] for s in strategies]
strategy_names = [s[1] for s in strategies]


# ══════════════════════════════════════════════════════════════════════════════
# FIG 01 — Dataset Coverage (company × year grid)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[1] Dataset coverage grid...")

companies_sorted = sorted(df["name"].unique())

presence_1a = df_1a.groupby(["name", "year"]).size().unstack(fill_value=0).reindex(
    index=companies_sorted, columns=years_sorted, fill_value=0)
presence_7 = df_7.groupby(["name", "year"]).size().unstack(fill_value=0).reindex(
    index=companies_sorted, columns=years_sorted, fill_value=0)

fig, axes = plt.subplots(1, 2, figsize=(20, 48), facecolor=BG)
fig.suptitle("Fig 01 — Dataset Coverage: 434-Company Filing Presence (2012–2021)",
             color=TEXT, fontsize=14, fontweight="bold", y=1.001)

for ax, pres, title, cmap in [
    (axes[0], presence_1a, "Item 1A — Risk Factors", "Reds"),
    (axes[1], presence_7,  "Item 7 — MD&A",          "Blues"),
]:
    im = ax.imshow(pres.values, aspect="auto", cmap=cmap,
                   vmin=0, vmax=pres.values.max())
    ax.set_xticks(range(len(years_sorted)))
    ax.set_xticklabels(years_sorted, rotation=45, ha="right", color=TEXT, fontsize=8)
    ax.set_yticks(range(len(companies_sorted)))
    ax.set_yticklabels([n[:30] for n in companies_sorted], color=TEXT, fontsize=4)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold")
    ax.tick_params(colors=TEXT)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.set_facecolor(PANEL)

plt.tight_layout()
save("f434_fig01_coverage.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 02 — Chunk Count & Word Count Distributions
# ══════════════════════════════════════════════════════════════════════════════
print("[2] Chunk and word count distributions...")

fig, axes = plt.subplots(2, 2, figsize=(14, 9), facecolor=BG)
fig.suptitle("Fig 02 — Chunk Count & Total Word Distributions by Section (n=434 companies)",
             color=TEXT, fontsize=13, fontweight="bold")

metrics = [("n_chunks", "Chunks per Filing"), ("total_words", "Total Words per Filing")]

for row_i, (col, label) in enumerate(metrics):
    for col_i, (section_df, section_name) in enumerate([(df_1a, "Item 1A"), (df_7, "Item 7")]):
        ax  = axes[row_i][col_i]
        clr = PALETTE[section_name]
        vals = section_df[col].dropna()
        ax.hist(vals, bins=50, color=clr, alpha=0.85, edgecolor="none")
        ax.axvline(vals.mean(),   color="white",  lw=1.5, ls="--", label=f"Mean {vals.mean():.0f}")
        ax.axvline(vals.median(), color=GOLD,     lw=1.5, ls=":",  label=f"Median {vals.median():.0f}")
        apply_dark_style(ax, title=f"{section_name} — {label}", xlabel=label, ylabel="Count")
        ax.legend(fontsize=8, labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID)
        cv = vals.std() / vals.mean()
        ax.text(0.97, 0.94, f"CV={cv:.3f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color=TEXT,
                bbox=dict(facecolor=PANEL, edgecolor=GRID, boxstyle="round,pad=0.2"))

plt.tight_layout()
save("f434_fig02_chunk_word_dists.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 03 — Strategy IQR Ranking (why E wins)
# ══════════════════════════════════════════════════════════════════════════════
print("[3] Strategy IQR ranking...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG)
fig.suptitle("Fig 03 — Aggregation Strategy IQR Comparison (Cross-Company Discriminating Power)",
             color=TEXT, fontsize=13, fontweight="bold")

for ax, (section_name, section_df) in zip(axes, [("Item 1A", df_1a), ("Item 7", df_7)]):
    iqrs  = [section_df[c].dropna().quantile(0.75) - section_df[c].dropna().quantile(0.25)
             for c in strategy_cols]
    means = [section_df[c].dropna().mean() for c in strategy_cols]
    stds  = [section_df[c].dropna().std()  for c in strategy_cols]

    order = np.argsort(iqrs)[::-1]
    colors = [GOLD if i == order[0] else PALETTE[section_name] for i in range(len(strategy_cols))]
    colors_sorted = [colors[i] for i in order]
    names_ordered = [strategy_names[i] for i in order]
    iqrs_ordered  = [iqrs[i]           for i in order]

    bars = ax.barh(names_ordered, iqrs_ordered, color=colors_sorted, edgecolor="none", height=0.6)

    for bar, iq in zip(bars, iqrs_ordered):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{iq:.4f}", va="center", ha="left", fontsize=8, color=TEXT)

    apply_dark_style(ax, title=f"{section_name}", xlabel="IQR (Q75 − Q25)", ylabel="")
    ax.invert_yaxis()
    ax.set_xlim(0, max(iqrs_ordered) * 1.2)

plt.tight_layout()
save("f434_fig03_strategy_iqr.png")

print("  IQR rankings:")
for section_name, section_df in [("Item 1A", df_1a), ("Item 7", df_7)]:
    print(f"  {section_name}:")
    iqr_data = []
    for col, label in strategies:
        v = section_df[col].dropna()
        iqr = v.quantile(0.75) - v.quantile(0.25)
        iqr_data.append((label, v.mean(), v.std(), iqr))
    for rank, (label, mean, std, iqr) in enumerate(sorted(iqr_data, key=lambda x: -x[3]), 1):
        print(f"    #{rank} {label}: mean={mean:.4f}, std={std:.4f}, IQR={iqr:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 04 — Score Distributions (A–F), one figure per section
# ══════════════════════════════════════════════════════════════════════════════
print("[4] Score distributions (A–F)...")

for section_name, section_df, figname in [
    ("Item 1A", df_1a, "f434_fig04_score_dists_1A.png"),
    ("Item 7",  df_7,  "f434_fig04_score_dists_7.png"),
]:
    clr = PALETTE[section_name]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor=BG)
    fig.suptitle(f"Fig 04 — Aggregation Score Distributions — {section_name} (n=434 companies)",
                 color=TEXT, fontsize=13, fontweight="bold")

    for ax, (col, label) in zip(axes.flatten(), strategies):
        vals = section_df[col].dropna()
        ax.hist(vals, bins=50, color=clr, alpha=0.85, edgecolor="none")
        sw_stat, sw_p = stats.shapiro(vals.sample(min(len(vals), 5000), random_state=42))
        ax.axvline(vals.mean(),   color="white", lw=1.3, ls="--", label=f"Mean {vals.mean():.3f}")
        ax.axvline(vals.median(), color=GOLD,    lw=1.3, ls=":",  label=f"Med {vals.median():.3f}")
        sw_tag = f"SW p<0.0001" if sw_p < 0.0001 else f"SW p={sw_p:.4f}"
        apply_dark_style(ax, title=label, xlabel="Score", ylabel="Count")
        ax.legend(fontsize=7, labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID)
        ax.text(0.97, 0.94, sw_tag, transform=ax.transAxes,
                ha="right", va="top", fontsize=7, color=TEXT,
                bbox=dict(facecolor=PANEL, edgecolor=GRID, boxstyle="round,pad=0.2"))

    plt.tight_layout()
    save(figname)

print("  Shapiro-Wilk results:")
for section_name, section_df in [("Item 1A", df_1a), ("Item 7", df_7)]:
    for col, label in strategies:
        v = section_df[col].dropna()
        s, p = stats.shapiro(v.sample(min(len(v), 5000), random_state=42))
        verdict = "NON-NORMAL" if p < 0.05 else "NORMAL"
        p_str = "<0.0001" if p < 0.0001 else f"{p:.4f}"
        print(f"    {section_name} {label}: W={s:.4f}, p={p_str} => {verdict}")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 05 — Sentiment Heatmap: Company × Year (E_net_prop)
# ══════════════════════════════════════════════════════════════════════════════
print("[5] Heatmaps...")

for section_name, section_df, figname in [
    ("Item 1A", df_1a, "f434_fig05_heatmap_1A.png"),
    ("Item 7",  df_7,  "f434_fig05_heatmap_7.png"),
]:
    pivot = section_df.pivot_table(
        index="name", columns="year", values="E_net_prop", aggfunc="mean"
    ).reindex(columns=years_sorted)

    pivot = pivot.loc[pivot.mean(axis=1).sort_values().index]

    fig, ax = plt.subplots(figsize=(14, max(12, len(pivot) * 0.18)), facecolor=BG)
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn",
                   vmin=-1, vmax=1, interpolation="nearest")

    ax.set_xticks(range(len(years_sorted)))
    ax.set_xticklabels(years_sorted, color=TEXT, fontsize=9)
    ax.set_yticks(range(len(pivot)))
    ax.set_yticklabels([n[:32] for n in pivot.index], color=TEXT, fontsize=4.5)
    ax.set_title(f"Fig 05 — E_net_prop Heatmap — {section_name} (434 companies, Red=Negative, Green=Positive)",
                 color=TEXT, fontsize=11, fontweight="bold", pad=12)
    ax.tick_params(colors=TEXT)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)

    # Highlight 2020
    idx_2020 = years_sorted.index(2020)
    ax.axvline(idx_2020 - 0.5, color=ORANGE, lw=1.5, ls="--", alpha=0.8)
    ax.axvline(idx_2020 + 0.5, color=ORANGE, lw=1.5, ls="--", alpha=0.8)
    ax.text(idx_2020, -1.5, "2020\nCOVID", color=ORANGE, fontsize=7,
            ha="center", va="top", fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01)
    cbar.ax.tick_params(colors=TEXT, labelsize=8)
    cbar.set_label("E_net_prop", color=TEXT, fontsize=9)

    plt.tight_layout()
    save(figname)


# ══════════════════════════════════════════════════════════════════════════════
# FIG 06 — Label Composition by Section
# ══════════════════════════════════════════════════════════════════════════════
print("[6] Label composition...")

# Overall summary bars
fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=BG)
fig.suptitle("Fig 06 — FinBERT Label Composition by Company & Section (sorted by neg proportion)",
             color=TEXT, fontsize=13, fontweight="bold")

for ax, (section_name, section_df) in zip(axes, [("Item 1A", df_1a), ("Item 7", df_7)]):
    comp_grp = section_df.groupby("name")[["C_prop_neg", "D_prop_pos"]].mean()
    comp_grp["implied_neutral"] = 1 - comp_grp["C_prop_neg"] - comp_grp["D_prop_pos"]
    comp_grp = comp_grp.sort_values("C_prop_neg", ascending=True)

    idx    = range(len(comp_grp))
    bottom = np.zeros(len(comp_grp))
    for col, color, lbl in [
        ("D_prop_pos",       "#5CAD8C", "Positive"),
        ("implied_neutral",  NEUTRAL_C, "Neutral"),
        ("C_prop_neg",       "#E05C5C", "Negative"),
    ]:
        vals = comp_grp[col].values
        ax.barh(list(idx), vals, left=bottom, color=color, label=lbl, height=0.7)
        bottom += vals

    # Annotate means
    pn = section_df["C_prop_neg"].mean()
    pp = section_df["D_prop_pos"].mean()
    pneu = 1 - pn - pp
    ax.text(0.5, -0.04,
            f"Avg: {pp*100:.1f}% Pos  |  {pneu*100:.1f}% Neu  |  {pn*100:.1f}% Neg",
            transform=ax.transAxes, ha="center", fontsize=9, color=TEXT,
            bbox=dict(facecolor=PANEL, edgecolor=GRID, boxstyle="round,pad=0.3"))

    ax.set_yticks(list(idx))
    ax.set_yticklabels([n[:25] for n in comp_grp.index], color=TEXT, fontsize=4)
    apply_dark_style(ax, title=f"{section_name}", xlabel="Proportion", ylabel="")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=9, labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID, loc="lower right")

plt.tight_layout()
save("f434_fig06_label_composition.png")

print("  Section-level label averages:")
for section_name, sdf in [("Item 1A", df_1a), ("Item 7", df_7)]:
    pn = sdf["C_prop_neg"].mean()
    pp = sdf["D_prop_pos"].mean()
    print(f"    {section_name}: neg={pn:.3f}, pos={pp:.3f}, neutral={1-pn-pp:.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 07 — YoY Delta Distribution (Strategy G)
# ══════════════════════════════════════════════════════════════════════════════
print("[7] YoY delta distribution...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
fig.suptitle("Fig 07 — G_yoy_delta_net Distribution (Year-over-Year Change in B_wt_net)",
             color=TEXT, fontsize=13, fontweight="bold")

for ax, (section_name, section_df) in zip(axes, [("Item 1A", df_1a), ("Item 7", df_7)]):
    vals = section_df["G_yoy_delta_net"].dropna()
    clr  = PALETTE[section_name]
    ax.hist(vals, bins=60, color=clr, alpha=0.85, edgecolor="none")
    ax.axvline(0,          color="white",  lw=1.5, ls="--", label="Zero")
    ax.axvline(vals.mean(), color=GOLD,    lw=1.3, ls=":",  label=f"Mean {vals.mean():.4f}")

    vals_2020 = section_df[section_df["year"] == 2020]["G_yoy_delta_net"].dropna()
    if len(vals_2020) > 0:
        ax.axvline(vals_2020.mean(), color=ORANGE, lw=1.2, ls="-.",
                   label=f"2020 Mean {vals_2020.mean():.3f}")

    sk = stats.skew(vals)
    kt = stats.kurtosis(vals)
    ax.text(0.97, 0.94, f"Skew={sk:.2f}\nKurt={kt:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=TEXT,
            bbox=dict(facecolor=PANEL, edgecolor=GRID, boxstyle="round,pad=0.2"))
    apply_dark_style(ax, title=section_name, xlabel="ΔB_wt_net (YoY)", ylabel="Count")
    ax.legend(fontsize=8, labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID)

plt.tight_layout()
save("f434_fig07_yoy_delta.png")

print("  YoY Delta stats:")
for section_name, section_df in [("Item 1A", df_1a), ("Item 7", df_7)]:
    v = section_df["G_yoy_delta_net"].dropna()
    v2020 = section_df[section_df["year"] == 2020]["G_yoy_delta_net"].dropna()
    sk = stats.skew(v)
    kt = stats.kurtosis(v)
    print(f"    {section_name}: mean={v.mean():.4f}, std={v.std():.4f}, "
          f"skew={sk:.3f}, kurt={kt:.3f}, 2020_mean={v2020.mean():.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 08 — Within-Filing Volatility (std_net)
# ══════════════════════════════════════════════════════════════════════════════
print("[8] std_net (within-filing volatility)...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
fig.suptitle("Fig 08 — std_net: Within-Filing Chunk Sentiment Volatility (434 companies)",
             color=TEXT, fontsize=13, fontweight="bold")

for ax, (section_name, section_df) in zip(axes, [("Item 1A", df_1a), ("Item 7", df_7)]):
    vals = section_df["std_net"].dropna()
    clr  = PALETTE[section_name]
    ax.hist(vals, bins=50, color=clr, alpha=0.85, edgecolor="none")
    ax.axvline(vals.mean(),   color="white", lw=1.5, ls="--", label=f"Mean {vals.mean():.3f}")
    ax.axvline(vals.median(), color=GOLD,    lw=1.3, ls=":",  label=f"Median {vals.median():.3f}")
    apply_dark_style(ax, title=section_name,
                     xlabel="Std Dev of net_sentiment (within filing)",
                     ylabel="Count")
    ax.legend(fontsize=8, labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID)

plt.tight_layout()
save("f434_fig08_std_net.png")

print("  std_net stats:")
for section_name, section_df in [("Item 1A", df_1a), ("Item 7", df_7)]:
    v = section_df["std_net"].dropna()
    print(f"    {section_name}: mean={v.mean():.3f}, median={v.median():.3f}, "
          f"std={v.std():.3f}, min={v.min():.3f}, max={v.max():.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 09 — Item 1A vs Item 7 Scatter (E_net_prop)
# ══════════════════════════════════════════════════════════════════════════════
print("[9] 1A vs 7 scatter...")

merged_scatter = df_1a[["cik", "year", "E_net_prop", "sector"]].merge(
    df_7[["cik", "year", "E_net_prop"]].rename(columns={"E_net_prop": "E_net_prop_7"}),
    on=["cik", "year"]
)

pearson_r,  pearson_p  = stats.pearsonr(merged_scatter["E_net_prop"], merged_scatter["E_net_prop_7"])
spearman_r, spearman_p = stats.spearmanr(merged_scatter["E_net_prop"], merged_scatter["E_net_prop_7"])
mw_stat, mw_p = stats.mannwhitneyu(df_1a["E_net_prop"].dropna(),
                                    df_7["E_net_prop"].dropna(),
                                    alternative="two-sided")

print(f"  Pearson r={pearson_r:.5f}, p={pearson_p:.4f}")
print(f"  Spearman r={spearman_r:.5f}, p={spearman_p:.4f}")
print(f"  Mann-Whitney U={mw_stat:.0f}, p<1e-100" if mw_p < 1e-100 else f"  MW p={mw_p:.4e}")

fig, ax = plt.subplots(figsize=(10, 8), facecolor=BG)

sectors  = sorted(merged_scatter["sector"].unique())
cmap_tab = plt.colormaps["tab10"].resampled(max(len(sectors), 10))
for i, sec in enumerate(sectors):
    sub = merged_scatter[merged_scatter["sector"] == sec]
    ax.scatter(sub["E_net_prop"], sub["E_net_prop_7"],
               color=cmap_tab(i), alpha=0.5, s=20, label=sec, edgecolors="none")

m, b = np.polyfit(merged_scatter["E_net_prop"], merged_scatter["E_net_prop_7"], 1)
x_range = np.linspace(merged_scatter["E_net_prop"].min(), merged_scatter["E_net_prop"].max(), 100)
ax.plot(x_range, m * x_range + b, color="white", lw=1.5, ls="--", label="OLS fit")

ax.text(0.05, 0.97,
        f"n = {len(merged_scatter):,} matched pairs\nPearson r = {pearson_r:.5f} (p={pearson_p:.3f})\nSpearman r = {spearman_r:.5f} (p={spearman_p:.3f})",
        transform=ax.transAxes, va="top", ha="left", fontsize=9, color=TEXT,
        bbox=dict(facecolor=PANEL, edgecolor=GRID, boxstyle="round,pad=0.4"))

apply_dark_style(ax,
    title="Figure 3 - Item 1A vs Item 7: Net Proportion Correlation (by Sector, n=3,755 pairs)",
    xlabel="Item 1A E_net_prop",
    ylabel="Item 7 E_net_prop")
ax.legend(fontsize=7, labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID,
          loc="lower right", ncol=2)

plt.tight_layout()
save("f434_fig09_1a_vs_7_scatter.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 10 — Between-Company Signal (Kruskal-Wallis boxplot)
# ══════════════════════════════════════════════════════════════════════════════
print("[10] Kruskal-Wallis between-company signal...")

fig, axes = plt.subplots(1, 2, figsize=(20, 50), facecolor=BG)
fig.suptitle("Fig 10 — Between-Company E_net_prop Distribution (434 companies, sorted by median)",
             color=TEXT, fontsize=14, fontweight="bold", y=1.001)

for ax, (section_name, section_df) in zip(axes, [("Item 1A", df_1a), ("Item 7", df_7)]):
    groups = {name: grp["E_net_prop"].dropna().values
              for name, grp in section_df.groupby("name")
              if len(grp["E_net_prop"].dropna()) >= 2}
    medians = {n: np.median(v) for n, v in groups.items()}
    names_sorted = sorted(groups.keys(), key=lambda n: medians[n])
    vals_sorted  = [groups[n] for n in names_sorted]

    kw_stat, kw_p = stats.kruskal(*vals_sorted)
    print(f"  {section_name} Kruskal-Wallis: H={kw_stat:.2f}, p<0.0001" if kw_p < 0.0001
          else f"  {section_name}: H={kw_stat:.2f}, p={kw_p:.4f}")

    ax.boxplot(vals_sorted, vert=False, patch_artist=True,
               flierprops=dict(marker=".", markersize=2, color=PALETTE[section_name], alpha=0.4),
               medianprops=dict(color=GOLD, lw=1.2),
               whiskerprops=dict(color=TEXT, lw=0.6),
               capprops=dict(color=TEXT, lw=0.6),
               boxprops=dict(facecolor=PALETTE[section_name], alpha=0.4, edgecolor=TEXT, lw=0.5))

    ax.set_yticks(range(1, len(names_sorted) + 1))
    ax.set_yticklabels([n[:24] for n in names_sorted], fontsize=4, color=TEXT)
    ax.text(0.97, 0.02,
            f"Kruskal H={kw_stat:.1f}\np<0.0001",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=GOLD,
            bbox=dict(facecolor=PANEL, edgecolor=GRID, boxstyle="round,pad=0.3"))
    apply_dark_style(ax, title=section_name, xlabel="E_net_prop", ylabel="")

plt.tight_layout()
save("f434_fig10_kruskal.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 11 — Sector-Level Breakdown
# ══════════════════════════════════════════════════════════════════════════════
print("[11] Sector-level boxplots...")

fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=BG)
fig.suptitle("Fig 11 — E_net_prop by SIC Sector (434 companies)", color=TEXT,
             fontsize=13, fontweight="bold")

for ax, (section_name, section_df) in zip(axes, [("Item 1A", df_1a), ("Item 7", df_7)]):
    sec_groups = {sec: grp["E_net_prop"].dropna().values
                  for sec, grp in section_df.groupby("sector")}
    medians    = {s: np.median(v) for s, v in sec_groups.items()}
    secs_sorted = sorted(sec_groups.keys(), key=lambda s: medians[s])

    bp = ax.boxplot([sec_groups[s] for s in secs_sorted],
                    vert=False, patch_artist=True,
                    flierprops=dict(marker=".", markersize=4, color=PALETTE[section_name], alpha=0.5),
                    medianprops=dict(color=GOLD, lw=2),
                    whiskerprops=dict(color=TEXT),
                    capprops=dict(color=TEXT),
                    boxprops=dict(facecolor=PALETTE[section_name], alpha=0.5, edgecolor=TEXT))

    # Annotate n= per sector
    for i, sec in enumerate(secs_sorted):
        n_obs = len(sec_groups[sec])
        ax.text(ax.get_xlim()[1] * 0.99 if ax.get_xlim()[1] > 0 else 0.8,
                i + 1, f"n={n_obs}", va="center", ha="right", fontsize=7, color=TEXT)

    ax.set_yticks(range(1, len(secs_sorted) + 1))
    ax.set_yticklabels(secs_sorted, fontsize=9, color=TEXT)
    ax.axvline(0, color=TEXT, lw=0.8, ls="--", alpha=0.5)
    apply_dark_style(ax, title=section_name, xlabel="E_net_prop", ylabel="")

plt.tight_layout()
save("f434_fig11_sector_boxplot.png")

print("  Sector median E_net_prop (Item 1A | Item 7):")
for sec in sorted(df["sector"].unique()):
    v1a = df[(df["sector"] == sec) & (df["section"] == "Item 1A")]["E_net_prop"]
    v7  = df[(df["sector"] == sec) & (df["section"] == "Item 7")]["E_net_prop"]
    print(f"    {sec}: 1A_med={v1a.median():.3f} (n={len(v1a)})  |  7_med={v7.median():.3f} (n={len(v7)})")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 12 — Temporal Trend (cross-company median E_net_prop by year)
# ══════════════════════════════════════════════════════════════════════════════
print("[12] Temporal trend...")

fig, ax = plt.subplots(figsize=(14, 6), facecolor=BG)
ax.set_facecolor(PANEL)
fig.patch.set_facecolor(BG)

for section_name, section_df in [("Item 1A", df_1a), ("Item 7", df_7)]:
    yr_med = section_df.groupby("year")["E_net_prop"].median()
    yr_q25 = section_df.groupby("year")["E_net_prop"].quantile(0.25)
    yr_q75 = section_df.groupby("year")["E_net_prop"].quantile(0.75)
    yr_n   = section_df.groupby("year")["E_net_prop"].count()

    years = yr_med.index.values
    clr   = PALETTE[section_name]
    ax.plot(years, yr_med.values, color=clr, lw=2.5, marker="o", ms=6, label=section_name)
    ax.fill_between(years, yr_q25.values, yr_q75.values, color=clr, alpha=0.18)

    for yr, med in zip(years, yr_med.values):
        ax.annotate(f"{med:.3f}", (yr, med), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=7, color=clr)

ax.axvline(2020, color=ORANGE, lw=1.5, ls="--", alpha=0.8, label="2020 (COVID)")
ax.axhline(0,    color=TEXT,   lw=0.8, ls=":",  alpha=0.4)
apply_dark_style(ax,
    title="Fig 12 — Temporal Trend: Median E_net_prop by Year (IQR band shaded, n=434 companies)",
    xlabel="Fiscal Year",
    ylabel="Median E_net_prop")
ax.set_xticks(years_sorted)
ax.legend(fontsize=10, labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID)

plt.tight_layout()
save("f434_fig12_temporal_trend.png")

print("  Year medians:")
for section_name, section_df in [("Item 1A", df_1a), ("Item 7", df_7)]:
    yr_med = section_df.groupby("year")["E_net_prop"].median()
    print(f"  {section_name}: {dict(yr_med.round(4))}")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 13 — S&P 500 Membership: Member vs Non-Member Comparison
# ══════════════════════════════════════════════════════════════════════════════
print("[13] Index membership comparison...")

fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=BG)
fig.suptitle("Fig 13 — E_net_prop: S&P 500 Members vs Non-Members (434 companies)",
             color=TEXT, fontsize=13, fontweight="bold")

for ax, (section_name, section_df) in zip(axes, [("Item 1A", df_1a), ("Item 7", df_7)]):
    clr = PALETTE[section_name]
    mem_vals = section_df[section_df["is_sp500_member"] == 1]["E_net_prop"].dropna()
    non_vals = section_df[section_df["is_sp500_member"] == 0]["E_net_prop"].dropna()

    mw_stat_m, mw_p_m = stats.mannwhitneyu(mem_vals, non_vals, alternative="two-sided")

    parts = ax.violinplot([mem_vals.values, non_vals.values], positions=[1, 2],
                          showmedians=True, showextrema=True)
    for i, (pc, c) in enumerate(zip(parts["bodies"], [clr, NEUTRAL_C])):
        pc.set_facecolor(c)
        pc.set_alpha(0.6)
    parts["cmedians"].set_color(GOLD)
    parts["cbars"].set_color(TEXT)
    parts["cmaxes"].set_color(TEXT)
    parts["cmins"].set_color(TEXT)

    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"Members\nn={len(mem_vals):,}", f"Non-Members\nn={len(non_vals):,}"],
                       color=TEXT, fontsize=9)

    p_str = "<0.0001" if mw_p_m < 0.0001 else f"{mw_p_m:.4f}"
    ax.text(0.5, 0.97,
            f"Member med={mem_vals.median():.3f}   Non-member med={non_vals.median():.3f}\n"
            f"Mann-Whitney p={p_str}",
            transform=ax.transAxes, ha="center", va="top", fontsize=9, color=TEXT,
            bbox=dict(facecolor=PANEL, edgecolor=GRID, boxstyle="round,pad=0.3"))

    apply_dark_style(ax, title=section_name, xlabel="", ylabel="E_net_prop")

plt.tight_layout()
save("f434_fig13_membership_comparison.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 14 — Index Tenure vs E_net_prop Scatter
# ══════════════════════════════════════════════════════════════════════════════
print("[14] Index tenure scatter...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG)
fig.suptitle("Fig 14 — Index Tenure vs E_net_prop (S&P 500 Members Only)",
             color=TEXT, fontsize=13, fontweight="bold")

for ax, (section_name, section_df) in zip(axes, [("Item 1A", df_1a), ("Item 7", df_7)]):
    clr = PALETTE[section_name]
    sub = section_df[section_df["is_sp500_member"] == 1].dropna(subset=["index_tenure_days", "E_net_prop"])
    tenure_yrs = sub["index_tenure_days"] / 365.25

    ax.scatter(tenure_yrs, sub["E_net_prop"], color=clr, alpha=0.3, s=15, edgecolors="none")

    # Regression line
    if len(sub) > 2:
        m, b = np.polyfit(tenure_yrs, sub["E_net_prop"], 1)
        x_range = np.linspace(tenure_yrs.min(), tenure_yrs.max(), 100)
        ax.plot(x_range, m * x_range + b, color=GOLD, lw=2, ls="--", label="OLS trend")

    rho, p_rho = stats.spearmanr(tenure_yrs, sub["E_net_prop"])
    p_str = "<0.0001" if p_rho < 0.0001 else f"{p_rho:.4f}"
    ax.text(0.05, 0.97,
            f"n = {len(sub):,}\nSpearman ρ = {rho:.3f}\np = {p_str}",
            transform=ax.transAxes, va="top", ha="left", fontsize=9, color=TEXT,
            bbox=dict(facecolor=PANEL, edgecolor=GRID, boxstyle="round,pad=0.4"))
    print(f"  {section_name} tenure: rho={rho:.3f}, p={p_str}, n={len(sub)}")

    apply_dark_style(ax, title=section_name,
                     xlabel="Years in S&P 500 Index",
                     ylabel="E_net_prop")
    ax.legend(fontsize=9, labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID)

plt.tight_layout()
save("f434_fig14_tenure_scatter.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 15 — Pre-Deletion Sentiment Dynamics
# ══════════════════════════════════════════════════════════════════════════════
print("[15] Pre-deletion dynamics...")

n_del_total = df["is_deleted_next_year"].sum()
print(f"  Total deletion-flagged observations: {n_del_total}")

fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=BG)
fig.suptitle(f"Fig 15 — Pre-Deletion vs Remaining Firms: E_net_prop Comparison (n={n_del_total} deletion events)",
             color=TEXT, fontsize=13, fontweight="bold")

for ax, (section_name, section_df) in zip(axes, [("Item 1A", df_1a), ("Item 7", df_7)]):
    clr = PALETTE[section_name]
    del_vals = section_df[section_df["is_deleted_next_year"] == 1]["E_net_prop"].dropna()
    rem_vals = section_df[section_df["is_deleted_next_year"] == 0]["E_net_prop"].dropna()

    mw_stat_d, mw_p_d = stats.mannwhitneyu(del_vals, rem_vals, alternative="two-sided")

    parts = ax.violinplot([rem_vals.values, del_vals.values], positions=[1, 2],
                          showmedians=True, showextrema=True)
    colors_del = [clr, ORANGE]
    for pc, c in zip(parts["bodies"], colors_del):
        pc.set_facecolor(c)
        pc.set_alpha(0.6)
    parts["cmedians"].set_color(GOLD)
    parts["cbars"].set_color(TEXT)
    parts["cmaxes"].set_color(TEXT)
    parts["cmins"].set_color(TEXT)

    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"Remaining\nn={len(rem_vals):,}", f"Deletion ≤365d\nn={len(del_vals)}"],
                       color=TEXT, fontsize=9)

    p_str = "<0.0001" if mw_p_d < 0.0001 else f"{mw_p_d:.4f}"
    sig = "✓ SIGNIFICANT" if mw_p_d < 0.05 else "✗ Not significant"
    ax.text(0.5, 0.97,
            f"Remaining med={rem_vals.median():.3f}   Deletion med={del_vals.median():.3f}\n"
            f"Mann-Whitney p={p_str}  {sig}",
            transform=ax.transAxes, ha="center", va="top", fontsize=9, color=TEXT,
            bbox=dict(facecolor=PANEL, edgecolor=GRID, boxstyle="round,pad=0.3"))

    apply_dark_style(ax, title=section_name, xlabel="", ylabel="E_net_prop")
    print(f"  {section_name}: del_med={del_vals.median():.3f}, rem_med={rem_vals.median():.3f}, "
          f"n_del={len(del_vals)}, MW p={p_str}")

plt.tight_layout()
save("f434_fig15_deletion_dynamics.png")


# ══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  EDA COMPLETE — 434-Company Full Scale Summary")
print("=" * 65)
print(f"  Total rows:            {n_rows:,}")
print(f"  Companies:             {n_companies}")
print(f"  Total chunks scored:   {df['n_chunks'].sum():,}")
print(f"  Total words covered:   {df['total_words'].sum():,}")
print(f"  Item 1A rows:          {len(df_1a):,}")
print(f"  Item 7 rows:           {len(df_7):,}")
print(f"  Years:                 {df['year'].min()}–{df['year'].max()}")
print(f"  Sectors:               {df['sector'].nunique()}")
print(f"  std_net NaN:           {df['std_net'].isnull().sum()} (single-chunk filings)")
print(f"  G_yoy_delta NaN:       {df['G_yoy_delta_net'].isnull().sum()} (first year per company/section)")
print(f"  S&P 500 member obs:    {df['is_sp500_member'].sum():,}")
print(f"  Non-member obs:        {(df['is_sp500_member']==0).sum():,}")
print(f"  Deletion events (obs): {df['is_deleted_next_year'].sum()}")
print(f"\n  Figures saved to:      {FIG_DIR}")
print("=" * 65)
