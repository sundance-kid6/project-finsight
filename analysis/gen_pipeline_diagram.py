"""
Pipeline Flow Diagram Generator for Project FinSight.
Generates a horizontal architecture diagram of the ingestion pipeline
and saves it as a PNG asset for embedding in the executive manager report.

Usage: python analysis/gen_pipeline_diagram.py
Output: reports/figures/pipeline_flow.png
"""

import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for headless/Docker environments
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ── Colour palette ────────────────────────────────────────────────────────────
BG_COLOUR       = "#0F1117"   # near-black canvas
BOX_COLOUR      = "#1C2333"   # dark blue-grey box fill
BORDER_COLOUR   = "#3B82F6"   # electric blue border
ARROW_COLOUR    = "#60A5FA"   # lighter blue arrows
TITLE_COLOUR    = "#F1F5F9"   # almost white
LABEL_COLOUR    = "#E2E8F0"   # white-ish node label
SUB_COLOUR      = "#94A3B8"   # slate grey sub-label
METRIC_COLOUR   = "#34D399"   # green for metric callouts
WARNING_COLOUR  = "#FBBF24"   # amber for highlight node

# ── Node definitions ──────────────────────────────────────────────────────────
# Each tuple: (x_center, title, subtitle, metric, border_override)
NODES = [
    (0.08, "HF Hub",          "khaihernlow/\nfinancial-reports-sec",  "~13.4 GB\nremote archive",  BORDER_COLOUR),
    (0.28, "Stream Generator", "fsspec / aiohttp\nlazy HTTP iterator",  "Zero full-download\nmemory pressure",  BORDER_COLOUR),
    (0.50, "Portfolio Filter", "CIK & Ticker Match\nAAPL · COST\nSAVE · CVNA",                     "4 target companies\nfrom 10-digit CIK",  BORDER_COLOUR),
    (0.72, "Regex Triage",     "FINANCIAL_VALUE_PATTERN\nDate & CIK validation",                    "5.3 ms avg · 726 MB\npeak RAM",            WARNING_COLOUR),
    (0.92, "JSONL Checkpoint", "data/interim/\ningested_filings.jsonl",                             "5.4 MB output\n57 filings captured",  METRIC_COLOUR),
]

BOX_W  = 0.155   # fraction of figure width
BOX_H  = 0.48    # fraction of figure height
Y_CEN  = 0.50    # vertical centre of all boxes

# ── Figure setup ──────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(18, 5.5))
fig.patch.set_facecolor(BG_COLOUR)
ax.set_facecolor(BG_COLOUR)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

# ── Title ─────────────────────────────────────────────────────────────────────
fig.text(
    0.5, 0.97,
    "Project FinSight — Phase 1: High-Throughput Stream Ingestion & Property Triage",
    ha="center", va="top", fontsize=13, fontweight="bold",
    color=TITLE_COLOUR, fontfamily="DejaVu Sans"
)
fig.text(
    0.5, 0.91,
    "Data flows lazily from the Hugging Face SEC archive through a deterministic portfolio filter and sub-millisecond regex engine before landing in a local JSONL checkpoint.",
    ha="center", va="top", fontsize=8.5,
    color=SUB_COLOUR, fontfamily="DejaVu Sans"
)

# ── Draw boxes and labels ─────────────────────────────────────────────────────
box_positions = []  # track (left_x, right_x) in axes coords for arrow endpoints

for (x_cen, title, subtitle, metric, border) in NODES:
    left  = x_cen - BOX_W / 2
    bot   = Y_CEN - BOX_H / 2

    # Outer glow rectangle (slightly larger, semi-transparent)
    glow = FancyBboxPatch(
        (left - 0.003, bot - 0.015), BOX_W + 0.006, BOX_H + 0.030,
        boxstyle="round,pad=0.01", linewidth=0,
        facecolor=border, alpha=0.12,
        transform=ax.transAxes, zorder=1
    )
    ax.add_patch(glow)

    # Main box
    box = FancyBboxPatch(
        (left, bot), BOX_W, BOX_H,
        boxstyle="round,pad=0.01", linewidth=1.8,
        edgecolor=border, facecolor=BOX_COLOUR,
        transform=ax.transAxes, zorder=2
    )
    ax.add_patch(box)

    # Title label
    ax.text(
        x_cen, Y_CEN + 0.14, title,
        ha="center", va="center", fontsize=9.5, fontweight="bold",
        color=LABEL_COLOUR, transform=ax.transAxes, zorder=3
    )

    # Subtitle label
    ax.text(
        x_cen, Y_CEN - 0.01, subtitle,
        ha="center", va="center", fontsize=7.5,
        color=SUB_COLOUR, transform=ax.transAxes, zorder=3,
        linespacing=1.5
    )

    # Metric callout at bottom of box
    ax.text(
        x_cen, bot + 0.042, metric,
        ha="center", va="center", fontsize=7.0,
        color=METRIC_COLOUR if border != WARNING_COLOUR else WARNING_COLOUR,
        transform=ax.transAxes, zorder=3, style="italic", linespacing=1.4
    )

    box_positions.append((left, left + BOX_W))

# ── Draw arrows between boxes ─────────────────────────────────────────────────
for i in range(len(box_positions) - 1):
    x_start = box_positions[i][1] + 0.002
    x_end   = box_positions[i + 1][0] - 0.002

    ax.annotate(
        "", xy=(x_end, Y_CEN), xytext=(x_start, Y_CEN),
        xycoords="axes fraction", textcoords="axes fraction",
        arrowprops=dict(
            arrowstyle="-|>",
            color=ARROW_COLOUR,
            lw=1.8,
            mutation_scale=18,
        ),
        zorder=4
    )

# ── Bottom legend bar ─────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(facecolor=BORDER_COLOUR,  label="Core pipeline stage"),
    mpatches.Patch(facecolor=WARNING_COLOUR, label="Performance-critical stage"),
    mpatches.Patch(facecolor=METRIC_COLOUR,  label="Output / metric callout"),
]
ax.legend(
    handles=legend_items, loc="lower center",
    bbox_to_anchor=(0.5, -0.01), ncol=3,
    frameon=False, fontsize=8,
    labelcolor=SUB_COLOUR
)

# ── Save ──────────────────────────────────────────────────────────────────────
output_dir  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "figures")
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "pipeline_flow.png")

plt.tight_layout(rect=[0, 0.04, 1, 0.89])
plt.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOUR)
plt.close()

print(f"[OK] Diagram saved to: {output_path}")
print(f"     File size: {os.path.getsize(output_path):,} bytes")
