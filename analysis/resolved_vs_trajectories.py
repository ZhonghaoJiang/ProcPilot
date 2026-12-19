"""Plot % Resolved vs. number of training trajectories."""

from pathlib import Path

import matplotlib.pyplot as plt

# x: trajectories; resolved: solved instances out of 500 (x=0 uses the fixed 9.0% baseline)
SERIES = [
    {
        "label": "mini-swe-agent",
        "color": "#F2C12E",
        "x": [0, 800, 1600, 3200, 3893],
        "resolved": [None, 104, 149, 174, 196],
        "label_dy": -22,
    },
    {
        "label": "PROCPILOT",
        "color": "#2E86AB",
        "x": [0, 800, 1600, 3200, 4226],
        "resolved": [None, 134, 168, 195, 224],
        "label_dy": 14,
    },
]

# IEEE style: Times fonts; fonttype 42 embeds TrueType as IEEE Xplore requires
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman No9 L", "Liberation Serif"],
    "mathtext.fontset": "stix",  # matches Times
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(7.2, 4.8))

for s in SERIES:
    y = [9.0] + [n / 500 * 100 for n in s["resolved"][1:]]
    ax.plot(
        s["x"],
        y,
        color=s["color"],
        linewidth=5,
        marker="o",
        markersize=9,
        markerfacecolor=s["color"],
        markeredgecolor=s["color"],
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=3,
        label=s["label"],
    )
    for idx, (xi, yi) in enumerate(zip(s["x"], y)):
        # Both lines share the x=0 baseline, so label it once.
        if idx == 0 and s is not SERIES[0]:
            continue
        ax.annotate(
            f"{yi:.1f}",
            xy=(xi, yi),
            xytext=(0, s["label_dy"]),
            textcoords="offset points",
            ha="center",
            fontsize=15,
            fontweight="bold",
            color="black",
        )

xticks = [0, 800, 1600, 3200, 3893, 4226]
xticklabels = ["0", "800", "1.6k", "3.2k", "3.9k", "4.2k"]
ax.set_xlim(-200, 4450)
ax.set_ylim(0, 50)
ax.set_xticks(xticks)
ax.set_xticklabels(xticklabels, fontsize=13)
ax.set_yticks(range(0, 51, 10))
ax.set_yticklabels(range(0, 51, 10), fontsize=15)

ax.set_xlabel("Trajectories", fontsize=20, fontweight="bold", labelpad=8)
ax.set_ylabel("% Resolved", fontsize=20, fontweight="bold", labelpad=8)

ax.grid(True, which="major", linestyle="--", linewidth=0.7, color="0.85", zorder=0)
ax.set_axisbelow(True)

for spine in ax.spines.values():
    spine.set_linewidth(1.2)
    spine.set_color("0.2")

ax.tick_params(length=0)

ax.legend(fontsize=14, loc="lower right", frameon=True, framealpha=0.9)

fig.tight_layout()

png_path = Path(__file__).with_suffix(".png")
fig.savefig(png_path, dpi=200, bbox_inches="tight")
print(f"saved -> {png_path}")

pdf_path = Path(__file__).with_suffix(".pdf")
fig.savefig(pdf_path, dpi=600, bbox_inches="tight")
print(f"saved -> {pdf_path}")
