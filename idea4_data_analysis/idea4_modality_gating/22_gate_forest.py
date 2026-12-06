"""
Step 22: forest plot of gate results (replaces the Social-IQ 2.0 gate table in the report).

Each row is a routing method; dots show hard-accuracy change vs. always using both (points),
bars are 95% bootstrap intervals over clips (5-fold CV grouped by clip). Values are the
ones reported in the gate table. Writes gate_forest.pdf (for LaTeX) and gate_forest.png.

    python 22_gate_forest.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# (label, (qwen mean, lo, hi), (nemotron mean, lo, hi))
GROUPS = [
    ("Question-conditioned gates (RQ2)", [
        ("A, MiniLM", (-0.7, -1.2, -0.1), (-0.1, -0.4, 0.2)),
        ("B, MiniLM", (-0.6, -1.3, 0.0), (-0.2, -0.5, 0.1)),
        ("A, BGE", (-0.4, -0.8, -0.1), (-0.4, -0.7, -0.1)),
        ("B, BGE", (0.0, -0.5, 0.5), (-0.3, -0.5, 0.0)),
    ]),
    ("Other routing signals (RQ3)", [
        ("Clip gate (reference)", (-0.1, -0.8, 0.6), (-0.5, -1.2, 0.2)),
        ("Most confident", (-0.6, -1.4, 0.2), (-1.4, -2.2, -0.6)),
        ("Confidence gate", (-0.7, -1.5, 0.2), (-1.4, -2.1, -0.7)),
        ("LLM prior, as is", (-1.7, -2.4, -1.0), (-1.5, -2.0, -0.9)),
        ("LLM prior, recal.", (-0.5, -1.2, 0.2), (-0.3, -0.6, 0.0)),
    ]),
]

QWEN = {"name": "Qwen3-Omni", "color": "#257de0", "marker": "o"}
NEMO = {"name": "Nemotron", "color": "#f47230", "marker": "s"}
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e5e5e5"
OFFSET = 0.17

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 7.5,
    "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT2,
    "ytick.color": TEXT,
    "pdf.fonttype": 42,
})

rows = []          # (y, label, qwen, nemo)
headers = []       # (y, title)
y = 0.0
for title, items in GROUPS:
    headers.append((y, title))
    y -= 1.0
    for label, q, n in items:
        rows.append((y, label, q, n))
        y -= 1.0
    y -= 0.35

fig, ax = plt.subplots(figsize=(3.3, 2.95))

ax.axvline(0, color=TEXT2, lw=0.9, zorder=1)
for x in (-2, -1, 1):
    ax.axvline(x, color=GRID, lw=0.6, zorder=0)

for yy, _, q, n in rows:
    for spec, (m, lo, hi), dy in ((QWEN, q, OFFSET), (NEMO, n, -OFFSET)):
        ax.plot([lo, hi], [yy + dy, yy + dy], color=spec["color"], lw=1.6,
                solid_capstyle="round", zorder=2)
        ax.plot(m, yy + dy, marker=spec["marker"], ms=4.6, color=spec["color"],
                mec="white", mew=0.8, zorder=3)

ax.set_yticks([r[0] for r in rows])
ax.set_yticklabels([r[1] for r in rows])
for yy, title in headers:
    ax.text(-2.75, yy, title, ha="left", va="center", fontsize=7.5,
            fontweight="bold", color=TEXT, transform=ax.transData, clip_on=False)

ax.set_xlim(-2.75, 1.0)
ax.set_ylim(rows[-1][0] - 0.7, headers[0][0] + 0.6)
ax.set_xticks([-2, -1, 0, 1])
ax.set_xticklabels(["$-$2", "$-$1", "0", "+1"])
ax.set_xlabel("Change in hard accuracy vs. always both (points)")
ax.tick_params(axis="y", length=0, pad=3)
ax.tick_params(axis="x", length=2.5)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)


handles = [Line2D([0], [0], color=s["color"], marker=s["marker"], lw=1.6, ms=4.6,
                  mec="white", mew=0.8, label=s["name"]) for s in (QWEN, NEMO)]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
          frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.5)

fig.tight_layout(pad=0.3)
fig.savefig("gate_forest.pdf", bbox_inches="tight")
fig.savefig("gate_forest.png", dpi=300, bbox_inches="tight")
print("Wrote gate_forest.pdf and gate_forest.png")
