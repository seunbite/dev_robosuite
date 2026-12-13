"""Draw the project site's 30-cue chart from the paper's reported counts."""

from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUTPUT = Path(__file__).with_name("recognition-30.svg")
# Recognition counts on the 30-cue screen in root.tex, Results (human-like
# and non-anthropomorphic robots). No 90-cue or partial-study data are used.
RESULTS = (
    ("Unitree G1", 29, 19),
    ("TIAGo", 28, 18),
    ("IIWA", 27, 18),
    ("Stretch", 28, 17),
    ("Roomba", 27, 14),
)

plt.rcParams.update(
    {"font.family": "DejaVu Sans", "font.size": 12, "svg.fonttype": "none", "text.color": "#171e25"}
)
fig, ax = plt.subplots(figsize=(10.5, 4.6), layout="constrained")
positions = list(range(len(RESULTS)))
for column, offset, style in (
    (1, -0.17, {"label": "Human", "color": "#1f5eb5", "edgecolor": "#1f5eb5"}),
    (2, +0.17, {"label": "Gemini 2.5 Pro", "color": "white", "edgecolor": "#222222", "hatch": "///"}),
):
    values = [row[column] * 100 / 30 for row in RESULTS]
    bars = ax.barh([row + offset for row in positions], values, height=0.29, linewidth=0.9, **style)
    ax.bar_label(bars, labels=[f"{value:.1f}%" for value in values], padding=4, fontsize=10)

ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("#cdd5df")
ax.set_axisbelow(True)
ax.grid(axis="x", color="#e6ebf1")
ax.set_yticks(positions, [row[0] for row in RESULTS])
ax.invert_yaxis()
ax.tick_params(axis="both", length=0, pad=8)
ax.set_xlim(0, 105)
ax.set_xticks([0, 25, 50, 75, 100])
ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
ax.set_xlabel("Recognition rate")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncols=2, frameon=False)
with StringIO() as svg:
    fig.savefig(svg, format="svg", metadata={"Date": None})
    OUTPUT.write_text("\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n", encoding="utf-8")
