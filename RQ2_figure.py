import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ============================================================================
# LOAD DATA
# ============================================================================
df = pd.read_csv("top_readership_topics_vs_corpus.csv")

# ============================================================================
# COLUMN NAMES
# Update these to match your CSV if needed
# ============================================================================
TOPIC_COL = "topic"
READABILITY_COL = "median_readability_index"
VIEWS_COL = "adjusted_views"

# ============================================================================
# CREATE READERSHIP CATEGORIES
# ============================================================================
# Top 10 and bottom 10 topics based on adjusted views
top10_topics = (
    df.nlargest(10, VIEWS_COL)[TOPIC_COL]
    .tolist()
)

bottom10_topics = (
    df.nsmallest(10, VIEWS_COL)[TOPIC_COL]
    .tolist()
)

def categorize_readership(topic):
    if topic in top10_topics:
        return "Top 10 Readership"
    elif topic in bottom10_topics:
        return "Bottom 10 Readership"
    else:
        return "All Other Topics"

df["readership_category"] = df[TOPIC_COL].apply(categorize_readership)

# ============================================================================
# SELECT TOP 20 MOST READABLE TOPICS
# ============================================================================
top20_readable = (
    df.sort_values(READABILITY_COL, ascending=False)
      .head(20)
      .sort_values(READABILITY_COL, ascending=True)
)

# ============================================================================
# COLOR PALETTE
# ============================================================================
palette = {
    "Top 10 Readership": "#D55E00",      # red-orange
    "Bottom 10 Readership": "#009E73",   # green
    "All Other Topics": "#D3D3D3"        # light gray
}

colors = top20_readable["readership_category"].map(palette)

# ============================================================================
# PLOT
# ============================================================================
fig, ax = plt.subplots(figsize=(11, 8))

bars = ax.barh(
    top20_readable[TOPIC_COL],
    top20_readable[READABILITY_COL],
    color=colors,
    edgecolor="black",
    linewidth=0.5
)

# ============================================================================
# VALUE LABELS
# ============================================================================
for bar in bars:
    width = bar.get_width()
    ax.text(
        width + 0.01,
        bar.get_y() + bar.get_height() / 2,
        f"{width:.3f}",
        va="center",
        fontsize=9
    )

# ============================================================================
# FORMATTING
# ============================================================================
ax.set_title(
    "Top 20 Most Readable Topics by Median Readability Index",
    fontsize=14,
    weight="bold",
    pad=15
)

ax.set_xlabel("Median Readability Index", fontsize=12)
ax.set_ylabel("Topic", fontsize=12)

ax.grid(
    axis="x",
    linestyle="--",
    alpha=0.4
)

ax.set_axisbelow(True)

# ============================================================================
# LEGEND
# ============================================================================
legend_elements = [
    Patch(facecolor=palette["Top 10 Readership"],
          edgecolor="black",
          label="Top 10 Readership"),
    Patch(facecolor=palette["Bottom 10 Readership"],
          edgecolor="black",
          label="Bottom 10 Readership"),
    Patch(facecolor=palette["All Other Topics"],
          edgecolor="black",
          label="All Other Topics")
]

ax.legend(
    handles=legend_elements,
    title="Readership Category",
    loc="lower right"
)

# ============================================================================
# CLEAN UP
# ============================================================================
plt.tight_layout()

# Save high-resolution figure for thesis/dissertation
plt.savefig(
    "top20_readable_topics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()