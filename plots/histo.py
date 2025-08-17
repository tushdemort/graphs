import json
import numpy as np
import plotly.express as px

# Load the outputs.json file
with open("output.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Calculate number of tokens per CAD model
token_counts = np.array([len(tokens) for tokens in data.values()])

# Clip extremes (5th–95th percentile)
low_clip = np.percentile(token_counts, 5)
high_clip = np.percentile(token_counts, 95)
filtered_counts = token_counts[(token_counts >= low_clip) & (token_counts <= high_clip)]

# Colors for glassy effect
fill_color = "rgba(99, 110, 250, 0.55)"     # semi-transparent blue
border_color = "rgba(125, 60, 152, 0.3)"    # soft purple

# Main histogram
fig = px.histogram(
    x=filtered_counts,
    nbins=60,
    title="Distribution of Geometric Token Counts per CAD Model (Glassy)",
    labels={"x": "Number of Tokens", "y": "Number of CAD Models"},
    color_discrete_sequence=[fill_color]
)

# Smooth borders
fig.update_traces(
    marker=dict(
        line=dict(width=1.2, color=border_color),
        opacity=0.9
    )
)

# Reflection layer
fig.add_histogram(
    x=filtered_counts,
    nbinsx=60,
    marker=dict(
        color="rgba(255, 255, 255, 0.15)",
        line=dict(width=0)
    ),
    opacity=0.4
)

# Reduce y-axis gap
max_count = np.histogram(filtered_counts, bins=60)[0].max()
fig.update_layout(
    bargap=0,
    template="plotly_white",
    font=dict(size=14),
    title_font=dict(size=18, family="Arial"),
    xaxis=dict(showgrid=False),
    yaxis=dict(showgrid=False, range=[0, max_count * 1.05])
)

fig.show()
