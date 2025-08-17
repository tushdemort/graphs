import json
import numpy as np
import plotly.graph_objects as go

# Load the JSON data
with open("output.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Function to get word counts per model_id
def get_word_counts(data):
    return [len(words) for words in data.values()]

# Get data for both "sources"
counts_source1 = get_word_counts(data)
counts_source2 = get_word_counts(data)

# Clip extreme values at 99th percentile
def clip_outliers(counts, percentile=99):
    upper_limit = np.percentile(counts, percentile)
    return [min(c, upper_limit) for c in counts]

counts_source1 = clip_outliers(counts_source1)
counts_source2 = clip_outliers(counts_source2)

# Colors from your screenshot
colors = ["rgba(0, 166, 126, 0.6)", "rgba(148, 0, 211, 0.6)"]  # green, purple
border_colors = ["rgba(0, 166, 126, 1)", "rgba(148, 0, 211, 1)"]

fig = go.Figure()

# Add violin for source 1 (green)
fig.add_trace(go.Violin(
    y=counts_source1,
    name="Source 1",
    box_visible=True,
    line_color=border_colors[0],
    fillcolor=colors[0],
    opacity=0.6,
    meanline_visible=True
))

# Add violin for source 2 (purple)
fig.add_trace(go.Violin(
    y=counts_source2,
    name="Source 2",
    box_visible=True,
    line_color=border_colors[1],
    fillcolor=colors[1],
    opacity=0.6,
    meanline_visible=True
))

# Layout tweaks
fig.update_layout(
    violingap=0.3,
    violinmode='group',
    yaxis_title="Word Count →",
    xaxis_title="Data Source",
    font=dict(size=14),
    plot_bgcolor='white',
    yaxis=dict(showgrid=True, gridcolor='rgba(200,200,200,0.3)'),
)

fig.show()
