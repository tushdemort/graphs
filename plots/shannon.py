import json
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from collections import Counter

# Load your data
with open("output.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Calculate Shannon index per model
records = []
for model, terms in data.items():
    counts = Counter(terms)
    total_terms = sum(counts.values())
    proportions = np.array(list(counts.values())) / total_terms
    shannon_index = -np.sum(proportions * np.log(proportions))
    records.append((model, shannon_index))

# Sort by Shannon index (descending)
records.sort(key=lambda x: x[1], reverse=True)

models = [r[0] for r in records]
shannon_values = [r[1] for r in records]

# Scatter plot with fill
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=list(range(len(models))),
    y=shannon_values,
    fill='tozeroy',
    fillcolor='rgba(220, 53, 69, 0.4)',  # translucent red fill
    line=dict(color='rgba(200, 30, 50, 1)', width=2),  # dark top border
    mode='lines'
))

# Style
fig.update_layout(
    title="Shannon Diversity Index per Model",
    title_x=0.5,
    yaxis_title="Shannon Index",
    plot_bgcolor="white",
    xaxis=dict(showticklabels=False),  # hide model names
    font=dict(size=16),
    margin=dict(l=50, r=30, t=80, b=50)
)

fig.show()
