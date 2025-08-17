import json
import itertools
import networkx as nx
import plotly.graph_objects as go
from collections import Counter
import community.community_louvain as community_louvain

TOP_K = 80  # number of top terms to keep

# Load JSON
with open("output.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Flatten co-occurrence pairs
pairs = []
for terms in data.values():
    unique_terms = list(set(terms))
    pairs.extend(itertools.combinations(unique_terms, 2))

# Count co-occurrences
pair_counts = Counter(pairs)

# Build graph
G = nx.Graph()
for (t1, t2), w in pair_counts.items():
    G.add_edge(t1, t2, weight=w)

# Keep top K nodes
degree_dict = dict(G.degree(weight='weight'))
top_nodes = set(sorted(degree_dict, key=degree_dict.get, reverse=True)[:TOP_K])
G = G.subgraph(top_nodes).copy()

# Community detection
partition = community_louvain.best_partition(G, weight='weight')
palette = ['#4C72B0', '#DD8452', '#55A868', '#8172B2', '#CCB974']
node_colors = [palette[partition[n] % len(palette)] for n in G.nodes()]

# Node sizes
max_deg = max(degree_dict.values())
node_sizes = [10 + (degree_dict[n] / max_deg) * 25 for n in G.nodes()]

# Layout
pos = nx.spring_layout(G, k=1.2, seed=42, weight='weight')

# Edges
edge_x, edge_y = [], []
for e in G.edges():
    x0, y0 = pos[e[0]]
    x1, y1 = pos[e[1]]
    edge_x.extend([x0, x1, None])
    edge_y.extend([y0, y1, None])

edge_trace = go.Scatter(
    x=edge_x, y=edge_y,
    line=dict(width=0.5, color='rgba(150,150,150,0.2)'),
    hoverinfo='none',
    mode='lines'
)

# Nodes
node_x = [pos[n][0] for n in G.nodes()]
node_y = [pos[n][1] for n in G.nodes()]
labels = [n for n in G.nodes()]  # all labels visible now that it's small

node_trace = go.Scatter(
    x=node_x, y=node_y,
    mode='markers+text',
    text=labels,
    textposition="top center",
    hoverinfo='text',
    marker=dict(
        color=node_colors,
        size=node_sizes,
        line=dict(width=0.5, color='rgba(50,50,50,0.6)')
    )
)

# Figure
fig = go.Figure(
    data=[edge_trace, node_trace],
    layout=go.Layout(
        title='<b>Term Co-occurrence Network</b>',
        showlegend=False,
        hovermode='closest',
        margin=dict(b=0, l=0, r=0, t=40),
        plot_bgcolor='white',
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
    )
)

# Save for paper
# fig.write_image("term_network.svg")
# fig.write_image("term_network.png", scale=6)  # 600 dpi PNG

fig.show()
