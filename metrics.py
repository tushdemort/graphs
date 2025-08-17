import json
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import plotly.graph_objects as go
from keybert import KeyBERT
from sklearn.feature_extraction.text import TfidfVectorizer

# ===== Load Data =====
with open("output.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# ===== Create term frequency matrix =====
all_terms = sorted(set(term for terms in data.values() for term in terms))
matrix = []
for model, terms in data.items():
    counts = Counter(terms)
    row = [counts.get(t, 0) for t in all_terms]
    matrix.append(row)

df = pd.DataFrame(matrix, index=list(data.keys()), columns=all_terms)

# ===== t-SNE Reduction =====
tsne = TSNE(n_components=2, random_state=42, perplexity=30, learning_rate="auto", init="pca")
reduced = tsne.fit_transform(df)

# ===== Clustering =====
n_clusters = 6  # tweak this
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
cluster_labels = kmeans.fit_predict(reduced)

# ===== Labeling with KeyBERT =====
kw_model = KeyBERT()

# Prepare docs for each cluster
cluster_docs = []
for c in range(n_clusters):
    terms_in_cluster = []
    for idx, cluster_id in enumerate(cluster_labels):
        if cluster_id == c:
            terms_in_cluster.extend(data[df.index[idx]])
    doc = " ".join(terms_in_cluster)
    cluster_docs.append(doc)

# Extract best label per cluster
cluster_labels_text = []
used_labels = set()
for doc in cluster_docs:
    keywords = kw_model.extract_keywords(doc, keyphrase_ngram_range=(1, 3), stop_words='english', top_n=10)
    # Pick first non-duplicate label
    label = next((kw for kw, score in keywords if kw not in used_labels), "Cluster")
    used_labels.add(label)
    cluster_labels_text.append(label.capitalize())

# ===== Pastel colors =====
pastel_colors = [
    "rgba(255, 179, 186, 0.6)",
    "rgba(255, 223, 186, 0.6)",
    "rgba(255, 255, 186, 0.6)",
    "rgba(186, 255, 201, 0.6)",
    "rgba(186, 225, 255, 0.6)",
    "rgba(218, 186, 255, 0.6)"
]

# ===== Create Plot =====
fig = go.Figure()

for c in range(n_clusters):
    cluster_points = reduced[cluster_labels == c]
    color = pastel_colors[c % len(pastel_colors)]
    point_color = color.replace("0.6", "1")  # solid version for points
    
    # Scatter points
    fig.add_trace(go.Scatter(
        x=cluster_points[:, 0],
        y=cluster_points[:, 1],
        mode="markers",
        marker=dict(size=5, color=point_color, line=dict(width=0.5, color="darkslategrey")),
        name=f"Cluster {c}",
        showlegend=False
    ))
    
    # Cluster label at centroid
    centroid_x, centroid_y = cluster_points.mean(axis=0)
    fig.add_trace(go.Scatter(
        x=[centroid_x], y=[centroid_y],
        text=[cluster_labels_text[c]],
        mode="text",
        textfont=dict(size=16, color="black"),
        showlegend=False
    ))

# ===== Style =====
fig.update_layout(
    title="t-SNE Reduction Map of Models",
    title_x=0.5,
    plot_bgcolor="white",
    xaxis=dict(showgrid=False, zeroline=False, visible=False),
    yaxis=dict(showgrid=False, zeroline=False, visible=False),
    margin=dict(l=20, r=20, t=40, b=20)
)

fig.show()
