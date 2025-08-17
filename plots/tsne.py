import json
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.spatial import ConvexHull
import plotly.graph_objects as go
import matplotlib.colors as mcolors

# --- Load your data ---
with open("output.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Flatten terms into sentences for NLP-like processing
docs = [" ".join(terms) for terms in data.values()]

# --- TF-IDF to get distinctive terms ---
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(docs)
terms = np.array(vectorizer.get_feature_names_out())

# --- Create numerical features for t-SNE ---
df = pd.DataFrame(tfidf_matrix.toarray(), index=list(data.keys()), columns=terms)

# --- t-SNE ---
tsne = TSNE(
    n_components=2,
    random_state=42,
    perplexity=30,
    learning_rate="auto",
    init="pca"
)
reduced = tsne.fit_transform(df)

# --- KMeans clustering ---
n_clusters = 6
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
cluster_labels = kmeans.fit_predict(reduced)

# --- Get top terms per cluster (unique) ---
top_terms_per_cluster = {}
used_terms = set()

for cluster_id in range(n_clusters):
    cluster_indices = np.where(cluster_labels == cluster_id)[0]
    cluster_tfidf = tfidf_matrix[cluster_indices].mean(axis=0).A1
    sorted_indices = cluster_tfidf.argsort()[::-1]

    # Pick first unique term
    for idx in sorted_indices:
        term = terms[idx]
        if term not in used_terms:
            top_terms_per_cluster[cluster_id] = term.capitalize()
            used_terms.add(term)
            break

# --- Prepare DataFrame ---
reduced_df = pd.DataFrame(reduced, columns=["Dim1", "Dim2"])
reduced_df["Cluster"] = cluster_labels
reduced_df["Category"] = reduced_df["Cluster"].map(top_terms_per_cluster)

# --- Generate pastel colors ---
pastel_base = list(mcolors.TABLEAU_COLORS.values())[:n_clusters]
pastel_rgba = []
for c in pastel_base:
    r, g, b = mcolors.to_rgb(c)
    pastel_rgba.append(f"rgba({int(r*255)}, {int(g*255)}, {int(b*255)}, 0.35)")

solid_rgb = []
for c in pastel_base:
    r, g, b = mcolors.to_rgb(c)
    solid_rgb.append(f"rgb({int(r*255)}, {int(g*255)}, {int(b*255)})")

# --- Create figure ---
fig = go.Figure()

# Hulls + points
for cluster_id in range(n_clusters):
    cluster_points = reduced_df[reduced_df["Cluster"] == cluster_id][["Dim1", "Dim2"]].values
    # Draw hull
    if len(cluster_points) >= 3:
        hull = ConvexHull(cluster_points)
        hull_points = cluster_points[hull.vertices]
        fig.add_trace(go.Scatter(
            x=hull_points[:, 0],
            y=hull_points[:, 1],
            fill='toself',
            fillcolor=pastel_rgba[cluster_id],
            line=dict(color='rgba(0,0,0,0)', width=0),
            hoverinfo='skip',
            showlegend=False
        ))
    # Draw points
    fig.add_trace(go.Scatter(
        x=cluster_points[:, 0],
        y=cluster_points[:, 1],
        mode='markers',
        marker=dict(size=4, color=solid_rgb[cluster_id], line=dict(width=0.3, color="black")),
        hoverinfo="text",
        text=[top_terms_per_cluster[cluster_id]] * len(cluster_points),
        showlegend=False
    ))

# Add labels at cluster centroids
for cluster_id in range(n_clusters):
    cluster_df = reduced_df[reduced_df["Cluster"] == cluster_id]
    centroid = cluster_df[["Dim1", "Dim2"]].mean()
    fig.add_trace(go.Scatter(
        x=[centroid["Dim1"]],
        y=[centroid["Dim2"]],
        text=[top_terms_per_cluster[cluster_id]],
        mode="text",
        textfont=dict(size=18, color="black", family="Arial"),
        hoverinfo="skip",
        showlegend=False
    ))

# Layout
fig.update_layout(
    title="t-SNE Reduction Map of Models — Unique NLP-Derived Categories",
    title_x=0.5,
    plot_bgcolor="white",
    xaxis=dict(showgrid=False, zeroline=False, visible=False),
    yaxis=dict(showgrid=False, zeroline=False, visible=False),
    margin=dict(l=20, r=20, t=40, b=20)
)

fig.show()
