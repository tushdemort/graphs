import json
from collections import Counter
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import random

# --- Darker pastel color function ---
def dark_pastel_color_func(word, font_size, position, orientation, random_state=None, **kwargs):
    r = random.randint(100, 200)  # lower min = darker
    g = random.randint(100, 200)
    b = random.randint(100, 200)
    return f"rgb({r}, {g}, {b})"

# --- Load data ---
with open("output.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Flatten all terms
all_terms = []
for terms in data.values():
    all_terms.extend(terms)

# Count term frequencies
counts = Counter(all_terms)

# --- Generate word cloud ---
wc = WordCloud(
    width=1200,
    height=800,
    background_color="white",
    prefer_horizontal=0.9,
    collocations=False
).generate_from_frequencies(counts)

# --- Display with darker pastel colors ---
plt.figure(figsize=(12, 8))
plt.imshow(wc.recolor(color_func=dark_pastel_color_func), interpolation="bilinear")
plt.axis("off")
plt.tight_layout()
plt.show()
