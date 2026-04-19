import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans


# ----------------------------
# Config
# ----------------------------
CSV_PATH = "news_dataset_5000.csv"
K = 4
TOP_N_KEYWORDS = 8
RANDOM_STATE = 42


# ----------------------------
# 1) Load dataset
# ----------------------------
df = pd.read_csv(CSV_PATH)

# Basic cleanup (keep it beginner-friendly)
df = df.dropna(subset=["newspaper", "content"]).copy()
df["newspaper"] = df["newspaper"].astype(str).str.strip()
df["content"] = df["content"].astype(str).str.strip()

if df.empty:
    raise ValueError("Dataset is empty after dropping missing values.")


# ----------------------------
# 2) TF-IDF vectorization
# ----------------------------
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
)

X = vectorizer.fit_transform(df["content"])


# ----------------------------
# 3) K-means clustering (k=4)
# ----------------------------
kmeans = KMeans(n_clusters=K, random_state=RANDOM_STATE, n_init=10)
clusters = kmeans.fit_predict(X)


# ----------------------------
# 4) Assign cluster labels
# ----------------------------
df["cluster"] = clusters


# ----------------------------
# 5) Extract top keywords per cluster
# ----------------------------
feature_names = np.array(vectorizer.get_feature_names_out())
centroids = kmeans.cluster_centers_

cluster_keywords = {}
for c in range(K):
    top_idx = np.argsort(centroids[c])[::-1][:TOP_N_KEYWORDS]
    cluster_keywords[c] = feature_names[top_idx].tolist()

print("\n===== Top Keywords per Cluster =====")
for c in range(K):
    print(f"Cluster {c}: {', '.join(cluster_keywords[c])}")


# ----------------------------
# 6) Map cluster -> topic using simple keyword rules
# ----------------------------
TOPIC_RULES = {
    "Politics": {
        "policy", "parliament", "election", "minister", "government", "vote", "party", "cabinet"
    },
    "Economy": {
        "economy", "inflation", "stock", "bank", "market", "trade", "budget", "finance"
    },
    "Sports": {
        "football", "cricket", "tournament", "match", "player", "goal", "league", "score"
    },
    "Entertainment": {
        "movie", "music", "celebrity", "festival", "show", "film", "song", "award"
    },
}


def map_cluster_to_topic(keywords):
    words = set()
    for kw in keywords:
        # split bigrams into tokens too
        parts = kw.split()
        for p in parts:
            words.add(p.lower().strip())
        words.add(kw.lower().strip())

    scores = {topic: 0 for topic in TOPIC_RULES}
    for topic, rule_words in TOPIC_RULES.items():
        scores[topic] = sum(1 for w in words if w in rule_words)

    best_topic = max(scores, key=scores.get)

    # If no rule matched, fallback to most "obvious" keyword label
    if scores[best_topic] == 0:
        return "Mixed"

    return best_topic


cluster_topic = {c: map_cluster_to_topic(cluster_keywords[c]) for c in range(K)}

df["topic"] = df["cluster"].map(cluster_topic)

print("\n===== Cluster -> Topic Mapping =====")
for c in range(K):
    print(f"Cluster {c} -> {cluster_topic[c]}")


# ----------------------------
# 7) Group by newspaper and cluster
# 8) Count number of articles per newspaper per cluster
# ----------------------------
counts = (
    df.groupby(["newspaper", "cluster"]).size().reset_index(name="count")
)

pivot_counts = (
    counts.pivot(index="newspaper", columns="cluster", values="count")
    .fillna(0)
    .astype(int)
)

# Add readable topic column headers too
pivot_counts_topic = pivot_counts.copy()
pivot_counts_topic.columns = [f"Cluster {c} ({cluster_topic[c]})" for c in pivot_counts_topic.columns]

print("\n===== Article Counts (Newspaper x Cluster) =====")
print(pivot_counts_topic.to_string())


# ----------------------------
# 9) Visualization: bar chart (newspaper vs cluster distribution)
# ----------------------------
ax = pivot_counts.plot(kind="bar", figsize=(11, 6))
ax.set_title("Newspaper vs Cluster Distribution (K-means, k=4)")
ax.set_xlabel("Newspaper")
ax.set_ylabel("Number of Articles")
ax.legend([f"Cluster {c} ({cluster_topic[c]})" for c in pivot_counts.columns], title="Clusters")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# ----------------------------
# 10-11) Interpretation + automatic bias detection
# ----------------------------
print("\n===== Final Interpretation (Simple English) =====")

# Find each newspaper's dominant cluster (highest count)
for paper in pivot_counts.index:
    row = pivot_counts.loc[paper]
    dominant_cluster = int(row.idxmax())
    dominant_topic = cluster_topic[dominant_cluster]

    # Confidence: share of dominant cluster articles
    total = int(row.sum())
    dom_count = int(row[dominant_cluster])
    share = (dom_count / total) if total else 0

    if dominant_topic == "Mixed":
        print(
            f"{paper} covers a mix of topics (no single strong cluster). "
            f"(Top cluster: Cluster {dominant_cluster}, {dom_count}/{total} = {share:.0%})"
        )
    else:
        print(
            f"{paper} talks more about {dominant_topic}. "
            f"(Top cluster: Cluster {dominant_cluster}, {dom_count}/{total} = {share:.0%})"
        )

# Optional: show how topics distribute directly (can help interpretation)
topic_counts = (
    df.groupby(["newspaper", "topic"]).size().reset_index(name="count")
)
topic_pivot = (
    topic_counts.pivot(index="newspaper", columns="topic", values="count")
    .fillna(0)
    .astype(int)
)

print("\n===== Article Counts (Newspaper x Topic) =====")
print(topic_pivot.to_string())
