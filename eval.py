import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

movies = pd.read_csv("ml-latest-small/movies.csv").set_index("movieId")
ratings = pd.read_csv("ml-latest-small/ratings.csv")

# har user: 60% train, 20% validation, 20% test
df = ratings.sample(frac=1, random_state=42)
pos = df.groupby("userId").cumcount() / df.groupby("userId")["userId"].transform("size")
test, val, train = df[pos < 0.2], df[(pos >= 0.2) & (pos < 0.4)], df[pos >= 0.4]

matrix = train.pivot_table(index="userId", columns="movieId", values="rating")
mean = matrix.mean(axis=1)
svd = TruncatedSVD(n_components=50, random_state=42)
f = svd.fit_transform(matrix.sub(mean, axis=0).fillna(0))
pred = pd.DataFrame(f @ svd.components_, index=matrix.index, columns=matrix.columns)

g = movies["genres"].str.get_dummies("|")
g = g.div(np.linalg.norm(g, axis=1), axis=0).loc[matrix.columns]

s = train.groupby("movieId")["rating"].agg(["mean", "count"])
pop = (s["count"] * s["mean"] + 50 * train.rating.mean()) / (s["count"] + 50)

def scale(x):
    return (x - x.min()) / (x.max() - x.min())

def evaluate(held, alpha=None, known=train, k=10):
    res = []
    for u, rows in held[held.rating >= 4].groupby("userId"):
        rel = set(rows.movieId)
        seen = matrix.loc[u].dropna()
        if alpha is None:      # popular baseline
            score = pop
        else:
            liked = seen[seen >= 4].index
            if len(liked) == 0:
                liked = seen.index
            score = alpha * scale(pred.loc[u]) + (1 - alpha) * scale(g @ g.loc[liked].mean())
        top = score.drop(known[known.userId == u].movieId, errors="ignore").nlargest(k).index
        hit = [int(m in rel) for m in top]
        dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hit))
        idcg = sum(1 / np.log2(i + 2) for i in range(min(len(rel), k)))
        res.append((sum(hit) / k, sum(hit) / len(rel), dcg / idcg))
    return np.mean(res, axis=0)

# alpha validation set pe chuno
best = max([0.3, 0.5, 0.7, 0.9, 1.0], key=lambda a: evaluate(val, a)[2])
print("Best alpha:", best)

# final result test set pe
known = pd.concat([train, val])
table = {"Popular": evaluate(test, None, known),
         "Collaborative": evaluate(test, 1.0, known),
         "Hybrid": evaluate(test, best, known)}
print(pd.DataFrame(table, index=["Precision@10", "Recall@10", "NDCG@10"]).T.round(3))
