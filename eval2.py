import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

movies = pd.read_csv("ml-latest-small/movies.csv").set_index("movieId")
ratings = pd.read_csv("ml-latest-small/ratings.csv")

df = ratings.sample(frac=1, random_state=42)
pos = df.groupby("userId").cumcount() / df.groupby("userId")["userId"].transform("size")
test, val, train = df[pos < 0.2], df[(pos >= 0.2) & (pos < 0.4)], df[pos >= 0.4]

matrix = train.pivot_table(index="userId", columns="movieId", values="rating").fillna(0)
g = movies["genres"].str.get_dummies("|")
g = g.div(np.linalg.norm(g, axis=1), axis=0).loc[matrix.columns]

def scale(x):
    return (x - x.min()) / (x.max() - x.min())

def model(n):
    svd = TruncatedSVD(n_components=n, random_state=42)
    f = svd.fit_transform(matrix)
    return pd.DataFrame(f @ svd.components_, index=matrix.index, columns=matrix.columns)

def evaluate(held, pred, alpha, known):
    res = []
    for u, rows in held[held.rating >= 4].groupby("userId"):
        rel = set(rows.movieId)
        seen = matrix.loc[u]
        liked = seen[seen >= 4].index
        if len(liked) == 0:
            liked = seen[seen > 0].index
        score = alpha * scale(pred.loc[u]) + (1 - alpha) * scale(g @ g.loc[liked].mean())
        top = score.drop(known[known.userId == u].movieId, errors="ignore").nlargest(10).index
        hit = [int(m in rel) for m in top]
        dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hit))
        idcg = sum(1 / np.log2(i + 2) for i in range(min(len(rel), 10)))
        res.append((sum(hit) / 10, sum(hit) / len(rel), dcg / idcg))
    return np.mean(res, axis=0)

preds = {n: model(n) for n in [10, 20, 50]}
n, a = max([(n, a) for n in preds for a in [0.7, 0.9, 1.0]],
           key=lambda p: evaluate(val, preds[p[0]], p[1], train)[2])
print("Best factors:", n, "alpha:", a)

known = pd.concat([train, val])
table = {"Collaborative": evaluate(test, preds[n], 1.0, known),
         "Hybrid": evaluate(test, preds[n], a, known)}
print(pd.DataFrame(table, index=["Precision@10", "Recall@10", "NDCG@10"]).T.round(3))
