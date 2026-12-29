import sys
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from django.conf import settings
from django.core.management import execute_from_command_line
from django.http import HttpResponse
from django.urls import path
from django.utils.html import escape

settings.configure(DEBUG=True, ROOT_URLCONF=__name__, SECRET_KEY="local-demo")

from sqlalchemy import create_engine
engine = create_engine("postgresql+psycopg://@localhost/recommender")
movies = pd.read_sql('SELECT * FROM movies ORDER BY "movieId"', engine, index_col="movieId")
ratings = pd.read_sql('SELECT * FROM ratings', engine)
matrix = ratings.pivot_table(index="userId", columns="movieId", values="rating").fillna(0)
svd = TruncatedSVD(n_components=20, random_state=42)
f = svd.fit_transform(matrix)
pred = pd.DataFrame(f @ svd.components_, index=matrix.index, columns=matrix.columns)
g = movies["genres"].str.get_dummies("|")
g = g.div(np.linalg.norm(g, axis=1), axis=0)
s = ratings.groupby("movieId")["rating"].agg(["mean", "count"])
s["score"] = (s["count"] * s["mean"] + 50 * ratings.rating.mean()) / (s["count"] + 50)
popular = s.sort_values("score", ascending=False).join(movies)

def scale(x):
    return (x - x.min()) / (x.max() - x.min())

def hybrid(user):
    seen = matrix.loc[user]
    liked = seen[seen >= 4].index
    if len(liked) == 0:
        liked = seen[seen > 0].index
    content = g.loc[matrix.columns] @ g.loc[liked].mean()
    score = 0.7 * scale(pred.loc[user]) + 0.3 * scale(content)
    return score.drop(seen[seen > 0].index).nlargest(10).index

def home(request):
    user = request.GET.get("user", "").strip()
    genre = request.GET.get("genre", "")
    if user.isdigit() and int(user) in matrix.index:
        heading, ids = "User " + user + " ke liye", hybrid(int(user))
    else:
        found = popular[popular.genres.str.contains(genre, regex=False)]
        heading, ids = "Popular movies (naya user)", found.head(10).index
    items = "".join(
        f"<li><b>{escape(movies.title[i])}</b> - {escape(movies.genres[i].replace('|', ', '))}</li>"
        for i in ids)
    options = "".join(
        f"<option {'selected' if x == genre else ''}>{x}</option>"
        for x in ["Action", "Comedy", "Drama", "Romance", "Thriller", "Sci-Fi", "Horror"])
    return HttpResponse(f"""
    <body style="font-family:sans-serif;max-width:700px;margin:40px auto">
    <h1>Movie Recommendation System</h1>
    <form>
      User ID (1-610): <input name="user" value="{escape(user)}">
      Genre (naye user ke liye): <select name="genre"><option value="">All</option>{options}</select>
      <button>Recommend</button>
    </form>
    <h2>{escape(heading)}</h2><ol>{items}</ol></body>""")

def api(request):
    from django.http import JsonResponse
    user = request.GET.get("user", "")
    if user.isdigit() and int(user) in matrix.index:
        kind, ids = "personalized", hybrid(int(user))
    else:
        kind, ids = "popular", popular.head(10).index
    data = [{"movieId": int(i), "title": movies.title[i], "genres": movies.genres[i].split("|")} for i in ids]
    return JsonResponse({"type": kind, "recommendations": data})

urlpatterns = [path("", home), path("api/recommend/", api)]
execute_from_command_line(sys.argv)
