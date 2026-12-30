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

STYLE = """<meta charset="utf-8"><style>
body{margin:0;background:#141414;color:#fff;font-family:Helvetica,Arial,sans-serif}
nav{display:flex;flex-wrap:wrap;gap:16px;justify-content:space-between;align-items:center;padding:18px 4%}
.logo{text-decoration:none;color:#ff4d5a;font-size:28px;font-weight:800}
input,select{background:#222;color:#fff;border:1px solid #555;padding:8px;border-radius:4px}
button{background:#ff4d5a;color:#fff;border:0;padding:9px 18px;border-radius:4px;font-weight:700;cursor:pointer}
.hero{padding:70px 4%;background:linear-gradient(100deg,#000 30%,#5b1620)}
.hero h1{font-size:40px;margin:8px 0}
h2{margin:28px 4% 8px;font-size:20px}
.row{display:flex;gap:12px;overflow-x:auto;padding:10px 4%}
.card{color:#fff;text-decoration:none;flex:0 0 170px;height:255px;border-radius:8px;padding:12px;box-sizing:border-box;display:flex;flex-direction:column;justify-content:flex-end;transition:transform .2s}
.card:hover{transform:scale(1.07)}
.card span{font-size:12px;color:#ccc;margin-top:6px}
</style>"""

import os, requests
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

KEY = os.environ.get("TMDB_KEY", "")
links = pd.read_csv("ml-latest-small/links.csv").set_index("movieId")["tmdbId"]

@lru_cache(maxsize=None)
def fetch(i):
    r = requests.get(f"https://api.themoviedb.org/3/movie/{int(links[i])}", params={"api_key": KEY}, timeout=5)
    r.raise_for_status()
    p = r.json().get("poster_path")
    return "https://image.tmdb.org/t/p/w342" + p if p else ""

def poster(i):
    try:
        return fetch(int(i)) if KEY else ""
    except Exception as e:
        print("Poster nahi mila:", i, type(e).__name__)
        return ""

def background(i, hue):
    url = poster(i)
    if url:
        return f"background:linear-gradient(transparent 45%,#000 95%),url({url}) center/cover"
    return f"background:linear-gradient(160deg,hsl({hue},55%,40%),#1b1b1b)"

def card(i):
    hue = int(i) * 47 % 360
    title = escape(movies.title[i])
    genres = escape(movies.genres[i].replace("|", " · "))
    return f'<a class="card" href="/?movie={int(i)}" style="{background(i, hue)}"><b>{title}</b><span>{genres}</span><span>★ {stars(i)}</span></a>'

def row(name, ids):
    list(ThreadPoolExecutor(8).map(poster, ids))
    cards = "".join(card(i) for i in ids)
    return f'<h2>{escape(name)}</h2><div class="row">{cards}</div>'

def top(genre):
    return popular[popular.genres.str.contains(genre, regex=False)].head(10).index

def stars(i):
    return round(float(s["mean"].get(i, 0)), 1)

def trailer(i):
    try:
        r = requests.get(f"https://api.themoviedb.org/3/movie/{int(links[i])}/videos", params={"api_key": KEY}, timeout=5)
        for v in r.json().get("results", []):
            if v["site"] == "YouTube" and v["type"] == "Trailer":
                return f'<h2>Trailer</h2><iframe style="margin:0 4%;width:92%;max-width:800px;aspect-ratio:16/9;border:0" src="https://www.youtube.com/embed/{v["key"]}" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>'
    except Exception as e:
        print("Trailer nahi mila:", type(e).__name__)
    return "<h2>Trailer available nahi hai</h2>"

def watch(i):
    try:
        r = requests.get(f"https://api.themoviedb.org/3/movie/{int(links[i])}/watch/providers", params={"api_key": KEY}, timeout=5)
        d = r.json().get("results", {}).get("IN", {})
        names = sorted({p["provider_name"] for k in ("flatrate", "rent", "buy") for p in d.get(k, [])})
        if names:
            return f'<h2>Kahan dekhein</h2><p style="margin:8px 4%">{escape(", ".join(names))} · <a style="color:#ff4d5a" target="_blank" href="{escape(d["link"])}">Poori jaankari</a><br><small>Data: JustWatch</small></p>'
    except Exception as e:
        print("Platform info nahi mili:", type(e).__name__)
    return "<h2>India mein platform ki jaankari nahi mili</h2>"

def movie_page(i):
    from sklearn.metrics.pairwise import cosine_similarity
    items = svd.components_.T
    x = items[[matrix.columns.get_loc(i)]]
    sim = pd.Series(cosine_similarity(x, items)[0], index=matrix.columns)
    ids = sim.drop(i).nlargest(10).index
    return HttpResponse(f"""{STYLE}<nav><a class="logo" href="/">CineMatch</a></nav>
    <div class="hero"><h1>{escape(movies.title[i])}</h1>
    <div>{escape(movies.genres[i].replace("|", " · "))}</div>
    <div>★ {stars(i)} / 5</div></div>{trailer(i)}{watch(i)}{row("Is movie jaisi aur movies", ids)}""")

def home(request):
    m = request.GET.get("movie", "")
    if m.isdigit() and int(m) in matrix.columns:
        return movie_page(int(m))
    user = request.GET.get("user", "").strip()
    genre = request.GET.get("genre", "")
    if user.isdigit() and int(user) in matrix.index:
        ids = hybrid(int(user))
        rows = row("AI Picks: Aapke liye", ids) + row("Aapki top rated movies", matrix.loc[int(user)].nlargest(10).index)
    else:
        ids = top(genre)
        rows = row("Popular " + (genre or "movies"), ids)
    rows += row("Popular Action", top("Action")) + row("Popular Comedy", top("Comedy"))
    options = "".join(
        f"<option {'selected' if x == genre else ''}>{x}</option>"
        for x in ["Action", "Comedy", "Drama", "Romance", "Thriller", "Sci-Fi", "Horror"])
    hero = ids[0]
    return HttpResponse(f"""{STYLE}
    <nav><div class="logo">CineMatch</div>
    <form><input name="user" placeholder="User ID (1-610)" value="{escape(user)}">
    <select name="genre"><option value="">All genres</option>{options}</select>
    <button>Recommend</button></form></nav>
    <div class="hero"><div>TOP PICK</div><h1>{escape(movies.title[hero])}</h1>
    <div>{escape(movies.genres[hero].replace("|", " · "))}</div><div>★ {stars(hero)} / 5</div></div>{rows}""")

def api(request):
    from django.http import JsonResponse
    user = request.GET.get("user", "")
    if user.isdigit() and int(user) in matrix.index:
        kind, ids = "personalized", hybrid(int(user))
    else:
        kind, ids = "popular", popular.head(10).index
    data = [{"movieId": int(i), "title": movies.title[i], "genres": movies.genres[i].split("|")} for i in ids]
    return JsonResponse({"type": kind, "recommendations": data})

def similar(request):
    from django.http import JsonResponse
    from sklearn.metrics.pairwise import cosine_similarity
    movie = request.GET.get("movie", "")
    user = request.GET.get("user", "")
    out = {}
    if movie.isdigit() and int(movie) in matrix.columns:
        items = svd.components_.T
        i = matrix.columns.get_loc(int(movie))
        s = pd.Series(cosine_similarity(items[[i]], items)[0], index=matrix.columns)
        out["movie"] = movies.title[int(movie)]
        out["similar_movies"] = [movies.title[m] for m in s.drop(int(movie)).nlargest(10).index]
    if user.isdigit() and int(user) in matrix.index:
        i = matrix.index.get_loc(int(user))
        s = pd.Series(cosine_similarity(f[[i]], f)[0], index=matrix.index)
        out["similar_users"] = [int(u) for u in s.drop(int(user)).nlargest(5).index]
    return JsonResponse(out)

urlpatterns = [path("api/similar/", similar), path("", home), path("api/recommend/", api)]
execute_from_command_line(sys.argv)
