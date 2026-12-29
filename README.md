# Movie Recommendation System

Recommendations on MovieLens (ml-latest-small) using PureSVD collaborative
filtering, a genre-based hybrid, and popular movies for new users. UI in Django.

## Results (top 10, test split)
| Model | Precision | Recall | NDCG |
|---|---|---|---|
| Popularity baseline | 0.110 | 0.088 | 0.142 |
| Collaborative (PureSVD) | 0.189 | 0.172 | 0.255 |
| Hybrid | 0.182 | 0.174 | 0.254 |

## Run
1. Download ml-latest-small from https://grouplens.org/datasets/movielens/ and unzip here
2. pip install -r requirements.txt
3. python web.py runserver

eval.py: baseline and first attempt. eval2.py: final model.

## API
GET /api/recommend/?user=2 returns top 10 movies as JSON.

## Database (PostgreSQL)
Before running web.py: createdb recommender, then python load_db.py

## Posters
Set TMDB_KEY before running. Also: pip install requests
This product uses the TMDB API but is not endorsed or certified by TMDB.
