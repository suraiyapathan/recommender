import pandas as pd
from sqlalchemy import create_engine, text

engine = create_engine("postgresql+psycopg://@localhost/recommender")

with engine.begin() as con:
    con.execute(text("DROP TABLE IF EXISTS ratings, movies"))
    pd.read_csv("ml-latest-small/movies.csv").to_sql("movies", con, index=False)
    pd.read_csv("ml-latest-small/ratings.csv").to_sql("ratings", con, index=False)
    con.execute(text('ALTER TABLE movies ADD PRIMARY KEY ("movieId")'))
    con.execute(text('ALTER TABLE ratings ADD PRIMARY KEY ("userId", "movieId")'))
    con.execute(text('ALTER TABLE ratings ADD FOREIGN KEY ("movieId") REFERENCES movies ("movieId")'))
    for table in ["movies", "ratings"]:
        print(table, con.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar())
