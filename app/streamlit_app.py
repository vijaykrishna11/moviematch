"""Demo page for the MovieMatch API: ``streamlit run app/streamlit_app.py``.

It only talks to the API (``MOVIEMATCH_API_URL``, default http://127.0.0.1:8000) and keeps the
visitor's ratings in the browser session.
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API = os.environ.get("MOVIEMATCH_API_URL", "http://127.0.0.1:8000").rstrip("/")
EXAMPLE = [
    ("toy story 1995", 4.5),
    ("the matrix 1999", 5.0),
    ("inception 2010", 4.5),
    ("the notebook 2004", 2.0),
]


VARIETY = {"Best match": 0.0, "More variety": 0.2, "Most variety": 0.5}


@st.cache_resource
def client() -> httpx.Client:
    return httpx.Client(base_url=API, timeout=30)


def call(method: str, path: str, **kwargs: Any) -> Any:
    """Call the API; on failure show what went wrong and stop this run of the page."""
    try:
        r = client().request(method, path, **kwargs)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPStatusError as e:
        st.error(f"The API refused the request ({e.response.status_code}): {e.response.text}")
    except httpx.HTTPError:
        st.error(f"Cannot reach the API at {API}. Start it with `make api`.")
    st.stop()


def show_recommendations(body: dict[str, Any]) -> None:
    st.subheader("Recommended movies")
    choice = st.radio(
        "Genres",
        list(VARIETY),
        horizontal=True,
        help="More variety mixes genres in the list, at a small cost in accuracy.",
    )
    result = call("POST", "/recommendations", json={**body, "diversity": VARIETY[choice]})
    if not result["history_size"]:
        st.caption("No ratings yet, so this is a list of recently popular movies.")
    for m in result["recommendations"]:
        with st.container(border=True):
            st.markdown(f"**{m['rank']}. {m['title']}**")
            st.caption(", ".join(m["genres"]) or "No genres listed")
            for reason in m["reasons"]:
                st.write(reason["text"])


def rate_movies() -> None:
    ratings: dict[int, dict[str, Any]] = st.session_state.setdefault("ratings", {})
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Your ratings")
        query = st.text_input("Find a movie", placeholder="Title, for example: the matrix")
        if query.strip():
            found = call("GET", "/movies/search", params={"q": query.strip()[:100], "limit": 20})
            if found:
                movie = st.selectbox("Movie", found, format_func=lambda m: m["title"])
                stars = st.slider("Stars", 0.5, 5.0, 4.0, 0.5)
                if st.button("Add rating", type="primary"):
                    ratings.pop(movie["movie_id"], None)  # a changed rating counts as the latest
                    ratings[movie["movie_id"]] = {"title": movie["title"], "rating": stars}
            else:
                st.info("No movie matches that title.")
        for movie_id, entry in reversed(list(ratings.items())):
            name, remove = st.columns([2, 1])
            name.write(f"{entry['rating']:g} ★  {entry['title']}")
            if remove.button("Remove", key=f"remove-{movie_id}"):
                del ratings[movie_id]
                st.rerun()
        if ratings:
            if st.button("Clear all"):
                ratings.clear()
                st.rerun()
        elif st.button("Load example ratings"):
            for q, stars in EXAMPLE:
                found = call("GET", "/movies/search", params={"q": q, "limit": 1})
                if found:
                    entry = {"title": found[0]["title"], "rating": stars}
                    ratings[found[0]["movie_id"]] = entry
            st.rerun()
    with right:
        body = [{"movie_id": i, "rating": e["rating"]} for i, e in ratings.items()]
        show_recommendations({"ratings": body})


def browse_users() -> None:
    users = call("GET", "/users")
    left, right = st.columns(2, gap="large")
    with left:
        user = st.selectbox(
            "Demo user",
            users,
            format_func=lambda u: f"User {u['user_id']} ({u['n_ratings']} ratings)",
        )
        st.subheader("Most recent ratings")
        history = call("GET", f"/users/{user['user_id']}", params={"limit": 20})
        st.dataframe(
            [
                {"Movie": m["title"], "Stars": m["rating"], "Date": m["rated_at"]}
                for m in history["ratings"]
            ],
            hide_index=True,
        )
    with right:
        show_recommendations({"user_id": user["user_id"]})


st.set_page_config(page_title="MovieMatch", layout="wide")
st.title("MovieMatch")
health = call("GET", "/health")
st.write(
    f"Movie recommendations from {health['n_movies']:,} MovieLens movies, "
    f"using ratings made before {health['as_of'][:10]}. Later movies and ratings are not known."
)
mode = st.radio("Show", ["Rate movies yourself", "MovieLens users"], horizontal=True)
if mode == "Rate movies yourself":
    rate_movies()
else:
    browse_users()
st.divider()
st.caption(
    "Data: MovieLens 32M, F. Maxwell Harper and Joseph A. Konstan (2015), "
    "https://doi.org/10.1145/2827872. For research use only. "
    "Not endorsed by the University of Minnesota or GroupLens."
)
