"""Build retrievers from config entries."""

from __future__ import annotations

import itertools
from typing import Any

import pandas as pd

from moviematch.retrieval.base import Backfill, Retriever
from moviematch.retrieval.item_item import ItemItem
from moviematch.retrieval.popularity import Popularity


def build(
    spec: dict[str, Any],
    n_items: int,
    defaults: dict[str, Any] | None = None,
    spark_conf: dict[str, Any] | None = None,
    movies: pd.DataFrame | None = None,
    tags: pd.DataFrame | None = None,
) -> Retriever:
    """``spark_conf`` is for retrievers that train in Spark (ALS), ``movies`` and ``tags`` for
    those that use content (Phase 5)."""
    spec = {**(defaults or {}), **spec}
    kind = spec.pop("type")
    name = spec.pop("name", None)
    backfill = spec.pop("backfill", None)
    if kind == "popularity":
        model: Retriever = Popularity(n_items, name=name, **spec)
    elif kind == "item_item":
        model = ItemItem(n_items, name=name, **spec)
    elif kind == "als":
        from moviematch.retrieval.als import ALS

        model = ALS(n_items, name=name, spark_conf=spark_conf, **spec)
    elif kind == "tag_content":
        from moviematch.retrieval.tag_content import TagContent

        if movies is None or tags is None:
            raise ValueError("tag_content needs the movies and tags tables")
        model = TagContent(n_items, tags, movies, name=name, **spec)
    elif kind == "two_tower":
        from moviematch.retrieval.two_tower import TwoTower

        if movies is None:
            raise ValueError("two_tower needs the movies table")
        model = TwoTower(n_items, movies, name=name, **spec)
    else:
        raise ValueError(f"unknown retriever type {kind!r}")
    if backfill:
        fallback = build(dict(backfill), n_items)
        model = Backfill(model, fallback)
        if name:
            model.name = name
    return model


def expand_grid(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand ``grid: {param: [values]}`` into one spec per combination, named by its values."""
    spec = dict(spec)
    grid = spec.pop("grid", None)
    if not grid:
        return [spec]
    keys = sorted(grid)
    out = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        s = {**spec, **dict(zip(keys, combo, strict=True))}
        tag = "_".join(
            f"{k}{v:g}" if isinstance(v, float) else f"{k}{v}"
            for k, v in zip(keys, combo, strict=True)
        )
        s["name"] = f"{spec.get('name', spec['type'])}__{tag}"
        out.append(s)
    return out
