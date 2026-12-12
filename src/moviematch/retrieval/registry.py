"""Build retrievers from config entries."""

from __future__ import annotations

from typing import Any

from moviematch.retrieval.base import Backfill, Retriever
from moviematch.retrieval.item_item import ItemItem
from moviematch.retrieval.popularity import Popularity


def build(spec: dict[str, Any], n_items: int, defaults: dict[str, Any] | None = None) -> Retriever:
    spec = {**(defaults or {}), **spec}
    kind = spec.pop("type")
    name = spec.pop("name", None)
    backfill = spec.pop("backfill", None)
    if kind == "popularity":
        model: Retriever = Popularity(n_items, name=name, **spec)
    elif kind == "item_item":
        model = ItemItem(n_items, name=name, **spec)
    else:
        raise ValueError(f"unknown retriever type {kind!r}")
    if backfill:
        fallback = build(dict(backfill), n_items)
        model = Backfill(model, fallback)
        if name:
            model.name = name
    return model
