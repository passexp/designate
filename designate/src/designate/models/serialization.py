"""Bytes <-> model conversion for model storage.

A stored model is the UTF-8 JSON of :meth:`BaseModel.to_dict`.  Models with
non-JSON state (see :class:`JoblibMixin`) embed it as base64 inside that
JSON, so there is a single format.
"""

from __future__ import annotations

import json

from .base import BaseModel
from .registry import model_from_dict


def serialize_model(model: BaseModel) -> bytes:
    """Encode *model* for storage."""
    return json.dumps(model.to_dict()).encode()


def deserialize_model(data: bytes) -> BaseModel:
    """Decode bytes produced by :func:`serialize_model`."""
    return model_from_dict(json.loads(data))
