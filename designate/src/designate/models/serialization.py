"""Envelope serialization for model storage.

The envelope format wraps model state in a JSON-parseable container with
metadata.  This allows inspecting model type and format without fully
deserializing the payload, and supports both JSON and binary payload
formats.

Envelope structure::

    {
        "format_version": "1.0",
        "format": "json",
        "class": "ThompsonSamplingModel",
        "payload": { ... }
    }

For ``format="json"`` the payload is the inline dict from ``to_dict()``.
For binary formats (e.g. ``"joblib"``), the payload is a base64-encoded
string — but binary codec support is provided by a separate module.
"""

from __future__ import annotations

import json
from typing import Any

from designate.models.base import BaseModel

FORMAT_VERSION = "1.0"


def serialize_model(model: BaseModel) -> bytes:
    """Serialize a model into the envelope format.

    Args:
        model: A trained or untrained ``BaseModel`` instance.

    Returns:
        UTF-8 encoded JSON bytes containing the envelope.
    """
    model_dict = model.to_dict()
    envelope: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "format": "json",
        "class": model_dict["class"],
        "payload": model_dict,
    }
    return json.dumps(envelope).encode()


def deserialize_model(data: bytes) -> BaseModel:
    """Deserialize an envelope back into a model instance.

    Supports both the new envelope format and the legacy bare-dict
    format (``to_dict()`` output stored directly) for backwards
    compatibility.

    Args:
        data: Bytes previously returned by ``serialize_model``, or
            legacy JSON bytes from ``json.dumps(model.to_dict()).encode()``.

    Returns:
        A fully restored model instance.

    Raises:
        KeyError: If the model class is not recognised.
        ValueError: If the envelope format is unsupported.
    """
    from designate.models import model_from_dict

    parsed = json.loads(data)
    return deserialize_dict(parsed)


def deserialize_dict(parsed: dict[str, Any]) -> BaseModel:
    """Deserialize a parsed dict (envelope or legacy) into a model.

    Args:
        parsed: A dict — either an envelope with ``format_version`` or
            a legacy ``to_dict()`` output.

    Returns:
        A fully restored model instance.

    Raises:
        KeyError: If the model class is not recognised.
        ValueError: If the envelope format is unsupported.
    """
    from designate.models import model_from_dict

    if "format_version" not in parsed:
        # Legacy format: bare to_dict() output
        return model_from_dict(parsed)

    fmt = parsed.get("format", "json")
    if fmt != "json":
        msg = f"Unsupported envelope format: {fmt!r}. Only 'json' is currently supported."
        raise ValueError(msg)

    return model_from_dict(parsed["payload"])


def peek_envelope(data: bytes) -> dict[str, str]:
    """Read envelope metadata without fully deserializing the model.

    Returns a dict with ``format_version``, ``format``, and ``class``
    keys.  For legacy (non-envelope) data, returns a dict with
    ``format_version`` set to ``"legacy"`` and ``class`` read from the
    bare dict.

    Args:
        data: Bytes as stored in a ``StorageBackend``.

    Returns:
        Metadata dict.
    """
    parsed = json.loads(data)

    if "format_version" not in parsed:
        return {
            "format_version": "legacy",
            "format": "json",
            "class": parsed.get("class", "unknown"),
        }

    return {
        "format_version": parsed["format_version"],
        "format": parsed.get("format", "json"),
        "class": parsed.get("class", "unknown"),
    }
