"""Envelope serialization for model storage.

The envelope format wraps model state in a JSON-parseable container with
metadata.  This allows inspecting model type and format without fully
deserializing the payload, and supports both JSON and binary payload
formats.

Envelope structure::

    {"format_version": "1.0", "format": "json", "class": "ThompsonSamplingModel", "payload": {...}}

For ``format="json"`` the payload is the inline dict from ``to_dict()``.
For binary formats (e.g. ``"joblib"``), the payload is a base64-encoded
string — but binary codec support is provided by a separate module.
"""

from __future__ import annotations

import json
from enum import StrEnum
from typing import Any

from designate.models.base import BaseModel

FORMAT_VERSION = "1.0"


class SerializationFormat(StrEnum):
    """Envelope payload format."""

    JSON = "json"
    JOBLIB = "joblib"


def serialize_model(model: BaseModel) -> bytes:
    """Serialize a model into the envelope format.

    Args:
        model: A trained or untrained ``BaseModel`` instance.

    Returns:
        UTF-8 encoded JSON bytes containing the envelope.
    """
    model_dict = model.to_dict()
    fmt = SerializationFormat(model_dict.pop("format", SerializationFormat.JSON))
    envelope: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "format": fmt,
        "class": model_dict["class"],
        "payload": model_dict if fmt == SerializationFormat.JSON else model_dict["payload"],
    }
    if fmt != SerializationFormat.JSON:
        envelope["config"] = model_dict.get("config", {})
        if "state" in model_dict:
            envelope["state"] = model_dict["state"]
    return json.dumps(envelope).encode()


def deserialize_model(data: bytes) -> BaseModel:
    """Deserialize an envelope back into a model instance.

    Args:
        data: Bytes previously returned by ``serialize_model``.

    Returns:
        A fully restored model instance.

    Raises:
        KeyError: If the model class is not recognised.
        ValueError: If the envelope format or version is unsupported.
    """
    parsed = json.loads(data)

    if "format_version" not in parsed:
        msg = "Missing 'format_version' key — not a valid envelope."
        raise ValueError(msg)

    return _decode_envelope(parsed)


def _decode_envelope(envelope: dict[str, Any]) -> BaseModel:
    """Decode a parsed envelope dict into a model."""
    from designate.models import model_from_dict

    fmt = SerializationFormat(envelope.get("format", SerializationFormat.JSON))
    if fmt == SerializationFormat.JSON:
        return model_from_dict(envelope["payload"])

    if fmt == SerializationFormat.JOBLIB:
        # Reconstruct the dict that JoblibMixin.from_dict expects
        data: dict[str, Any] = {
            "class": envelope["class"],
            "config": envelope.get("config", {}),
            "payload": envelope["payload"],
        }
        if "state" in envelope:
            data["state"] = envelope["state"]
        return model_from_dict(data)

    msg = f"Unsupported envelope format: {fmt!r}. Supported: {list(SerializationFormat)}."
    raise ValueError(msg)


def peek_envelope(data: bytes) -> dict[str, str]:
    """Read envelope metadata without fully deserializing the model.

    Returns a dict with ``format_version``, ``format``, and ``class``
    keys.

    Args:
        data: Bytes as stored in a ``StorageBackend``.

    Returns:
        Metadata dict.

    Raises:
        ValueError: If the data is not a valid envelope.
    """
    parsed = json.loads(data)

    if "format_version" not in parsed:
        msg = "Missing 'format_version' key — not a valid envelope."
        raise ValueError(msg)

    return {
        "format_version": parsed["format_version"],
        "format": parsed.get("format", SerializationFormat.JSON),
        "class": parsed.get("class", "unknown"),
    }
