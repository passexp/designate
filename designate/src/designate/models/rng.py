"""Shared RNG state serialization for numpy Generators."""

import numpy as np


def serialize_rng_state(rng: np.random.Generator) -> dict:
    """Convert RNG bit_generator state to a JSON-serializable dict."""
    raw = rng.bit_generator.state
    s = raw["state"]
    return {
        "bit_generator": raw["bit_generator"],
        "state": {k: str(v) for k, v in s.items()},
        "has_uint32": raw["has_uint32"],
        "uinteger": raw["uinteger"],
    }


def restore_rng_state(rng: np.random.Generator, data: dict) -> None:
    """Restore RNG bit_generator state from serialized dict."""
    rng.bit_generator.state = {
        "bit_generator": data["bit_generator"],
        "state": {k: int(v) for k, v in data["state"].items()},
        "has_uint32": data["has_uint32"],
        "uinteger": data["uinteger"],
    }
