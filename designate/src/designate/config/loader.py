"""Load experiment configuration from JSON or YAML files."""

from __future__ import annotations

import json
from pathlib import Path

from designate.config.schema import ExperimentConfig


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment configuration file.

    Supports JSON natively. YAML requires the ``pyyaml`` optional dependency
    (install with ``pip install designate-core[yaml]``).

    Args:
        path: Path to a JSON or YAML configuration file.

    Returns:
        Validated ExperimentConfig.

    Raises:
        FileNotFoundError: If the file does not exist.
        ImportError: If a YAML file is provided but pyyaml is not installed.
        ValueError: If the file extension is not recognized.
        pydantic.ValidationError: If the configuration is invalid.
    """
    path = Path(path)
    if not path.exists():
        msg = f"Configuration file not found: {path}"
        raise FileNotFoundError(msg)

    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text())
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError:
            msg = (
                f"YAML support requires pyyaml. Install it with: "
                f"pip install designate-core[yaml]"
            )
            raise ImportError(msg) from None
        data = yaml.safe_load(path.read_text())
    else:
        msg = f"Unsupported config file extension: {suffix} (expected .json, .yaml, or .yml)"
        raise ValueError(msg)

    return ExperimentConfig.model_validate(data)
