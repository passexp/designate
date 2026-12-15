"""MkDocs hook: expose each workspace package's version on main to templates.

The home page lists the four packages with their PyPI versions, which a script
fetches in the browser so they stay current between docs builds. This hook adds
the version each package's ``pyproject.toml`` holds at build time, which is the
version on main, so the page can show it beside PyPI's when the two differ.
Templates read it as ``config.extra.packages``: one mapping per package with
``name``, ``version`` and ``path`` (the package's directory in the repository).
"""

import tomllib
from pathlib import Path

# Workspace directories, in the order the home page lists them.
_PACKAGE_DIRS = ("designate", "onorm", "runner", "analysis")


def on_config(config):
    root = Path(config.config_file_path).parent
    packages = []
    for directory in _PACKAGE_DIRS:
        with (root / directory / "pyproject.toml").open("rb") as f:
            project = tomllib.load(f)["project"]
        packages.append({"name": project["name"], "version": project["version"], "path": directory})
    config.extra["packages"] = packages
    return config
