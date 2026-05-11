"""Generate Qualtrics-oriented assignment call templates from ``experiment.yaml``.

The advisor workflow (Phase C) is: load ``ExperimentConfig``, emit the
``covariates`` object shape the runner expects on ``POST /assign``, using
Qualtrics Survey Flow piped text (``${e://Field/...}``) by convention.
Embedders in in-survey JavaScript must replace those with runtime Embedded
Data or question APIs — this module documents that split in comments.

Not Qualtrics-specific at the schema level: only the default pipe format is
XM-style piped text.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from designate.config.loader import load_config
from designate.config.schema import CovariateType, ExperimentConfig


def _embedded_field_pipe(field: str) -> str:
    return "${e://Field/" + field + "}"


def _covariates_json_object_lines(
    config: ExperimentConfig,
    *,
    extra_covariate_lines: list[str] | None = None,
) -> list[str]:
    """Lines inside a JSON ``covariates`` object (key/value, no outer braces)."""
    lines: list[str] = []
    for name, cov in sorted(config.covariates.items()):
        pipe = _embedded_field_pipe(name)
        if cov.type in (CovariateType.NUMERIC, CovariateType.INTEGER):
            lines.append(f'    "{name}": {pipe}')
        else:
            lines.append(f'    "{name}": "{pipe}"')
    if extra_covariate_lines:
        lines.extend(extra_covariate_lines)
    return lines


def assign_web_service_json_template(
    config: ExperimentConfig,
    *,
    participant_id_pipe: str | None = None,
    extra_covariate_lines: list[str] | None = None,
) -> str:
    """Full ``POST /assign`` body for Qualtrics Web Service (``application/json``).

    ``extra_covariate_lines`` are full ``"key": value`` lines (4-space indent),
    comma-separated automatically with other covariates. Example::

        '    "profile_label": "p1"'
    """
    if participant_id_pipe is None:
        participant_id_pipe = _embedded_field_pipe("ResponseID")
    inner = _covariates_json_object_lines(config, extra_covariate_lines=extra_covariate_lines)
    cov_block = "{\n" + ",\n".join(inner) + "\n  }"
    return (
        "{\n"
        f'  "participant_id": "{participant_id_pipe}",\n'
        f'  "covariates": {cov_block}\n'
        "}"
    )


def javascript_fetch_sketch(config: ExperimentConfig, *, assign_url_placeholder: str) -> str:
    """Minimal ``fetch`` sketch; covariate values are TODOs (not piped text).

    In Qualtrics in-survey JavaScript, replace each ``null`` with Embedded Data
    reads (e.g. ``Qualtrics.SurveyEngine.getEmbeddedData("age")``) and coerce
    types to satisfy the runner schema.
    """
    lines: list[str] = []
    for name, cov in sorted(config.covariates.items()):
        hint = "number (parse from embedded / question)"
        if cov.type in (CovariateType.CATEGORICAL, CovariateType.BOOLEAN):
            hint = "string (embedded / recode)"
        lines.append(f"    {json.dumps(name)}: null,  // TODO: {hint}")
    cov_body = "\n".join(lines)
    return (
        f"// Generated sketch — replace ASSIGN_URL and fill covariates before use.\n"
        f"// assignUrl: runner `POST /assign` endpoint\n"
        f"const assignUrl = {json.dumps(assign_url_placeholder)};\n"
        f"const participantId = /* TODO: e.g. Qualtrics embedded ResponseID */ null;\n"
        f"const covariates = {{\n{cov_body}\n}};\n"
        f"const res = await fetch(assignUrl, {{\n"
        f"  method: 'POST',\n"
        f"  headers: {{ 'Content-Type': 'application/json' }},\n"
        f"  body: JSON.stringify({{ participant_id: participantId, covariates }}),\n"
        f"}});\n"
        f"// const assignment = await res.json();\n"
    )


def render_bundle(
    config: ExperimentConfig,
    *,
    assign_url_placeholder: str = "https://YOUR_RUNNER_HOST:8000/assign",
    profile_label_shim: str | None = None,
) -> str:
    """All sections concatenated for stdout or saving to a file."""
    extras: list[str] | None = None
    if profile_label_shim is not None:
        extras = [f'    "profile_label": {json.dumps(profile_label_shim)}']
    assign = assign_web_service_json_template(config, extra_covariate_lines=extras)
    js = javascript_fetch_sketch(config, assign_url_placeholder=assign_url_placeholder)
    return (
        "## POST /assign — Qualtrics Web Service JSON template "
        "(application/json body)\n\n"
        f"{assign}\n\n"
        "## In-survey JavaScript sketch (runtime embedded data; not piped text)\n\n"
        f"{js}\n"
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Print Qualtrics /assign templates from an experiment.yaml.",
    )
    p.add_argument("config", type=Path, help="Path to experiment.yaml or .json")
    p.add_argument(
        "--assign-url",
        default="https://YOUR_RUNNER_HOST:8000/assign",
        help="Placeholder URL embedded in the JavaScript sketch.",
    )
    p.add_argument(
        "--profile-label-shim",
        default=None,
        metavar="VALUE",
        help='If set, adds a "profile_label" covariate with this string (e.g. p1).',
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    config = load_config(args.config)
    text = render_bundle(
        config,
        assign_url_placeholder=args.assign_url,
        profile_label_shim=args.profile_label_shim,
    )
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
