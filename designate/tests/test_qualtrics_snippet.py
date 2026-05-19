"""Tests for :mod:`designate.qualtrics_snippet`."""

from __future__ import annotations

from designate.config.schema import (
    CovariateConfig,
    CovariateType,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    TreatmentConfig,
    TreatmentStructure,
)
from designate.models import ModelType
from designate.qualtrics_snippet import (
    assign_web_service_json_template,
    javascript_fetch_sketch,
    render_bundle,
)


def _config(**covariates: CovariateConfig) -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="t"),
        covariates=dict(covariates),
        treatments=TreatmentConfig(structure=TreatmentStructure.DISCRETE, labels=["A", "B"]),
        model=ModelConfig(type=ModelType.FIXED_PROBABILITY),
    )


def test_assign_template_numbers_unquoted_pipes():
    cfg = _config(
        age=CovariateConfig(type=CovariateType.NUMERIC),
        n=CovariateConfig(type=CovariateType.INTEGER),
    )
    s = assign_web_service_json_template(cfg)
    assert '"age": ${e://Field/age}' in s
    assert '"n": ${e://Field/n}' in s
    assert '"participant_id": "${e://Field/ResponseID}"' in s
    assert "covariates" in s


def test_assign_template_categorical_quoted_pipe():
    cfg = _config(g=CovariateConfig(type=CovariateType.CATEGORICAL))
    s = assign_web_service_json_template(cfg)
    assert '"g": "${e://Field/g}"' in s


def test_profile_label_shim_extra_line():
    cfg = _config(x=CovariateConfig(type=CovariateType.NUMERIC))
    s = assign_web_service_json_template(cfg, extra_covariate_lines=['    "profile_label": "p1"'])
    assert '"profile_label": "p1"' in s
    assert '"x": ${e://Field/x}' in s


def test_javascript_sketch_contains_keys_and_url():
    cfg = _config(
        a=CovariateConfig(type=CovariateType.NUMERIC),
        b=CovariateConfig(type=CovariateType.CATEGORICAL),
    )
    js = javascript_fetch_sketch(cfg, assign_url_placeholder="http://x/assign")
    assert "http://x/assign" in js
    assert '"a": null' in js
    assert '"b": null' in js
    assert "fetch" in js


def test_render_bundle_includes_sections():
    cfg = _config(z=CovariateConfig(type=CovariateType.BOOLEAN))
    out = render_bundle(cfg, profile_label_shim="p1")
    assert "Web Service JSON template" in out
    assert "JavaScript sketch" in out
    assert '"profile_label": "p1"' in out
