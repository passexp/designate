## Summary

<!--
Written by a human, in your own words: what this PR changes and why, in a few
sentences. Required for external contributors. Do not paste AI-generated text
here — put that in the collapsed section below.
-->

Closes #

<!--
If an AI tool wrote or helped write this change, put any summary or
explanation it produced inside the collapsed section below, so reviewers read
your summary first and expand the details only when they need them. Delete the
section if there is nothing to put in it.
-->

<details>
<summary>AI-generated details</summary>

</details>

## Checklist

- [ ] `uv run ruff check .`, `uv run ruff format --check .`, `uv run ty check`, and `uv run pytest` pass
- [ ] Tests added or updated for the change
- [ ] User-facing changes are recorded under `## [Unreleased]` in each affected package's `CHANGELOG.md`
- [ ] Docs updated if behavior or configuration changed
- [ ] For changes to assignment, training, versioning, normalization, storage, the REST API, or deployment: integration and deployment tests run locally ([Testing](https://design-ate.dev/development/contributing/#testing))
- [ ] For changes that add a dependency, change a version requirement, or use a newer API from a dependency: tests pass at the lowest supported versions ([Lowest Supported Versions](https://design-ate.dev/development/contributing/#lowest-supported-versions))
- [ ] For changes with performance implications: benchmark table pasted below ([Performance](https://design-ate.dev/development/contributing/#performance))
