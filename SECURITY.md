# Security Policy

## Supported versions

Designate is pre-1.0. Security fixes go into the latest release of each
package; older releases are not patched.

| Package | Supported |
|---------|-----------|
| `designate-core` | latest 0.x release |
| `designate-runner` | latest 0.x release |
| `designate-analysis` | latest 0.x release |
| `onorm` | latest 0.x release |

## Reporting a vulnerability

**Do not open a public issue for a security vulnerability.**

Report it privately through GitHub:
[Report a vulnerability](https://github.com/passexp/designate/security/advisories/new).
Include the affected package and version, a description of the issue, and
steps or a proof of concept to reproduce it.

We aim to acknowledge reports within 5 working days and to agree on a
disclosure timeline with you once the issue is confirmed. Fixes are released as
a new version of the affected package and announced in its changelog and in a
GitHub security advisory, crediting the reporter unless they prefer otherwise.

## Known limitations

`designate-runner` currently has no built-in authentication, authorization, or
rate limiting. It must be deployed behind a gateway or on a private network
that provides these; see the
[deployment guide](https://design-ate.dev/guides/deployment/). Reports that the
runner is reachable without credentials when exposed directly are expected
behavior, not vulnerabilities — but issues that bypass a correctly configured
gateway, or that let a participant affect another participant's assignment or
data, are in scope.
