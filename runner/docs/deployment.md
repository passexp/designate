# Deployment Guide

For the full deployment guide — including infrastructure provisioning,
pricing, Docker setup, managed databases, TLS, and monitoring — see the
[main deployment documentation](../../docs/operate/deployment.md).

## Quick Reference

```bash
cd runner/
cp .env.example .env
# Edit .env — set POSTGRES_PASSWORD and DESIGNATE_CONFIG
docker compose up -d
curl http://localhost:8000/health
```

## Related

- [Runtime configuration](runtime-config.md) — environment variables reference
- [Experiment configuration](experiment-config.md) — config schema reference
