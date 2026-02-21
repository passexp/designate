# Getting Started

*This page is a placeholder — see [designate-879](https://github.com/passexp/designate) for the full quickstart guide.*

## Installation

```bash
pip install designate-core
```

This installs `designate-core` along with its dependencies `onorm` and `bwd`.

## Running the API

```bash
# Clone the repository
git clone https://github.com/passexp/designate.git
cd designate

# Install all workspace packages
uv sync

# Run the API server
uv run uvicorn runner.src.runner.main:app --host 0.0.0.0 --port 8000
```
