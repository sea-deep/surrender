# Agent Instructions — 3dAI

See [docs/TUTORIAL.md](docs/TUTORIAL.md) for complete usage, input preparation rules, CLI flags, and MCP tool schemas.

## Quick Commands

```bash
# CLI
./lab generate --front f.png [--left l.png] [--back b.png] [--right r.png] --output out.glb

# MCP server (stdio)
./lab mcp

# Tests & lint
.venv-hunyuan/bin/python -m pytest -q tests/test_pipeline.py
.venv-hunyuan/bin/ruff check scripts/ image_to_3dlab/ tests/
```

## Rules
- Keep `.venv-hunyuan` (Python 3.14) as the single runtime environment.
- Never run multiple inference jobs concurrently on 16 GB unified memory.
- Always preserve the `.meta.json` sidecar beside every generated `.glb`.
- No co-author trailers in commits.
