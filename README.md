# surrender (3dAI)

Local multi-view image-to-3D pipeline for Apple Silicon (`MPS` + `MLX`). Converts 1–4 constant-lit reference images (`front`, `left`, `back`, `right`) into a game-ready, UV-textured `.glb` (`+Y` up, `+Z` forward, bottom-center `(0, 0, 0)` pivot) with a `.meta.json` metadata sidecar.

## Key Capabilities

- **Multi-View Reconstruction (`Hunyuan3D-2mv Turbo`)** — Direct-device safetensors loading (`skip_vae=True`) + FlashVDM surface extraction.
- **MLX Paint Pipeline (`q8` Mmap Safetensors)** — Cached quantized 8-bit MLX UNet weights with 3D Pose RoPE forwarding, 180° normal alignment fix, and `+Z` orientation restoration.
- **Hybrid Texture Compositing** — Combines a 360° MLX diffusion base with 2px-eroded Voronoi-filled orthographic projections for crisp front/back details without dark rim bleed.
- **Game-Ready Normalization** — Automatic bottom-center grounding, uniform meter scaling (`1.8m` default), PBR defaults (`metallic=0.0`, `roughness=0.8`), and provenance `.meta.json`.
- **Interactive Web Inspector & MCP Server** — Built-in Three.js `.glb` inspector (with drag-and-drop preview) and `stdio` MCP tools (`status`, `generate`, `normalize`, `list_assets`, `model_info`).

## Setup (Apple Silicon / macOS)

```bash
# 1. Create Python 3.14 environment and install Hunyuan3D-MLX + Metal rasterizer packages
uv venv .venv-hunyuan --python 3.14
(cd vendor/hunyuan3d-mlx && UV_PROJECT_ENVIRONMENT=../../.venv-hunyuan uv sync)
uv pip install --python .venv-hunyuan/bin/python mcp spandrel scipy pytest ruff

# 2. Build in-place C++ mesh processor extension
(cd vendor/hunyuan3d-mlx/hy3dgen/texgen/differentiable_renderer && ../../../../.venv-hunyuan/bin/python setup.py build_ext --inplace)
```

Runtime checkpoints download automatically to `~/.cache/huggingface` on first run and cache mmap `q8` paint weights in `~/.cache/hy3dgen/mlx_fast`.

## Usage

```bash
# Generate a game-ready 3D character from 3 unlit views
./lab generate \
  --front front.png \
  --left left.png \
  --back back.png \
  --output output/character.glb

# Normalize an existing GLB in-place
./lab normalize model.glb --target-height 1.8

# Inspect in the browser (drag & drop any .glb or pass a path)
./lab view output/character.glb

# Start MCP server (stdio)
./lab mcp
```

See [docs/TUTORIAL.md](docs/TUTORIAL.md) for input preparation rules (including constant shadowless albedo lighting), CLI options, and MCP schemas.

## Project Layout

```text
surrender/
├── lab                       # Unified CLI, viewer, Blender, and MCP launcher
├── scripts/
│   ├── hunyuan_mv_generate.py  # Core shape + MLX UV paint + GLB pipeline
│   ├── normalize_glb.py        # Pivot, scale, and PBR normalization
│   ├── render_views.py         # Headless Blender 4-angle QA renderer
│   └── sharpen_texture.py      # Optional post-bake texture sharpening
├── image_to_3dlab/
│   └── mcp_server.py           # MCP server (stdio)
├── viewer/
│   └── index.html              # Three.js interactive GLB inspector
├── vendor/hunyuan3d-mlx/       # Patched MLX + Metal rasterizer backend
├── docs/TUTORIAL.md            # Input guidelines & API reference
└── tests/test_pipeline.py      # Automated lint & unit test suite
```

## License & Notices

Code in `scripts/`, `image_to_3dlab/`, `viewer/`, and `tests/` is MIT-licensed ([LICENSE](LICENSE)). Vendored `vendor/hunyuan3d-mlx/` components and HuggingFace model checkpoints remain subject to their respective upstream terms — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
