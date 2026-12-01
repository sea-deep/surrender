# 3dAI Tutorial — User & Agent Guide

This guide explains what **3dAI** accepts, how to prepare reference images for best results, and how to run the pipeline via CLI or MCP.

---

## 1. What 3dAI Does

**Input:** 1 to 4 reference images of a single 3D object (`front`, `left`, `back`, `right`).  
**Output:**
- `<output>.glb` — Decimated, UV-mapped, textured 3D mesh ready for game engines (Blender, Unreal, Unity, Godot).
- `<output>.meta.json` — Metadata sidecar recording input paths, parameters, triangle/vertex counts, file size, timings, and timestamp.

---

## 2. Accepted Inputs

| Argument | Required | Description |
|---|---|---|
| `--front` | Yes | Front-facing view (0°). Also used as the sole view in single-view mode. |
| `--left` | Optional | Left side profile (90° clockwise from front). |
| `--back` | Optional | Back-facing view (180°). |
| `--right` | Optional | Right side profile (270° clockwise from front). |
| `--output` | Yes | Output `.glb` file path (parent directories are created automatically). |

Supported image formats: `.png` (RGB or RGBA with transparent background), `.jpg`, `.webp`.

---

## 3. How to Prepare Reference Images

Multi-view 3D reconstruction quality depends heavily on input consistency:

1. **Consistent framing & scale:** All supplied views (`front`, `left`, `back`, `right`) must show the **exact same object** at the **same height, scale, and vertical alignment**.
2. **Clean background:** Use a transparent background (RGBA `.png`) or a plain, solid light-grey/white background with no floor shadows, text, watermarks, or extra props.
   - Transparent RGBA images automatically skip background removal.
   - Solid-background images are automatically segmented using `u2net`.
3. **Constant, flat albedo lighting (CRITICAL):** All reference images must use **constant, flat, shadowless ambient lighting** across every part of the character/prop (uniform brightness on all sides, no cast shadows under the chin/arms/belt, no directional highlights). Any directional lighting or baked ambient occlusion in the input images gets baked directly into the 3D texture as dark patches or seams across views. When starting from lit concept art, run a flat unlit/de-lit image-generation edit first.
4. **Neutral pose & flat studio color:** For characters, use a standing **A-pose** or **T-pose** with consistent exposure across all views.
5. **Resolution:** 512×512 to 1024×1024 square images work best (inputs are resized internally to 512px).
6. **1 vs 3 views:** Single-view (`--front` only) works for simple props; 3 views (`--front`, `--left`, `--back`) is strongly recommended for characters so the back and sides are accurately shaped instead of guessed.

---

## 4. Running via CLI

```bash
# Multi-view character (recommended)
./lab generate \
  --front path/to/front.png \
  --left path/to/left.png \
  --back path/to/back.png \
  --output output/my_character/character.glb

# Single-view prop
./lab generate --front path/to/prop.png --output output/my_prop/prop.glb --decimate 3000
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--shape-steps` | `5` | Diffusion steps for geometry (`5` is optimal for the turbo model). |
| `--octree-resolution` | `192` | Marching cubes density (`128` = faster, `192` = balanced, `256` = fine detail). |
| `--decimate` | `12000` | Target triangle count before UV baking (`10000–15000` for smooth low-poly characters, `3500` for ultra-low-poly props, `0` to skip). |
| `--texture-size` | `1024` | Baked UV texture resolution (`512` or `1024`). |
| `--paint-mode` | `hybrid` | `hybrid` (cached q8 mmap Paint-MLX 360° base + Voronoi-clean MV projection), `diffusion` (Paint-MLX + RealESRGAN-x4), or `project` (sub-second direct MV projection). |
| `--no-remove-bg` | `false` | Skip automatic background removal. |
| `--no-texture` | `false` | Export geometry only without UV texture baking (much faster for quick shape checks). |
| `--target-height` | `1.8` | Normalize output height in meters (`0` to skip), grounding pivot to bottom-center `(0, 0, 0)`. |
| `--seed` | `42` | Random seed for reproducible geometry. |

---

## 5. Running via MCP (Antigravity, Claude Code, Codex)

Start the server with `./lab mcp` (already registered as `3dAI` in MCP configs).

### Tools

- **`status()`** — Returns `{"status": "ok", "pipeline": "3dAI", "device": "mps"}`.
- **`generate(front, output_path, left=None, back=None, right=None, ...)`** — Runs the full pipeline and returns the output `.glb` path, `.meta.json` path, mesh stats, and timings.
- **`normalize(input_path, output_path=None, target_height=1.8)`** — Grounds pivot to bottom-center `(0, 0, 0)`, scales height to `target_height`, and applies default PBR factors.
- **`list_assets(output_dir="output/")`** — Lists all `.glb` files and whether `.meta.json` exists.
- **`model_info(glb_path)`** — Returns triangle count, vertex count, bounding box, watertightness, and `.meta.json` contents.

---

## 6. Inspecting & Previewing Outputs

### Interactive Three.js Preview
```bash
./lab view output/troll/troll_ml_opt.glb
```

### Blender Preview (with textures loaded)
```bash
./lab blender output/troll/troll_ml_opt.glb
```

### 4-Angle Preview Sheet (Headless Blender)
```bash
blender --background --python scripts/render_views.py -- output/character.glb preview.png
```
