# Scripts

| Script | Mode | Purpose |
|---|---|---|
| `hunyuan_mv_generate.py` | headless | Generate a 1–4 view UV-textured, game-normalized GLB + `.meta.json` sidecar. |
| `normalize_glb.py` | headless / internal | Ground pivot to bottom-center `(0, 0, 0)`, scale to target height, fix normals & PBR defaults. |
| `sharpen_texture.py` | headless / internal | Upscale/denoise/sharpen GLB UV textures using edge-preserving bilateral + unsharp masking. |
| `render_views.py` | headless | Render a GLB from Front, 3/4, Side, and Back views using headless Blender. |
