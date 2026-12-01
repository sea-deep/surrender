# Third-Party Notices & Licenses

This repository includes and integrates third-party open-source software and model weights under their respective licenses:

1. **Hunyuan3D-2 (`vendor/hunyuan3d-mlx/hy3dgen/`) & Pretrained Weights**
   - Copyright (c) Tencent.
   - Licensed under the **TENCENT HUNYUAN3D 2.0 COMMUNITY LICENSE AGREEMENT / TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT** (headers preserved in source files under `vendor/hunyuan3d-mlx/hy3dgen/`).
   - Model repositories used at runtime:
     - `tencent/Hunyuan3D-2mv` (`hunyuan3d-dit-v2-mv-turbo`)
     - `tencent/Hunyuan3D-2` (`hunyuan3d-vae-v2-0-turbo`, `hunyuan3d-paint-v2-0-turbo`)

2. **Hunyuan3D-MLX (`vendor/hunyuan3d-mlx/`)**
   - Apple Silicon (`MPS` + `MLX`) inference and Metal differentiable rasterizer (`mtldiffrast`, `mtlbvh`, `mtlmesh`, `mtlgemm`) port by `zimengxiong`.
   - Model weights: `zimengxiong/Hunyuan3D-2.0-Paint-MLX`.

3. **image-to-3dlab**
   - Original CLI, MCP server, and Three.js viewer scaffold (`MIT License`).

4. **Upstream Libraries**
   - `xatlas` (MIT), `Real-ESRGAN` (`RealESRGAN_x4plus_anime_6B`, BSD-3-Clause), `rembg` / `u2net` (MIT / Apache-2.0), `Three.js` (MIT), `trimesh` (MIT).
