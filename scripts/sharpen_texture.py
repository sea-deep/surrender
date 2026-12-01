"""
Sharpen and clean blurry diffusion-baked GLB textures for crisp low-poly game assets.

Run (headless): .venv-hunyuan/bin/python scripts/sharpen_texture.py <input.glb> [--output out.glb] [--scale 2]

Algorithm:
  1. Upscale baseColorTexture (default 2x: 512 -> 1024) with Lanczos.
  2. Apply edge-preserving bilateral filtering to remove diffusion mottling inside flat regions
     while keeping material boundaries (straps, belts, eyes, wraps) crisp.
  3. Apply multi-scale unsharp masking to sharpen stripes, buckles, and silhouette seams.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def sharpen_pil_texture(
    img: Any,
    scale: int = 2,
    bilateral_d: int = 7,
    sigma_color: float = 28.0,
    sigma_space: float = 28.0,
    sharpen_amount: float = 1.15,
    sharpen_radius: float = 1.4,
) -> Any:
    """Upscale, denoise flat regions, and sharpen edges on a PIL RGB/RGBA texture."""
    import cv2
    import numpy as np
    from PIL import Image

    mode = img.mode
    has_alpha = mode == "RGBA"
    rgba = img.convert("RGBA") if has_alpha else img.convert("RGB")
    arr = np.array(rgba)

    if has_alpha:
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3]
    else:
        rgb = arr
        alpha = None

    if scale > 1:
        new_w, new_h = rgb.shape[1] * scale, rgb.shape[0] * scale
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        if alpha is not None:
            alpha = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # 1. Edge-preserving bilateral filter (cleans diffusion blotches while keeping edges)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    smooth = cv2.bilateralFilter(bgr, d=bilateral_d, sigmaColor=sigma_color, sigmaSpace=sigma_space)

    # 2. Unsharp mask on luminance/RGB for crisp stripes, buckles, and eyes
    blur = cv2.GaussianBlur(smooth, (0, 0), sigmaX=sharpen_radius)
    sharp_bgr = cv2.addWeighted(smooth, 1.0 + sharpen_amount, blur, -sharpen_amount, 0)
    sharp_rgb = np.clip(cv2.cvtColor(sharp_bgr, cv2.COLOR_BGR2RGB), 0, 255).astype(np.uint8)

    if alpha is not None:
        out = np.dstack([sharp_rgb, alpha])
        return Image.fromarray(out, mode="RGBA")
    return Image.fromarray(sharp_rgb, mode="RGB")


def sharpen_glb_texture(
    input_path: str | Path,
    output_path: str | Path | None = None,
    scale: int = 2,
) -> dict[str, Any]:
    """Sharpen all baseColorTextures inside a GLB and export."""
    import trimesh

    in_path = Path(input_path)
    out_path = Path(output_path) if output_path else in_path

    scene = trimesh.load(str(in_path))
    geoms = scene.geometry.values() if isinstance(scene, trimesh.Scene) else [scene]

    before_size = None
    after_size = None
    for g in geoms:
        mat = getattr(getattr(g, "visual", None), "material", None)
        tex = getattr(mat, "baseColorTexture", None)
        if tex is not None:
            before_size = list(tex.size)
            mat.baseColorTexture = sharpen_pil_texture(tex, scale=scale)
            after_size = list(mat.baseColorTexture.size)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(out_path))
    return {
        "glb_path": str(out_path),
        "before_size": before_size,
        "after_size": after_size,
        "file_size_bytes": out_path.stat().st_size,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Sharpen blurry UV textures inside a GLB")
    p.add_argument("input", help="Input GLB path")
    p.add_argument("--output", default=None, help="Output GLB path (defaults to in-place)")
    p.add_argument("--scale", type=int, default=2, help="Upscale factor (1 or 2). Default: 2")
    args = p.parse_args()

    res = sharpen_glb_texture(args.input, args.output, scale=args.scale)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
