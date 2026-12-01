"""
Normalize a generated GLB for direct game-engine import (Unreal, Unity, Godot, Three.js).

Run (headless): .venv-hunyuan/bin/python scripts/normalize_glb.py <input.glb> [--output out.glb] [--target-height 1.8]

Operations:
  1. Applies any scene-graph transforms directly to vertex coordinates.
  2. Grounds the mesh so min_y == 0.0 and centers X/Z at 0.0 (bottom-center pivot).
  3. Uniformly scales to --target-height (default 1.8m; 0 = preserve scale).
  4. Normalizes PBR material defaults (metallic=0.0, roughness=0.8) while preserving UVs and textures.
  5. Renames geometry cleanly instead of temporary filenames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def normalize_glb(
    input_path: str | Path,
    output_path: str | Path | None = None,
    target_height: float = 1.8,
    asset_name: str | None = None,
) -> dict[str, Any]:
    """Normalize a GLB in-place (or to output_path) and return geometry/material stats."""
    import numpy as np
    import trimesh

    in_path = Path(input_path)
    out_path = Path(output_path) if output_path else in_path
    name = asset_name or out_path.stem

    loaded = trimesh.load(str(in_path))
    if isinstance(loaded, trimesh.Scene):
        meshes = loaded.dump(concatenate=False)
    else:
        meshes = [loaded]

    if not meshes:
        raise ValueError(f"No mesh geometry found in {in_path}")

    # Compute combined bounds across all sub-meshes
    all_mins = np.min([m.bounds[0] for m in meshes], axis=0)
    all_maxs = np.max([m.bounds[1] for m in meshes], axis=0)
    center_xz = np.array(
        [(all_mins[0] + all_maxs[0]) * 0.5, all_mins[1], (all_mins[2] + all_maxs[2]) * 0.5],
        dtype=np.float64,
    )
    height = float(all_maxs[1] - all_mins[1])
    scale = (target_height / height) if (target_height > 0 and height > 1e-6) else 1.0

    has_uv = False
    has_texture = False
    texture_size: list[int] | None = None

    clean_scene = trimesh.Scene()
    for idx, mesh in enumerate(meshes):
        mesh.vertices = (mesh.vertices - center_xz) * scale
        mesh.fix_normals()

        visual = getattr(mesh, "visual", None)
        if visual is not None and getattr(visual, "uv", None) is not None:
            has_uv = True
            mat = getattr(visual, "material", None)
            if mat is not None:
                tex = getattr(mat, "baseColorTexture", None)
                if tex is not None:
                    has_texture = True
                    texture_size = list(tex.size)
                if hasattr(mat, "metallicFactor"):
                    mat.metallicFactor = 0.0
                if hasattr(mat, "roughnessFactor"):
                    mat.roughnessFactor = 0.8

        node_name = name if len(meshes) == 1 else f"{name}_{idx}"
        clean_scene.add_geometry(mesh, node_name=node_name, geom_name=node_name)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_scene.export(str(out_path))

    # Re-compute final bounds
    final_bounds = clean_scene.bounds.tolist()
    total_tris = int(sum(len(m.faces) for m in meshes))
    total_verts = int(sum(len(m.vertices) for m in meshes))

    return {
        "glb_path": str(out_path),
        "pivot": "bottom-center",
        "up_axis": "+Y",
        "forward_axis": "+Z",
        "target_height_m": target_height,
        "bounds": final_bounds,
        "triangles": total_tris,
        "vertices": total_verts,
        "has_uv": has_uv,
        "has_texture": has_texture,
        "texture_size": texture_size,
        "file_size_bytes": out_path.stat().st_size,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Normalize a GLB for game-engine import")
    p.add_argument("input", help="Input GLB path")
    p.add_argument("--output", default=None, help="Output GLB path (defaults to in-place)")
    p.add_argument("--target-height", type=float, default=1.8, help="Target height in meters (0=skip). Default: 1.8")
    args = p.parse_args()

    stats = normalize_glb(args.input, args.output, target_height=args.target_height)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
