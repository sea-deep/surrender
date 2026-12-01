"""
MCP server for the 3dAI local multi-view image-to-3D pipeline.

Exposes tools:
  status      — health check and device info
  generate    — 1-4 views (front, left, back, right) -> textured GLB + .meta.json
  list_assets — list generated GLBs in output/
  model_info  — mesh stats and metadata for a GLB file

Start: ./lab mcp
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x compatibility fallback
    from mcp.server.fastmcp import FastMCP as MCPServer

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

mcp = MCPServer("3dAI")


def _detect_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@mcp.tool()
def status() -> str:
    """Health check: returns pipeline readiness and compute device."""
    return json.dumps(
        {
            "status": "ok",
            "pipeline": "3dAI",
            "device": _detect_device(),
        },
        indent=2,
    )


@mcp.tool()
def generate(
    front: str,
    output_path: str,
    left: str | None = None,
    back: str | None = None,
    right: str | None = None,
    shape_steps: int = 5,
    octree_resolution: int = 192,
    decimate: int = 12000,
    texture_size: int = 1024,
    paint_mode: str = "hybrid",
    no_remove_bg: bool = False,
    no_texture: bool = False,
    target_height: float = 1.8,
    seed: int = 42,
) -> str:
    """Generate a game-ready UV-textured GLB and .meta.json from 1-4 reference images."""
    from hunyuan_mv_generate import generate as _generate

    result = _generate(
        front=front,
        output_path=output_path,
        back=back,
        left=left,
        right=right,
        shape_steps=shape_steps,
        octree_resolution=octree_resolution,
        target_faces=decimate,
        texture_size=texture_size,
        render_size=texture_size,
        paint_mode=paint_mode,
        no_remove_bg=no_remove_bg,
        no_texture=no_texture,
        target_height=target_height,
        seed=seed,
    )
    return json.dumps(result, indent=2)


@mcp.tool()
def normalize(
    input_path: str,
    output_path: str | None = None,
    target_height: float = 1.8,
) -> str:
    """Normalize a GLB to bottom-center (0,0,0) pivot, target height (m), and default PBR factors."""
    from normalize_glb import normalize_glb

    stats = normalize_glb(input_path, output_path=output_path, target_height=target_height)
    return json.dumps(stats, indent=2)


@mcp.tool()
def list_assets(output_dir: str = "output/") -> str:
    """List all generated GLB files in the output directory."""
    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    glbs = sorted(out_dir.rglob("*.glb")) if out_dir.exists() else []
    assets = []
    for g in glbs:
        stat = g.stat()
        assets.append(
            {
                "path": str(g),
                "size_kb": round(stat.st_size / 1024, 1),
                "modified": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stat.st_mtime)),
                "has_metadata": g.with_suffix(".meta.json").exists(),
            }
        )
    return json.dumps({"assets": assets, "count": len(assets)}, indent=2)


@mcp.tool()
def model_info(glb_path: str) -> str:
    """Return mesh statistics and metadata for a GLB file."""
    import trimesh

    path = Path(glb_path)
    mesh = trimesh.load(str(path), force="mesh")
    meta_file = path.with_suffix(".meta.json")
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    return json.dumps(
        {
            "path": str(path),
            "triangles": len(mesh.faces),
            "vertices": len(mesh.vertices),
            "file_size_bytes": path.stat().st_size,
            "bounds": mesh.bounds.tolist(),
            "is_watertight": bool(mesh.is_watertight),
            "metadata": meta,
        },
        indent=2,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
