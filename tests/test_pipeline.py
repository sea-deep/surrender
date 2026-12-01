"""Tests for the 3dAI / surrender pipeline and MCP server."""

import asyncio
import inspect
import json
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def test_has_transparency():
    from hunyuan_mv_generate import _has_transparency

    opaque = Image.new("RGBA", (64, 64), (255, 200, 0, 255))
    assert _has_transparency(opaque) is False

    transparent = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    assert _has_transparency(transparent) is True


def test_sharpen_pil_texture():
    from sharpen_texture import sharpen_pil_texture

    img = Image.new("RGB", (64, 64), (110, 140, 70))
    out = sharpen_pil_texture(img, scale=1, sharpen_amount=0.4)
    assert out.size == (64, 64)
    assert out.mode == "RGB"


def test_normalize_glb(tmp_path):
    import trimesh
    from normalize_glb import normalize_glb

    mesh = trimesh.creation.box(extents=[2.0, 4.0, 2.0])
    mesh.apply_translation([5.0, 10.0, -3.0])
    in_glb = tmp_path / "raw.glb"
    out_glb = tmp_path / "norm.glb"
    mesh.export(str(in_glb))

    stats = normalize_glb(in_glb, out_glb, target_height=1.8)
    assert stats["pivot"] == "bottom-center"
    assert abs(stats["bounds"][0][1] - 0.0) < 1e-4
    assert abs(stats["bounds"][1][1] - 1.8) < 1e-4
    assert abs((stats["bounds"][0][0] + stats["bounds"][1][0]) * 0.5) < 1e-4
    assert abs((stats["bounds"][0][2] + stats["bounds"][1][2]) * 0.5) < 1e-4
    assert stats["triangles"] == len(mesh.faces)


def test_mcp_list_tools():
    from image_to_3dlab.mcp_server import mcp

    tools = asyncio.run(mcp.list_tools())
    names = {t.name for t in tools}
    assert names == {"status", "generate", "normalize", "list_assets", "model_info"}


def test_mcp_defaults_match_cli():
    from hunyuan_mv_generate import generate as cli_generate

    from image_to_3dlab.mcp_server import generate as mcp_generate

    cli_sig = inspect.signature(cli_generate)
    mcp_sig = inspect.signature(mcp_generate)
    assert mcp_sig.parameters["decimate"].default == cli_sig.parameters["target_faces"].default
    assert mcp_sig.parameters["paint_mode"].default == cli_sig.parameters["paint_mode"].default


def _extract_tool_json(res):
    if hasattr(res, "content"):
        return json.loads(res.content[0].text)
    if isinstance(res, tuple):
        res = res[0]
    if isinstance(res, list):
        return json.loads(res[0].text)
    raise AssertionError(f"Unexpected MCP call_tool result: {type(res)!r}")


def test_mcp_status_and_asset_tools(tmp_path):
    import trimesh

    from image_to_3dlab.mcp_server import mcp

    res = asyncio.run(mcp.call_tool("status", {}))
    data = _extract_tool_json(res)
    assert data["status"] == "ok"
    assert data["pipeline"] == "3dAI"
    assert data["device"] in {"mps", "cuda", "cpu"}

    glb = tmp_path / "box.glb"
    trimesh.creation.box(extents=[1.0, 2.0, 1.0]).export(str(glb))

    norm_res = asyncio.run(mcp.call_tool("normalize", {"input_path": str(glb), "target_height": 1.8}))
    norm_data = _extract_tool_json(norm_res)
    assert abs(norm_data["bounds"][1][1] - 1.8) < 1e-4

    list_res = asyncio.run(mcp.call_tool("list_assets", {"output_dir": str(tmp_path)}))
    list_data = _extract_tool_json(list_res)
    assert list_data["count"] == 1

    info_res = asyncio.run(mcp.call_tool("model_info", {"glb_path": str(glb)}))
    info_data = _extract_tool_json(info_res)
    assert info_data["triangles"] == 12
