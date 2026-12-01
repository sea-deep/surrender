"""
Generate a UV-textured, game-ready GLB from 1-4 views using Hunyuan3D-2mv Turbo + Paint-MLX.

Run (headless): .venv-hunyuan/bin/python scripts/hunyuan_mv_generate.py --front front.png --output out.glb [options]

Requires the isolated Python 3.14 environment (.venv-hunyuan) with MLX and mtldiffrast.
Sequential execution unloads the 4.93 GB shape model before loading the ~10.3 GB paint
pipeline so the full workflow fits within 16 GB unified memory on Apple Silicon.

Provenance JSON (including Tencent Hunyuan 3D 2.0 Community License notice) is written
beside every GLB automatically.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).parent.parent
HY3D_MLX_DIR = REPO_ROOT / "vendor" / "hunyuan3d-mlx"
if str(HY3D_MLX_DIR) not in sys.path:
    sys.path.insert(0, str(HY3D_MLX_DIR))

SHAPE_REPO = "tencent/Hunyuan3D-2mv"
SHAPE_SUBFOLDER = "hunyuan3d-dit-v2-mv-turbo"
PAINT_REPO = "tencent/Hunyuan3D-2"
PAINT_SUBFOLDER = "hunyuan3d-paint-v2-0-turbo"


def _has_transparency(img: Any) -> bool:
    import numpy as np

    arr = np.array(img.convert("RGBA"))
    transparent = (arr[:, :, 3] < 250).sum()
    return bool(transparent / (arr.shape[0] * arr.shape[1]) > 0.02)


def _prepare_views(
    views: dict[str, str],
    no_remove_bg: bool = False,
    input_size: int = 512,
) -> dict[str, Any]:
    """Load, optionally background-remove (using Apache-2.0 u2net), and resize views."""
    from PIL import Image

    rembg_session = None
    prepared: dict[str, Any] = {}
    for tag, path_str in views.items():
        if not path_str:
            continue
        img = Image.open(path_str)
        if not no_remove_bg and not (img.mode == "RGBA" and _has_transparency(img)):
            if rembg_session is None:
                import rembg

                rembg_session = rembg.new_session("u2net")
            import rembg as _rembg

            img = _rembg.remove(img.convert("RGB"), session=rembg_session)
        else:
            img = img.convert("RGBA")

        if max(img.size) != input_size:
            img.thumbnail((input_size, input_size), Image.Resampling.LANCZOS)
        prepared[tag] = img
    return prepared


def _decimate_mesh(mesh: Any, target_faces: int) -> Any:
    """Decimate raw marching-cubes mesh before UV unwrapping so UVs/textures bake cleanly."""
    if target_faces <= 0 or len(mesh.faces) <= target_faces:
        return mesh
    mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
    return mesh


def _project_multiview_texture(
    mesh: Any,
    views: dict[str, Any],
    texture_size: int = 1024,
    render_size: int = 1024,
    device: str = "mps",
    base_texture: Any = None,
    wrap_uv: bool = True,
) -> Any:
    """Project clean reference views directly onto UV-unwrapped mesh via mtldiffrast.

    When ``base_texture`` (e.g., from MLX diffusion) is provided, reference-facing
    pixels with high camera cosine weight overwrite the base texture while grazing,
    top/bottom, and unseen regions keep the 3D-consistent diffusion fill.
    """
    import numpy as np
    import torch
    from hy3dgen.texgen.differentiable_renderer.camera_utils import (
        get_mv_matrix,
        transform_pos,
    )
    from hy3dgen.texgen.differentiable_renderer.mesh_render import MeshRender
    from hy3dgen.texgen.utils.uv_warp_utils import mesh_uv_wrap
    from PIL import Image, ImageFilter

    # Mesh is rotated 180 deg around Y before Stage 3 so front aligns with azim=0
    view_azim = {"front": 0, "left": 90, "back": 180, "right": 270}
    if wrap_uv:
        mesh = mesh_uv_wrap(mesh)
    render = MeshRender(
        default_resolution=render_size,
        texture_size=texture_size,
        device=device,
        raster_mode="auto",
    )
    if base_texture is not None:
        render.bake_unreliable_kernel_size = 0
    render.load_mesh(mesh)

    textures, cos_maps = [], []
    for tag, rgba in views.items():
        if tag not in view_azim:
            continue
        # In hybrid mode, diffusion already generates smooth curved cheek/side surfaces from
        # front+PoseRoPE; projecting flat orthographic side silhouettes misaligns hair onto cheeks.
        if base_texture is not None and tag in ("left", "right"):
            continue
        azim = view_azim[tag]
        # Render exact 3D silhouette bbox for this camera to align 2D reference pixel-for-pixel
        r_mv = get_mv_matrix(elev=0, azim=azim, camera_distance=render.camera_distance)
        pos_clip = transform_pos(render.camera_proj_mat, transform_pos(r_mv, render.vtx_pos, keepdim=True))
        rast_out, _ = render.raster_rasterize(pos_clip, render.pos_idx, resolution=(render_size, render_size))
        sil = (rast_out[0, ..., -1] > 0).cpu().numpy()
        ys, xs = np.where(sil)
        if ys.size == 0 or xs.size == 0:
            continue
        rx0, ry0, rx1, ry1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

        arr = np.array(rgba.convert("RGBA"))
        alpha_mask = arr[:, :, 3] > 200
        if not alpha_mask.any() or alpha_mask.all():
            # Opaque RGB fallback: segment away uniform corner background
            bg = arr[0, 0, :3].astype(np.int16)
            alpha_mask = np.abs(arr[:, :, :3].astype(np.int16) - bg).max(axis=-1) > 18
        iy, ix = np.where(alpha_mask)
        if iy.size == 0 or ix.size == 0:
            crop_rgb = np.array(rgba.convert("RGB"))
            crop_fg = np.ones(crop_rgb.shape[:2], dtype=bool)
        else:
            x0_c, y0_c, x1_c, y1_c = int(ix.min()), int(iy.min()), int(ix.max()) + 1, int(iy.max()) + 1
            crop_rgb = np.array(rgba.convert("RGB"))[y0_c:y1_c, x0_c:x1_c]
            crop_fg = alpha_mask[y0_c:y1_c, x0_c:x1_c]

        # Erode 2px inward and Voronoi-fill exterior so grey background / alpha fringe
        # can never bleed onto 3D silhouette edges (e.g. cheeks, ears, arms).
        from scipy.ndimage import binary_erosion, distance_transform_edt

        fg_eroded = binary_erosion(crop_fg, iterations=2)
        if not fg_eroded.any():
            fg_eroded = crop_fg
        _, (nn_y, nn_x) = distance_transform_edt(~fg_eroded, return_indices=True)
        crop_filled = crop_rgb[nn_y, nn_x]

        fg_rgb = crop_rgb[fg_eroded]
        bg_fill = tuple(int(c) for c in np.median(fg_rgb, axis=0))
        canvas = Image.new("RGB", (render_size, render_size), bg_fill)
        resized = Image.fromarray(crop_filled).resize((max(1, rx1 - rx0), max(1, ry1 - ry0)), Image.Resampling.LANCZOS)
        canvas.paste(resized, (rx0, ry0))

        tex, cos_map, _ = render.back_project(canvas, elev=0, azim=azim)
        if base_texture is not None:
            # Restrict projection cleanly inside the eroded 2D silhouette & smooth facing normals
            sil_pil = Image.fromarray((sil * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5))
            if (np.array(sil_pil) > 128).any():
                cos_map = cos_map * (cos_map > 0.25).float()
        textures.append(tex)
        cos_maps.append(cos_map ** 6)

    if not textures:
        return mesh

    # Accumulate continuous float trust weights (fast_bake_texture returns a boolean mask).
    texture_merge = torch.zeros_like(textures[0])
    trust_map = torch.zeros_like(cos_maps[0])
    for tex_i, cos_i in zip(textures, cos_maps):
        texture_merge += tex_i * cos_i
        trust_map += cos_i
    merged = texture_merge / torch.clamp(trust_map, min=1e-8)

    if base_texture is not None:
        base_img = base_texture.resize((texture_size, texture_size), Image.Resampling.LANCZOS).convert("RGB")
        base_t = torch.from_numpy(np.array(base_img) / 255.0).float().to(merged.device)
        # Smooth continuous-cosine feathering between Voronoi-clean MV views and diffusion base
        alpha = torch.clamp((trust_map - 0.08) / 0.25, 0.0, 1.0)
        blended = merged * alpha + base_t * (1.0 - alpha)
        render.set_texture(blended)
        return render.save_mesh()

    mask_np = ((trust_map > 1e-8).squeeze(-1).cpu().numpy() * 255).astype(np.uint8)
    tex_np = render.uv_inpaint(merged, mask_np)
    tex_t = torch.tensor(tex_np / 255.0, dtype=torch.float32, device=render.device)
    render.set_texture(tex_t)
    return render.save_mesh()


def generate(
    front: str,
    output_path: str,
    back: str | None = None,
    left: str | None = None,
    right: str | None = None,
    shape_steps: int = 5,
    octree_resolution: int = 192,
    num_chunks: int = 20000,
    target_faces: int = 12000,
    texture_size: int = 1024,
    render_size: int = 1024,
    input_size: int = 512,
    no_remove_bg: bool = False,
    no_texture: bool = False,
    paint_mode: str = "hybrid",
    target_height: float = 1.8,
    seed: int = 42,
    _shape_pipeline: Any = None,
) -> dict[str, Any]:
    """Run Hunyuan3D-2mv Turbo shape (+ optional MLX UV paint) and export GLB."""
    import torch
    from hy3dgen.shapegen import (
        DegenerateFaceRemover,
        FaceReducer,
        FloaterRemover,
        Hunyuan3DDiTFlowMatchingPipeline,
    )

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    raw_views = {"front": front}
    if left:
        raw_views["left"] = left
    if back:
        raw_views["back"] = back
    if right:
        raw_views["right"] = right

    t_total_start = time.time()
    views = _prepare_views(raw_views, no_remove_bg=no_remove_bg, input_size=input_size)
    # MVImageProcessorV2 always expects a dict (e.g. {"front": img}), even for 1 view
    image_input: Any = views
    view_names = list(views.keys())
    print(f"[hunyuan-mv] device={device} views={view_names} steps={shape_steps} octree={octree_resolution}")

    # --- Stage 1: Shape generation (MPS) ---
    t_load_shape = 0.0
    if _shape_pipeline is None:
        t0 = time.time()
        pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            SHAPE_REPO,
            subfolder=SHAPE_SUBFOLDER,
            device=device,
            variant="fp16",
            use_safetensors=True,
            skip_vae=True,
        )
        pipeline.enable_flashvdm()
        if hasattr(pipeline, "vae") and pipeline.vae is not None:
            pipeline.vae.to(dtype=torch.float16)
        t_load_shape = time.time() - t0
        print(f"[hunyuan-mv] shape model loaded in {t_load_shape:.1f}s")
    else:
        pipeline = _shape_pipeline

    t_shape_start = time.time()
    gen = torch.manual_seed(seed)
    mesh = pipeline(
        image=image_input,
        num_inference_steps=shape_steps,
        octree_resolution=octree_resolution,
        num_chunks=num_chunks,
        generator=gen,
        output_type="trimesh",
    )[0]
    t_shape = time.time() - t_shape_start
    print(f"[hunyuan-mv] shape generated in {t_shape:.1f}s ({len(mesh.faces)} raw tris)")

    # Free shape model before loading paint pipeline (critical for 16 GB RAM)
    if _shape_pipeline is None:
        del pipeline
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

    # --- Stage 2: Topology cleanup & pre-UV decimation ---
    t_opt_start = time.time()
    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    if target_faces > 0 and len(mesh.faces) > target_faces:
        mesh = FaceReducer()(mesh, max_facenum=target_faces)
    mesh.fix_normals()
    t_opt = time.time() - t_opt_start
    print(f"[hunyuan-mv] optimised mesh to {len(mesh.faces)} tris in {t_opt:.1f}s")

    # --- Stage 3: UV Paint (Diffusion, Hybrid, or Direct MV Projection) ---
    t_paint = 0.0
    t_load_paint = 0.0
    textured = False
    if not no_texture:
        # Hunyuan3D-2mv exports front facing azim=180 in MeshRender (+Z in glTF);
        # rotate 180 deg around Y for painting so front aligns with azim=0, then restore after Stage 3.
        mesh.vertices[:, [0, 2]] = -mesh.vertices[:, [0, 2]]
        mesh.fix_normals()
        if paint_mode == "project":
            t_p = time.time()
            mesh = _project_multiview_texture(
                mesh,
                views,
                texture_size=texture_size,
                render_size=render_size,
                device=device,
            )
            t_paint = time.time() - t_p
            textured = True
            print(f"[hunyuan-mv] direct MV texture baked ({texture_size}px) in {t_paint:.1f}s")
        else:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline

            if paint_mode == "hybrid":
                os.environ.setdefault("HY3D_SKIP_ESRGAN", "1")

            t_lp = time.time()
            painter = Hunyuan3DPaintPipeline.from_pretrained(
                PAINT_REPO,
                subfolder=PAINT_SUBFOLDER,
                diffusion_backend="mlx",
            )
            painter.config.render_size = render_size
            painter.config.texture_size = texture_size
            painter.render.set_default_render_resolution(render_size)
            painter.render.set_default_texture_resolution(texture_size)

            mv_model = painter.models.get("multiview_model")
            if mv_model is not None and hasattr(mv_model, "pipeline"):
                mv_pipe = mv_model.pipeline
                if hasattr(mv_pipe, "enable_vae_slicing"):
                    mv_pipe.enable_vae_slicing()
                if hasattr(mv_pipe, "enable_attention_slicing"):
                    mv_pipe.enable_attention_slicing()
                inner_unet = getattr(mv_pipe.unet, "unet", mv_pipe.unet)
                for attr in ("down_blocks", "mid_block", "up_blocks", "conv_in", "conv_out", "conv_norm_out"):
                    if hasattr(inner_unet, attr):
                        delattr(inner_unet, attr)
                gc.collect()
                if device == "mps":
                    torch.mps.empty_cache()

            t_load_paint = time.time() - t_lp
            print(f"[hunyuan-mv] paint-mlx loaded in {t_load_paint:.1f}s")

            t_p = time.time()
            # Pass single front view to diffusion (camera_info_ref=[[0]] expects 1 front ref)
            paint_input = views["front"]
            mesh = painter(mesh, paint_input)

            mat = getattr(getattr(mesh, "visual", None), "material", None)
            base_tex = (
                (getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None))
                if mat is not None
                else None
            )
            if paint_mode == "hybrid" and base_tex is not None:
                mesh = _project_multiview_texture(
                    mesh,
                    views,
                    texture_size=texture_size,
                    render_size=render_size,
                    device=device,
                    base_texture=base_tex,
                    wrap_uv=False,
                )
            elif base_tex is not None:
                from sharpen_texture import sharpen_pil_texture

                sharpened = sharpen_pil_texture(base_tex, scale=1, sharpen_amount=0.4)
                if getattr(mat, "baseColorTexture", None) is not None:
                    mat.baseColorTexture = sharpened
                else:
                    mat.image = sharpened
            t_paint = time.time() - t_p
            textured = True
            print(f"[hunyuan-mv] texture ({paint_mode}) baked in {t_paint:.1f}s")

            del painter
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()

        # Restore +Z forward orientation for glTF / game engines
        mesh.vertices[:, [0, 2]] = -mesh.vertices[:, [0, 2]]
        mesh.fix_normals()

    # --- Stage 4: Game-Ready Normalization & Metadata ---
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out))

    from normalize_glb import normalize_glb

    norm_stats = normalize_glb(out, target_height=target_height)
    file_size = norm_stats["file_size_bytes"]
    total_elapsed = time.time() - t_total_start
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)

    meta = {
        "pipeline": "3dAI (Hunyuan3D-2mv Turbo + Paint-MLX)",
        "inputs": {k: str(Path(v).resolve()) for k, v in raw_views.items()},
        "output": str(out.resolve()),
        "parameters": {
            "shape_steps": shape_steps,
            "octree_resolution": octree_resolution,
            "target_faces": target_faces,
            "target_height_m": target_height,
            "texture_size": texture_size if textured else 0,
            "seed": seed,
        },
        "normalization": {
            "pivot": norm_stats["pivot"],
            "up_axis": norm_stats["up_axis"],
            "forward_axis": norm_stats["forward_axis"],
            "bounds": norm_stats["bounds"],
            "has_uv": norm_stats["has_uv"],
            "has_texture": norm_stats["has_texture"],
        },
        "device": device,
        "timings_s": {
            "load_shape": round(t_load_shape, 2),
            "shape": round(t_shape, 2),
            "optimise": round(t_opt, 2),
            "load_paint": round(t_load_paint, 2),
            "paint": round(t_paint, 2),
            "total": round(total_elapsed, 2),
        },
        "peak_rss_mb": round(peak_rss_mb, 1),
        "triangles": norm_stats["triangles"],
        "vertices": norm_stats["vertices"],
        "file_size_bytes": file_size,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_path = out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))

    result = {
        "glb_path": str(out),
        "metadata_path": str(meta_path),
        "elapsed_s": round(total_elapsed, 2),
        "timings_s": meta["timings_s"],
        "peak_rss_mb": meta["peak_rss_mb"],
        "triangles": norm_stats["triangles"],
        "vertices": norm_stats["vertices"],
        "file_size_bytes": file_size,
        "textured": textured,
        "texture_size": texture_size if textured else 0,
        "device": device,
        "views_used": view_names,
    }
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Hunyuan3D-2mv Turbo + Paint-MLX generator")
    p.add_argument("--front", required=True, help="Front view image path")
    p.add_argument("--back", default=None, help="Back view image path")
    p.add_argument("--left", default=None, help="Left view image path")
    p.add_argument("--right", default=None, help="Right view image path")
    p.add_argument("--output", required=True, help="Output GLB path")
    p.add_argument("--shape-steps", type=int, default=5)
    p.add_argument("--octree-resolution", type=int, default=192)
    p.add_argument("--num-chunks", type=int, default=20000)
    p.add_argument("--decimate", type=int, default=12000, help="Target triangle count (0=skip). Default: 12000")
    p.add_argument("--texture-size", type=int, default=1024)
    p.add_argument("--render-size", type=int, default=1024)
    p.add_argument("--input-size", type=int, default=512)
    p.add_argument("--paint-mode", choices=["hybrid", "diffusion", "project"], default="hybrid")
    p.add_argument("--no-remove-bg", action="store_true")
    p.add_argument("--no-texture", action="store_true")
    p.add_argument("--target-height", type=float, default=1.8, help="Normalized height in meters (0=skip). Default: 1.8")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    generate(
        front=args.front,
        output_path=args.output,
        back=args.back,
        left=args.left,
        right=args.right,
        shape_steps=args.shape_steps,
        octree_resolution=args.octree_resolution,
        num_chunks=args.num_chunks,
        target_faces=args.decimate,
        texture_size=args.texture_size,
        render_size=args.render_size,
        input_size=args.input_size,
        no_remove_bg=args.no_remove_bg,
        no_texture=args.no_texture,
        paint_mode=args.paint_mode,
        target_height=args.target_height,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
