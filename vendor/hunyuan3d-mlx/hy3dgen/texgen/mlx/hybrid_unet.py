"""Hybrid UNet wrapper: PyTorch interface, MLX computation.

Replaces the PyTorch UNet forward pass with a wrapper that:
1) Converts PyTorch tensors -> numpy -> MLX arrays
2) Runs MLX UNet forward pass
3) Converts MLX output -> numpy -> PyTorch tensors

Supports two paint profiles:
- paint-2.0      (legacy non-PBR path used by this repo's local runtime)
- paint-pbr-2.1  (PBR profile, compatible with paintpbr checkpoints)
"""

import os
import time
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

from .unet import HunyuanUNet2p5D


PROFILE_PAINT_20 = "paint-2.0"
PROFILE_PAINT_PBR_21 = "paint-pbr-2.1"


def _infer_profile(model_path: str, profile: Optional[str] = None) -> str:
    if profile in {PROFILE_PAINT_20, PROFILE_PAINT_PBR_21}:
        return profile
    model_name = os.path.basename(model_path).lower()
    if "paintpbr" in model_name or "v2-1" in model_name:
        return PROFILE_PAINT_PBR_21
    return PROFILE_PAINT_20


def _resolve_weights_path(model_path: str, weights_path: Optional[str], profile: str) -> str:
    if weights_path:
        return weights_path

    parent = os.path.dirname(model_path)
    if profile == PROFILE_PAINT_20:
        candidates = [
            os.path.join(parent, "hunyuan3d-2.0-mlx"),
            os.path.join(model_path, "mlx_weights"),
        ]
    else:
        candidates = [
            os.path.join(parent, "hunyuan3d-2.1-mlx"),
            os.path.join(model_path, "mlx_weights"),
        ]

    for c in candidates:
        if os.path.isdir(c):
            return c
    return candidates[0]


class HybridMLXUNet:
    """Wraps MLX UNet to match PyTorch UNet2p5DConditionModel interface."""

    def __init__(self, model_path: str, weights_path: Optional[str] = None, profile: Optional[str] = None):
        """Load MLX UNet from converted weights.

        Args:
            model_path: Paint model directory (contains unet/)
            weights_path: Directory containing unet.npz
            profile: paint-2.0 or paint-pbr-2.1 (auto if None)
        """
        self.profile = _infer_profile(model_path, profile)
        weights_path = _resolve_weights_path(model_path, weights_path, self.profile)

        quant_bits = int(os.environ.get("HY3D_MLX_QUANTIZE", "8"))
        cache_dir = os.path.expanduser("~/.cache/hy3dgen/mlx_fast")
        cache_tag = os.path.basename(os.path.normpath(weights_path)).replace(".", "_")
        suffix = f"q{quant_bits}" if quant_bits in (4, 8) else "fp16"
        fast_st = os.path.join(cache_dir, f"{self.profile}_{cache_tag}_{suffix}.safetensors")
        fast_fp16 = os.path.join(cache_dir, f"{self.profile}_{cache_tag}_fp16.safetensors")

        unet_npz = os.path.join(weights_path, "unet.npz")
        if not os.path.exists(fast_st) and not os.path.exists(fast_fp16) and not os.path.exists(unet_npz):
            raise FileNotFoundError(
                f"[MLX] Converted MLX UNet weights not found: {unet_npz}\n"
                f"Convert local weights with: python -m hy3dgen.texgen.mlx.convert_weights "
                f"--model-path {model_path} --profile {self.profile}"
            )

        if self.profile == PROFILE_PAINT_20:
            # Legacy runtime path in this repo (single material, no DINO/MDA).
            self.mlx_unet = HunyuanUNet2p5D(
                pbr_settings=["albedo"],
                cross_attention_dim=1024,
                out_channels=4,
                block_out_channels=(320, 640, 1280, 1280),
                layers_per_block=(2, 2, 2, 2),
                transformer_layers_per_block=(1, 1, 1, 1),
                num_attention_heads=(5, 10, 20, 20),
                norm_num_groups=32,
                use_mda=False,
                use_dino=False,
                use_camera_embedding=True,
            )
        else:
            self.mlx_unet = HunyuanUNet2p5D(
                pbr_settings=["albedo", "mr"],
                cross_attention_dim=1024,
                out_channels=4,
                block_out_channels=(320, 640, 1280, 1280),
                layers_per_block=(2, 2, 2, 2),
                transformer_layers_per_block=(1, 1, 1, 1),
                num_attention_heads=(5, 10, 20, 20),
                norm_num_groups=32,
                use_mda=True,
                use_dino=True,
                use_camera_embedding=False,
            )

        t0 = time.time()

        if os.path.exists(fast_st):
            print(f"[MLX] Loading cached {suffix} safetensors from {fast_st} ...")
            if quant_bits in (4, 8):
                nn.quantize(self.mlx_unet, group_size=64, bits=quant_bits)
            weights_map = mx.load(fast_st)
            self.learned_text_clip_albedo = (
                torch.from_numpy(np.array(weights_map["learned_text_clip_albedo"]).astype(np.float16))
                if "learned_text_clip_albedo" in weights_map
                else None
            )
            self.mlx_unet.load_weights(list(weights_map.items()))
            mx.eval(self.mlx_unet.parameters())
            print(f"[MLX] Loaded {len(weights_map)} cached {suffix} tensors in {time.time() - t0:.2f}s")
            del weights_map
        else:
            if os.path.exists(fast_fp16):
                print(f"[MLX] Loading cached fp16 safetensors from {fast_fp16} ...")
                weights_map = mx.load(fast_fp16)
                self.learned_text_clip_albedo = (
                    torch.from_numpy(np.array(weights_map["learned_text_clip_albedo"]).astype(np.float16))
                    if "learned_text_clip_albedo" in weights_map
                    else None
                )
                self.mlx_unet.load_weights(list(weights_map.items()))
                del weights_map
            else:
                print(f"[MLX] Loading UNet weights ({self.profile}, float16) from {weights_path} ...")
                raw = dict(np.load(unet_npz, allow_pickle=True))
                self.learned_text_clip_albedo = (
                    torch.from_numpy(raw["learned_text_clip_albedo"].astype(np.float16))
                    if "learned_text_clip_albedo" in raw
                    else None
                )
                self.mlx_unet.load_weights([(k, mx.array(v, dtype=mx.float16)) for k, v in raw.items()])
                del raw
            mx.eval(self.mlx_unet.parameters())
            if quant_bits in (4, 8):
                nn.quantize(self.mlx_unet, group_size=64, bits=quant_bits)
                mx.eval(self.mlx_unet.parameters())
            print(f"[MLX] Prepared {suffix} UNet in {time.time() - t0:.1f}s")
            try:
                from mlx.utils import tree_flatten

                os.makedirs(cache_dir, exist_ok=True)
                flat_params = dict(tree_flatten(self.mlx_unet.parameters()))
                mx.save_safetensors(fast_st, flat_params)
                print(f"[MLX] Saved fast {suffix} cache to {fast_st}")
            except Exception as e:
                print(f"[MLX] Could not save {suffix} cache: {e}")

        self._cache = {}
        self._call_count = 0

    @staticmethod
    def _to_np(v):
        if v is None:
            return None
        if isinstance(v, torch.Tensor):
            return v.detach().cpu().float().numpy()
        return v

    @staticmethod
    def _scale_to_mlx(v):
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, torch.Tensor):
            if v.numel() == 1:
                return float(v.item())
            return mx.array(v.detach().cpu().float().numpy())
        return float(v)

    def forward(
        self,
        sample,
        timestep,
        encoder_hidden_states,
        *args,
        return_dict=False,
        **kwargs,
    ):
        """Drop-in replacement for UNet2p5DConditionModel.forward()."""
        self._call_count += 1
        device = sample.device
        dtype = sample.dtype

        # Extract kwargs that the MLX UNet needs
        embeds_normal = kwargs.get("embeds_normal", kwargs.get("normal_imgs"))
        embeds_position = kwargs.get("embeds_position", kwargs.get("position_imgs"))
        ref_latents = kwargs.get("ref_latents")
        dino_hidden_states = kwargs.get("dino_hidden_states")
        position_voxel_indices = kwargs.get("position_voxel_indices")
        
        # View/Camera info
        class_labels = kwargs.get("class_labels", kwargs.get("camera_info_gen"))
        camera_info_ref = kwargs.get("camera_info_ref")

        mva_scale = self._scale_to_mlx(kwargs.get("mva_scale", 1.0))
        ref_scale = self._scale_to_mlx(kwargs.get("ref_scale", 1.0))

        # 2.1 remote pipeline can pass per-branch CFG tensors like [0, 1].
        # Our MLX path currently expects a single scalar scale for the flattened batch.
        if self.profile == PROFILE_PAINT_PBR_21:
            if hasattr(mva_scale, "shape") and len(mva_scale.shape) > 0:
                mva_scale = float(np.array(mva_scale).reshape(-1)[-1])
            if hasattr(ref_scale, "shape") and len(ref_scale.shape) > 0:
                ref_scale = float(np.array(ref_scale).reshape(-1)[-1])

        sample_np = self._to_np(sample)
        enc_np = self._to_np(encoder_hidden_states)

        # PyTorch pipeline passes sample in various formats ([Total, C, H, W] or [B, Total, C, H, W])
        # We must normalize to [B, N_pbr, N_gen, C, H, W] for MLX UNet
        n_pbr = 2 if self.profile == PROFILE_PAINT_PBR_21 else 1
        
        if "num_in_batch" in kwargs:
            num_in_batch = kwargs["num_in_batch"]
        else:
            # Fallback: calculate from total views assuming 1 material
            num_in_batch = (sample_np.size // (sample_np.shape[-3] * sample_np.shape[-2] * sample_np.shape[-1])) // n_pbr

        # Calculate batch size dynamically
        # Each item is [C, H, W]
        item_size = sample_np.shape[-3] * sample_np.shape[-2] * sample_np.shape[-1]
        total_items = sample_np.size // item_size
        batch_size = total_items // (n_pbr * num_in_batch)

        # Reshape to standard 6D: [B, N_pbr, N_gen, C, H, W]
        sample_np = sample_np.reshape(batch_size, n_pbr, num_in_batch, *sample_np.shape[-3:])
        
        # Normalize encoder hidden states to [B, N_pbr, Seq, Dim]
        # Pipeline passes [B_total, Seq, Dim]
        enc_item_size = enc_np.shape[-2] * enc_np.shape[-1]
        enc_total_items = enc_np.size // enc_item_size
        
        if enc_total_items == batch_size * n_pbr * num_in_batch:
            # [B, N_pbr, N_gen, Seq, Dim] -> [B, N_pbr, Seq, Dim] (take first view)
            enc_np = enc_np.reshape(batch_size, n_pbr, num_in_batch, *enc_np.shape[-2:])
            enc_np = enc_np[:, :, 0, :, :]
        else:
            # Assume [B_total, Seq, Dim] matches [B * N_pbr, Seq, Dim] or needs expansion
            enc_np = enc_np.reshape(-1, *enc_np.shape[-2:])
            if enc_np.shape[0] < batch_size * n_pbr:
                # Tile if needed
                repeats = (batch_size * n_pbr + enc_np.shape[0] - 1) // enc_np.shape[0]
                enc_np = np.repeat(enc_np, repeats, axis=0)[:batch_size * n_pbr]
            enc_np = enc_np.reshape(batch_size, n_pbr, *enc_np.shape[-2:])

        t_val = (
            float(timestep)
            if isinstance(timestep, (int, float))
            else float(timestep.item())
            if timestep.dim() == 0
            else float(timestep[0].item())
        )

        pos_voxel_mlx = self._cache.get("position_voxel_indices")
        if pos_voxel_mlx is None and position_voxel_indices is not None:
            pos_voxel_mlx = {}
            for seq_len_key, val in position_voxel_indices.items():
                pos_voxel_mlx[seq_len_key] = {
                    "voxel_indices": mx.array(self._to_np(val["voxel_indices"])).astype(mx.int32),
                    "voxel_resolution": int(val["voxel_resolution"]),
                }
            self._cache["position_voxel_indices"] = pos_voxel_mlx

        t0 = time.time()
        output = self.mlx_unet(
            mx.array(sample_np, dtype=mx.float16),
            mx.array(t_val, dtype=mx.float16),
            mx.array(enc_np, dtype=mx.float16),
            embeds_normal=mx.array(self._to_np(embeds_normal), dtype=mx.float16) if embeds_normal is not None else None,
            embeds_position=mx.array(self._to_np(embeds_position), dtype=mx.float16) if embeds_position is not None else None,
            ref_latents=mx.array(self._to_np(ref_latents), dtype=mx.float16) if ref_latents is not None else None,
            dino_hidden_states=mx.array(self._to_np(dino_hidden_states), dtype=mx.float16) if dino_hidden_states is not None else None,
            position_voxel_indices=pos_voxel_mlx,
            class_labels=mx.array(self._to_np(class_labels)).astype(mx.int64).reshape(-1) if class_labels is not None else None,
            camera_info_ref=mx.array(self._to_np(camera_info_ref)).astype(mx.int64).reshape(-1) if camera_info_ref is not None else None,
            mva_scale=mva_scale,
            ref_scale=ref_scale,
            num_in_batch=num_in_batch,
            cache=self._cache,
        )
        mx.eval(output)

        if self._call_count <= 5 or self._call_count % 5 == 0:
            print(f"[MLX] UNet step {self._call_count}: {time.time() - t0:.2f}s")

        output_np = np.array(output)
        output_pt = torch.from_numpy(output_np).to(dtype=dtype, device=device)

        if return_dict:
            return {"sample": output_pt}
        return (output_pt,)

    @staticmethod
    def patch_pipeline(
        pipeline,
        model_path: str,
        weights_path: Optional[str] = None,
        profile: Optional[str] = None,
    ):
        """Patch an existing diffusers HunyuanPaintPipeline to use MLX UNet."""
        hybrid = HybridMLXUNet(model_path, weights_path=weights_path, profile=profile)

        original_forward = pipeline.unet.forward
        pipeline.unet._original_forward = original_forward
        pipeline.unet.forward = hybrid.forward
        pipeline.unet._mlx_hybrid = hybrid

        # Aliases for pipeline compatibility (2.1 PBR uses albedo/mr instead of gen)
        # Apply to both the wrapper and the inner unet just in case
        if hasattr(pipeline.unet, "unet"):
            inner_unet = pipeline.unet.unet
            if not hasattr(inner_unet, "learned_text_clip_gen"):
                if hasattr(inner_unet, "learned_text_clip_albedo"):
                    inner_unet.learned_text_clip_gen = inner_unet.learned_text_clip_albedo
                elif hasattr(inner_unet, "learned_text_clip_ref"):
                    inner_unet.learned_text_clip_gen = inner_unet.learned_text_clip_ref

        print(f"[MLX] Pipeline patched ({hybrid.profile}) — UNet forward now uses MLX")
        return hybrid
