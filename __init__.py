"""
ComfyUI-Sage-sm75
=================
Node that patches a model's optimized attention to one of two SageAttention 2
SM75 (Turing) backends :

  * sageattn_qk_int8_pv_int8_cuda -- M2: uint8 P x int8 V tensor-core PV,
                                      V dequant scale folded into the kernel
                                      epilogue (sm75-only, sageattention
                                      >= 2.1.2; auto-falls back to plain
                                      sageattn when ineligible)
  * sageattn_qk_int8_pv_fp16_cuda  -- M1, fp32 accumulation

"""

import importlib
import logging
import threading

import torch

from comfy.ldm.modules.attention import wrap_attn, attention_pytorch

SAGEATTN_MODES = [
    "sageattn_qk_int8_pv_int8_cuda",
    "sageattn_qk_int8_pv_fp16_cuda",
]

_M2_MODE = "sageattn_qk_int8_pv_int8_cuda"
_MODE_FP16_CUDA = "sageattn_qk_int8_pv_fp16_cuda"

# Warn only once per process when a masked call triggers the M2 fallback.
_mask_fallback_warned = threading.Event()

__all__ = [
    "PatchSageAttention",
    "build_sage_attention",
    "SAGEATTN_MODES",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]


def _build_sage_func(mode, allow_compile=False):
    """Build sage_func(q, k, v, is_causal, attn_mask, tensor_layout) -> tensor."""
    sage = importlib.import_module("sageattention")

    def sage_func(q, k, v, is_causal=False, attn_mask=None, tensor_layout="NHD"):
        if mode == _M2_MODE:
            # M2 kernel ignores attn_mask: any masked call must go through
            # the full sageattn front-end instead (warns once per process).
            if attn_mask is not None:
                if not _mask_fallback_warned.is_set():
                    _mask_fallback_warned.set()
                    logging.warning(
                        "ComfyUI-Sage-sm75: attention mask in use; serving this "
                        "and further masked calls with plain sageattn (int8 QK / "
                        "fp16 PV) instead of the pv-int8 (M2) fast path."
                    )
                return sage.sageattn(q, k, v, is_causal=is_causal,
                                     attn_mask=attn_mask, tensor_layout=tensor_layout)
            return sage.sageattn(q, k, v, pv_backend="int8",
                                 tensor_layout=tensor_layout)
        return sage.sageattn_qk_int8_pv_fp16_cuda(
            q, k, v, is_causal=is_causal, attn_mask=attn_mask,
            pv_accum_dtype="fp32", tensor_layout=tensor_layout)

    if not allow_compile:
        sage_func = torch.compiler.disable()(sage_func)
    return sage_func


def build_sage_attention(mode, allow_compile=False):
    """Build the ComfyUI `wrap_attn` attention function (KJNodes style).

    Consumes (b, seq, heads*dim) or (b, heads, seq, dim) fp16/bf16 tensors
    exactly like ComfyUI's optimized_attention contract.
    """
    sage_func = _build_sage_func(mode, allow_compile=allow_compile)

    @wrap_attn
    def attention_sage(q, k, v, heads, mask=None, attn_precision=None,
                       skip_reshape=False, skip_output_reshape=False, **kwargs):
        if kwargs.get("low_precision_attention", True) is False:
            return attention_pytorch(q, k, v, heads, mask=mask,
                                     skip_reshape=skip_reshape,
                                     skip_output_reshape=skip_output_reshape,
                                     **kwargs)
        in_dtype = v.dtype
        if q.dtype == torch.float32 or k.dtype == torch.float32 or v.dtype == torch.float32:
            q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
        if skip_reshape:
            b, _, _, dim_head = q.shape
            tensor_layout = "HND"
        else:
            b, _, dim_head = q.shape
            dim_head //= heads
            q, k, v = map(
                lambda t: t.view(b, -1, heads, dim_head),
                (q, k, v),
            )
            tensor_layout = "NHD"
        if mask is not None:
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
        # Copy only when a row offset would actually exceed int32.
        seq_dim = 2 if tensor_layout == "HND" else 1
        if any((t.shape[seq_dim] - 1) * t.stride(seq_dim) >= 2**31
               for t in (q, k, v)):
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        out = sage_func(q, k, v, attn_mask=mask, is_causal=False,
                        tensor_layout=tensor_layout).to(in_dtype)
        if tensor_layout == "HND":
            if not skip_output_reshape:
                out = out.transpose(1, 2).reshape(b, -1, heads * dim_head)
        else:
            if skip_output_reshape:
                out = out.transpose(1, 2)
            else:
                out = out.reshape(b, -1, heads * dim_head)
        return out

    return attention_sage


class PatchSageAttention:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "sage_attention": (SAGEATTN_MODES, {
                    "default": _M2_MODE,
                    "tooltip": (
                        "Backend for the patched attention. pv_int8 = M2, sm75-only, "
                        "fast path needs head_dim=128 / fp16 / no mask, anything else "
                        "auto-falls back to plain sageattn (int8 QK / fp16 PV). "
                        "fp16_cuda = M1 variant (KJNodes-equivalent). "
                        "Re-run with the other backend to switch; remove the node "
                        "to revert the patch (no 'disabled' option)."
                    ),
                }),
            },
            "optional": {
                "allow_compile": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "Allow torch.compile in the sageattn call. Only useful on "
                        "sageattention >= 2.2.0; no-op on 2.1.x."
                    ),
                }),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "SageAttention"
    DESCRIPTION = (
        "Patches attention of the passing model to SageAttention 2 SM75 int8 "
        "backends (pv-int8 cuda, pv-fp16 CUDA).The node is safe on any model. Requires the sageattention "
        "The patch is not part of the model "
        "patching system: remove this node (or rerun it with the other backend) "
        "to revert."
    )

    def patch(self, model, sage_attention, allow_compile=False):
        logging.info(f"ComfyUI-Sage-sm75: using sage attention mode: {sage_attention}")
        model_clone = model.clone()
        new_attention = build_sage_attention(sage_attention,
                                             allow_compile=allow_compile)

        def attention_override_sage(func, *args, **kwargs):
            return new_attention.__wrapped__(*args, **kwargs)

        # attention override (same hook KJNodes' PathchSageAttentionKJ uses)
        model_options = model_clone.model_options
        transformer_options = model_options.setdefault("transformer_options", {})
        transformer_options["optimized_attention_override"] = attention_override_sage

        return model_clone,


NODE_CLASS_MAPPINGS = {
    "PatchSageAttention": PatchSageAttention,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PatchSageAttention": "ComfyUI-Sage-sm75",
}
