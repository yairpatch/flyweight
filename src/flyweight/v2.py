"""Opt-in bindings for the native Colibrì v2 ABI.

The module is intentionally small: model bytes stay memory mapped in the
native process and Python only owns handles and request-level data.
"""

from __future__ import annotations

import array
import ctypes
import dataclasses
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import (
    TYPE_CHECKING, Any, Callable, ClassVar, Container, Iterator, Mapping, Sequence,
)

if TYPE_CHECKING:
    from .expert_profile import ExpertProfile

try:  # optional: only used to keep the logits path off the Python interpreter
    import numpy as _numpy
except ImportError:  # pragma: no cover - numpy is normally present
    _numpy = None  # type: ignore[assignment]


class V2Error(RuntimeError):
    pass


_EXPERT_MODE_ALIASES = {
    "cpu": "cpu",
    "auto": "auto",
    "hybrid": "legacy-hybrid",
    "resident": "resident",
    "gpu": "legacy-paging",
    "legacy-paging": "legacy-paging",
    "legacy-hybrid": "legacy-hybrid",
}

_SPECIAL_TOKEN_PATTERN = re.compile(r"<[^<>]+>")


def _gguf_byte_decoder() -> dict[int, int]:
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    inverse = {value: value for value in direct}
    extra = 0
    for value in range(256):
        if value not in direct:
            inverse[256 + extra] = value
            extra += 1
    return inverse


_GGUF_BYTE_DECODER = _gguf_byte_decoder()


def _resolve_expert_mode(value: str) -> tuple[str, int, bool]:
    try:
        resolved = _EXPERT_MODE_ALIASES[value]
    except (KeyError, TypeError) as error:
        choices = "', '".join(_EXPERT_MODE_ALIASES)
        raise ValueError(f"expert_mode must be one of '{choices}'") from error
    native_mode = {
        "resident": 0,
        "legacy-paging": 0,
        "cpu": 1,
        "auto": 2,
        "legacy-hybrid": 2,
    }[resolved]
    return resolved, native_mode, resolved == "resident"


def _normalize_prefill_cache_seed(value: int | str) -> tuple[int, bool]:
    if value == "auto":
        return 0, True
    if value == "off":
        return 0, False
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("prefill_cache_seed must be 'auto', 'off', or an integer")
    if not 0 <= value <= 256:
        raise ValueError("prefill_cache_seed must be between 0 and 256")
    return value, False


class _Info(ctypes.Structure):
    _fields_ = [
        ("gguf_version", ctypes.c_uint32),
        ("tensor_count", ctypes.c_uint64),
        ("metadata_count", ctypes.c_uint64),
        ("file_size", ctypes.c_uint64),
        ("alignment", ctypes.c_uint32),
        ("architecture", ctypes.c_char * 64),
        ("name", ctypes.c_char * 128),
        ("format", ctypes.c_char * 32),
    ]


class _TensorInfo(ctypes.Structure):
    _fields_ = [
        ("dimensions", ctypes.c_uint32),
        ("shape", ctypes.c_uint64 * 4),
        ("ggml_type", ctypes.c_uint32),
        ("offset", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
        ("name", ctypes.c_char * 192),
    ]


class _HfQuantOption(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 8),
        ("arena_bytes", ctypes.c_uint64),
        ("cache_bytes", ctypes.c_uint64),
        ("cache_path", ctypes.c_char * 512),
        ("unavailable", ctypes.c_char * 128),
    ]


class _VisionInfo(ctypes.Structure):
    _fields_ = [
        ("attached", ctypes.c_uint32),
        ("patch_size", ctypes.c_uint32),
        ("spatial_merge_size", ctypes.c_uint32),
        ("embedding_length", ctypes.c_uint32),
        ("projection_dim", ctypes.c_uint32),
        ("block_count", ctypes.c_uint32),
        ("deepstack_layers", ctypes.c_uint32),
        ("row_width", ctypes.c_uint64),
        ("image_mean", ctypes.c_float * 3),
        ("image_std", ctypes.c_float * 3),
    ]


class _QwenImage(ctypes.Structure):
    _fields_ = [
        ("pixels", ctypes.c_void_p),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("token_offset", ctypes.c_uint64),
        ("hash", ctypes.c_uint64),
    ]


class _VisionResize(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("grid_w", ctypes.c_uint32),
        ("grid_h", ctypes.c_uint32),
        ("tokens", ctypes.c_uint32),
    ]


class _ModelConfig(ctypes.Structure):
    _fields_ = [
        ("architecture", ctypes.c_char * 64),
        ("hidden_size", ctypes.c_uint32),
        ("layer_count", ctypes.c_uint32),
        ("attention_heads", ctypes.c_uint32),
        ("attention_kv_heads", ctypes.c_uint32),
        ("context_length", ctypes.c_uint32),
        ("intermediate_size", ctypes.c_uint32),
        ("expert_count", ctypes.c_uint32),
        ("expert_used_count", ctypes.c_uint32),
        ("vocabulary_size", ctypes.c_uint32),
        ("rotary_dimension", ctypes.c_uint32),
        ("full_attention_interval", ctypes.c_uint32),
        ("sliding_window", ctypes.c_uint32),
        ("sliding_window_pattern_length", ctypes.c_uint32),
        ("rms_norm_epsilon", ctypes.c_float),
        ("rope_freq_base", ctypes.c_float),
        ("eos_token_id", ctypes.c_uint32),
        ("eot_token_id", ctypes.c_uint32),
        ("bos_token_id", ctypes.c_uint32),
        # DeepSeek-V4 geometry; zero on every other architecture.
        ("q_lora_rank", ctypes.c_uint32),
        ("kv_lora_rank", ctypes.c_uint32),
        ("output_lora_rank", ctypes.c_uint32),
        ("output_group_count", ctypes.c_uint32),
        ("indexer_head_count", ctypes.c_uint32),
        ("indexer_key_length", ctypes.c_uint32),
        ("indexer_top_k", ctypes.c_uint32),
        ("hyper_connection_count", ctypes.c_uint32),
        ("sinkhorn_iterations", ctypes.c_uint32),
        ("expert_shared_count", ctypes.c_uint32),
        ("hash_layer_count", ctypes.c_uint32),
        ("compress_ratios_length", ctypes.c_uint32),
        ("sinkhorn_epsilon", ctypes.c_float),
        ("compress_rope_freq_base", ctypes.c_float),
        ("rope_scaling_factor", ctypes.c_float),
        ("yarn_beta_fast", ctypes.c_float),
        ("yarn_beta_slow", ctypes.c_float),
        ("rope_original_context_length", ctypes.c_uint32),
        ("draft_block_size", ctypes.c_uint32),
        ("target_layers_length", ctypes.c_uint32),
        ("mask_token_id", ctypes.c_uint32),
        # Head-output transforms; zero when the checkpoint asked for neither.
        ("logit_scale", ctypes.c_float),
        ("final_logit_softcap", ctypes.c_float),
        ("expert_group_count", ctypes.c_uint32),
        ("expert_group_used", ctypes.c_uint32),
        ("norm_groups", ctypes.c_uint32),
        ("value_expert_count", ctypes.c_uint32),
        ("value_expert_used_count", ctypes.c_uint32),
        # Inkling 2 (inkling2); zero on every other architecture.
        ("num_loops", ctypes.c_uint32),
        ("loop_core_start", ctypes.c_uint32),
        ("loop_core_end", ctypes.c_uint32),
        ("loop_gate_rank", ctypes.c_uint32),
        ("attn_res_block_size", ctypes.c_uint32),
        ("relative_length", ctypes.c_uint32),
        ("relative_extent", ctypes.c_uint32),
        ("log_scale_floor", ctypes.c_uint32),
        ("qk_clip", ctypes.c_float),
        ("relative_clip", ctypes.c_float),
        ("log_scale_alpha", ctypes.c_float),
        ("vocab_size_unpadded", ctypes.c_uint32),
        ("conv_kernel", ctypes.c_uint32),
        ("situ_beta", ctypes.c_float),
        ("situ_linear_beta", ctypes.c_float),
        ("expert_weights_scale", ctypes.c_float),
    ]


class _Deepseek4Info(ctypes.Structure):
    _fields_ = [
        ("layers", ctypes.c_uint32),
        ("window_layers", ctypes.c_uint32),
        ("csa_layers", ctypes.c_uint32),
        ("hca_layers", ctypes.c_uint32),
        ("context_limit", ctypes.c_uint32),
        ("positions", ctypes.c_uint32),
        ("state_bytes", ctypes.c_uint64),
        ("resolved_tensors", ctypes.c_uint32),
        ("forward_calls", ctypes.c_uint64),
        ("forward_nanoseconds", ctypes.c_uint64),
        ("routed_expert_nanoseconds", ctypes.c_uint64),
        ("shared_expert_nanoseconds", ctypes.c_uint64),
        ("attention_nanoseconds", ctypes.c_uint64),
        ("head_nanoseconds", ctypes.c_uint64),
        ("attention_core_nanoseconds", ctypes.c_uint64),
        ("routed_expert_bytes", ctypes.c_uint64),
        ("indexer_selections", ctypes.c_uint64),
        ("indexer_candidates", ctypes.c_uint64),
        ("expert_prefetch_bytes", ctypes.c_uint64),
        ("gpu_weight_bytes", ctypes.c_uint64),
        ("gpu_matvec_calls", ctypes.c_uint64),
        ("gpu_batches", ctypes.c_uint64),
        ("hyper_nanoseconds", ctypes.c_uint64),
        ("matvec_nanoseconds", ctypes.c_uint64),
        ("prefill_calls", ctypes.c_uint64),
        ("prefill_tokens", ctypes.c_uint64),
        ("prefill_nanoseconds", ctypes.c_uint64),
        ("expert_cache_bytes", ctypes.c_uint64),
        ("expert_cache_slots", ctypes.c_uint64),
        ("expert_cache_hits", ctypes.c_uint64),
        ("expert_cache_misses", ctypes.c_uint64),
        ("expert_cache_evictions", ctypes.c_uint64),
        ("cache_type_k", ctypes.c_int32),
        ("cache_type_v", ctypes.c_int32),
        ("gpu_cache_bytes", ctypes.c_uint64),
        ("mxfp4_tensor_core_calls", ctypes.c_uint64),
        ("mxfp4_tensor_core_fallbacks", ctypes.c_uint64),
    ]


class _GpuInfo(ctypes.Structure):
    _fields_ = [
        ("available", ctypes.c_int32),
        ("device", ctypes.c_int32),
        ("compute_major", ctypes.c_int32),
        ("compute_minor", ctypes.c_int32),
        ("total_memory", ctypes.c_uint64),
        ("free_memory", ctypes.c_uint64),
        ("platform", ctypes.c_int32),
        ("warp_size", ctypes.c_int32),
        ("arch", ctypes.c_char * 32),
    ]


# Mirrors FLYWEIGHT_V2_GPU_PLATFORM_* in native/include/flyweight_v2.h.
_GPU_PLATFORMS = {0: "none", 1: "cuda", 2: "rocm"}


class _MemoryPlan(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint64)
        for name in (
            "budget",
            "static_weights",
            "kv_state",
            "workspace",
            "active_experts",
            "staging",
            "unused",
        )
    ]


class _QwenRuntimeOptions(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_int32),
        ("moe_device", ctypes.c_int32),
        ("mtp_drafts", ctypes.c_uint32),
        ("expert_top_k", ctypes.c_uint32),
        ("context_limit", ctypes.c_uint64),
        ("gpu_cache_bytes", ctypes.c_uint64),
        ("expert_top_p", ctypes.c_float),
        ("cache_type_k", ctypes.c_int32),
        ("cache_type_v", ctypes.c_int32),
        ("prefill_checkpoint_interval", ctypes.c_uint32),
        ("prefill_checkpoint_slots", ctypes.c_uint32),
        ("parallel_sequences", ctypes.c_uint32),
        ("prompt_cache_mib", ctypes.c_uint32),
        ("swa_full", ctypes.c_uint32),
        ("prefill_cache_seed", ctypes.c_uint32),
        ("expert_paging", ctypes.c_uint32),
        ("cpu_prefetch_mib", ctypes.c_uint32),
        ("cpu_prefetch_auto", ctypes.c_uint32),
        ("next_layer_prefetch", ctypes.c_uint32),
        ("cpu_threads", ctypes.c_uint32),
        ("hybrid_prefill_cpu", ctypes.c_uint32),
        ("immutable_residency", ctypes.c_uint32),
        ("prefill_cache_seed_auto", ctypes.c_uint32),
        ("strict_resident", ctypes.c_uint32),
        ("dense_requant", ctypes.c_uint32),
        ("prefill_expert_stream_mib", ctypes.c_int32),
        ("routed_moe", ctypes.c_uint32),
        ("scratch_context", ctypes.c_uint64),
        ("context_explicit", ctypes.c_uint32),
        ("vision_max_tokens", ctypes.c_uint32),
        ("gpu_layers_explicit", ctypes.c_uint32),
        ("gpu_layers", ctypes.c_uint32),
        ("gpu_layer_selection", ctypes.c_char_p),
    ]


class _PlacementPlan(ctypes.Structure):
    _fields_: ClassVar[Sequence[tuple[str, Any]]] = [
        ("gpu_total_bytes", ctypes.c_uint64),
        ("gpu_free_bytes", ctypes.c_uint64),
        ("gpu_budget_bytes", ctypes.c_uint64),
        ("gpu_budget_auto", ctypes.c_uint32),
        ("expert_mode", ctypes.c_uint32),
        *((name, ctypes.c_uint64) for name in (
            "static_weights_bytes", "workspace_bytes", "vision_workspace_bytes",
            "kv_state_bytes", "snapshot_bytes", "expert_cache_bytes",
            "expert_staging_bytes", "value_expert_bytes", "prefill_stream_bytes",
            "host_ffn_stage_bytes", "turbo_kv_bytes", "embedding_stage_bytes",
            "host_ffn_bytes", "host_ffn_reencoded_bytes", "host_pinned_bytes",
            "expert_weight_bytes", "prompt_cache_limit_bytes",
        )),
        *((name, ctypes.c_uint32) for name in (
            "layers", "dense_ffn_layers", "host_ffn_layers", "moe_layers",
            "gpu_expert_layers", "parallel_sequences",
        )),
        ("expert_cache_slots", ctypes.c_uint64),
        ("expert_bundles", ctypes.c_uint64),
        ("context_limit", ctypes.c_uint64),
        ("cache_type_k", ctypes.c_int32),
        ("cache_type_v", ctypes.c_int32),
        ("host_kv_state_bytes", ctypes.c_uint64),
        ("vision_weight_bytes", ctypes.c_uint64),
    ]


class _QwenRuntimeInfo(ctypes.Structure):
    # Annotated because the mixed field types otherwise join to
    # `tuple[str, object]`, which is not what the Structure base declares.
    _fields_: ClassVar[Sequence[tuple[str, Any]]] = [
        *(
            (name, ctypes.c_uint32)
            for name in (
            "layers",
            "deltanet_layers",
            "attention_layers",
            "swa_layers",
            "sliding_window",
            "swa_full",
            "hidden_size",
            "expert_count",
            "expert_used_count",
            "mtp_available",
            "mtp_enabled",
            "mtp_drafts",
            "mtp_layer",
        )
        ),
        ("context_limit", ctypes.c_uint64),
        ("static_tensor_bytes", ctypes.c_uint64),
        ("expert_tensor_bytes", ctypes.c_uint64),
        ("gpu_allocated_bytes", ctypes.c_uint64),
        ("workspace_bytes", ctypes.c_uint64),
        ("state_bytes", ctypes.c_uint64),
        ("expert_staging_bytes", ctypes.c_uint64),
        ("expert_cache_bytes", ctypes.c_uint64),
        ("expert_cache_slots", ctypes.c_uint64),
        ("expert_cache_hits", ctypes.c_uint64),
        ("expert_cache_misses", ctypes.c_uint64),
        ("expert_cache_evictions", ctypes.c_uint64),
        ("expert_cache_admissions", ctypes.c_uint64),
        ("expert_cache_rejections", ctypes.c_uint64),
        ("expert_cache_prompt_bypasses", ctypes.c_uint64),
        ("prefix_cache_hits", ctypes.c_uint64),
        ("prefix_cache_misses", ctypes.c_uint64),
        ("prefix_cache_reused_tokens", ctypes.c_uint64),
        ("mtp_tensor_bytes", ctypes.c_uint64),
        ("mtp_draft_tokens", ctypes.c_uint64),
        ("mtp_accepted_tokens", ctypes.c_uint64),
        ("mtp_rejected_tokens", ctypes.c_uint64),
        ("mtp_draft_nanoseconds", ctypes.c_uint64),
        ("mtp_verify_nanoseconds", ctypes.c_uint64),
        ("mtp_rollback_nanoseconds", ctypes.c_uint64),
        ("decode_calls", ctypes.c_uint64),
        ("decode_nanoseconds", ctypes.c_uint64),
        ("route_wait_nanoseconds", ctypes.c_uint64),
        ("expert_page_nanoseconds", ctypes.c_uint64),
        ("tail_wait_nanoseconds", ctypes.c_uint64),
        ("position", ctypes.c_uint64),
        ("device", ctypes.c_int32),
        ("moe_device", ctypes.c_int32),
        ("cuda_ready", ctypes.c_int32),
        ("decode_ready", ctypes.c_int32),
        ("route_expert_sum", ctypes.c_uint64),
        ("expert_compute_nanoseconds", ctypes.c_uint64),
        ("prefix_cache_reprefilled_tokens", ctypes.c_uint64),
        ("prefix_cache_last_prompt_tokens", ctypes.c_uint64),
        ("prefix_cache_last_reused_tokens", ctypes.c_uint64),
        ("prefix_cache_last_lcp_live", ctypes.c_uint64),
        ("prefix_cache_last_lcp_snapshot", ctypes.c_uint64),
        ("prompt_cache_entries", ctypes.c_uint64),
        ("prompt_cache_used_bytes", ctypes.c_uint64),
        ("prefill_cache_seeded_experts", ctypes.c_uint64),
        ("prefill_cache_seed_nanoseconds", ctypes.c_uint64),
        ("direct_paging", ctypes.c_uint64),
        ("paging_registration_nanoseconds", ctypes.c_uint64),
        ("host_available_bytes", ctypes.c_uint64),
        ("cpu_prefetch_experts", ctypes.c_uint64),
        ("cpu_prefetch_bytes", ctypes.c_uint64),
        ("cpu_prefetch_nanoseconds", ctypes.c_uint64),
        ("cpu_prefetch_pages", ctypes.c_uint64),
        ("cpu_prefetch_cold_pages", ctypes.c_uint64),
        ("cpu_prefetch_loaded_pages", ctypes.c_uint64),
        ("cpu_prefetch_auto_skips", ctypes.c_uint64),
        ("cpu_prefetch_last_budget_bytes", ctypes.c_uint64),
        ("prefill_calls", ctypes.c_uint64),
        ("prefill_tokens", ctypes.c_uint64),
        ("prefill_nanoseconds", ctypes.c_uint64),
        ("prefill_route_wait_nanoseconds", ctypes.c_uint64),
        ("prefill_expert_nanoseconds", ctypes.c_uint64),
        ("prefill_direct_quant", ctypes.c_uint64),
        ("prefill_direct_quant_width", ctypes.c_uint64),
        ("prefill_profile", ctypes.c_uint64),
        ("prefill_gpu_core_nanoseconds", ctypes.c_uint64),
        ("prefill_gpu_router_nanoseconds", ctypes.c_uint64),
        ("prefill_gpu_transfer_nanoseconds", ctypes.c_uint64),
        # Zero means the gpu_* split above was not measured, not that the work
        # was free: the pipelined prefill driver cannot record the event pairs.
        # FLYWEIGHT_PREFILL_PIPELINE=0 brings the split back.
        ("prefill_gpu_split_layers", ctypes.c_uint64),
        ("prefill_ple_nanoseconds", ctypes.c_uint64),
        ("next_layer_prefetch_predictions", ctypes.c_uint64),
        ("next_layer_prefetch_hits", ctypes.c_uint64),
        ("next_layer_prefetch_bytes", ctypes.c_uint64),
        ("next_layer_prefetch_trained_pairs", ctypes.c_uint64),
        ("nvfp4_tensor_core_moe_calls", ctypes.c_uint64),
        ("nvfp4_tensor_core_moe_fallbacks", ctypes.c_uint64),
        ("nvfp4_tensor_core_moe_last_status", ctypes.c_int64),
        ("host_ffn_layers", ctypes.c_uint64),
        ("host_ffn_bytes", ctypes.c_uint64),
        ("dense_host_nanoseconds", ctypes.c_uint64),
        ("expert_cache_deferred_admissions", ctypes.c_uint64),
        ("expert_residency_epochs", ctypes.c_uint64),
        ("expert_residency_frozen", ctypes.c_uint64),
        ("prefill_cache_seed_bytes", ctypes.c_uint64),
        ("prefill_cache_seed_selected_experts", ctypes.c_uint64),
        ("prefill_cache_seed_hits", ctypes.c_uint64),
        ("prefill_cache_seed_avoided_misses", ctypes.c_uint64),
        ("prefill_cache_seed_auto_skips", ctypes.c_uint64),
        ("prefill_cache_seed_budget_stops", ctypes.c_uint64),
        ("sampling_gpu_topk_calls", ctypes.c_uint64),
        ("sampling_gpu_topk_bytes", ctypes.c_uint64),
        ("sampling_full_download_bytes", ctypes.c_uint64),
        ("sampling_nanoseconds", ctypes.c_uint64),
        ("route_recurrence_observations", ctypes.c_uint64),
        ("route_recurrence_prev_hits", ctypes.c_uint64),
        ("route_recurrence_window_hits", ctypes.c_uint64),
        ("route_recurrence_layer_samples", ctypes.c_uint64),
        ("route_recurrence_window_experts", ctypes.c_uint64),
        ("route_recurrence_resident", ctypes.c_uint64),
        ("route_recurrence_miss_in_window", ctypes.c_uint64),
        ("route_recurrence_miss_cold", ctypes.c_uint64),
        ("resolved_cache_type_k", ctypes.c_int32),
        ("resolved_cache_type_v", ctypes.c_int32),
        ("grammar_constrained_steps", ctypes.c_uint64),
        ("grammar_rejected_candidates", ctypes.c_uint64),
        ("grammar_empty_candidate_sets", ctypes.c_uint64),
        ("multi_decode_batches", ctypes.c_uint64),
        ("multi_decode_tokens", ctypes.c_uint64),
        ("prefill_streamed_bytes", ctypes.c_uint64),
        # KV occupancy vs reservation; see plans/paged-kv-cache.md phase 0.
        ("kv_slots", ctypes.c_uint64),
        ("kv_reserved_bytes", ctypes.c_uint64),
        ("kv_peak_live_bytes", ctypes.c_uint64),
        ("kv_peak_tokens", ctypes.c_uint64),
        ("kv_peak_tokens_max", ctypes.c_uint64),
        ("kv_occupancy_samples", ctypes.c_uint64),
        ("prefix_donations", ctypes.c_uint64),
        ("prefix_donated_tokens", ctypes.c_uint64),
        ("expert_cache_unused_admissions", ctypes.c_uint64),
        # Last-admission divergence capture: the routed slot, what it held,
        # and up to 32 token ids from each side of the point where the new
        # prompt stopped matching the cached history.
        ("prefix_cache_last_slot", ctypes.c_uint64),
        ("prefix_cache_last_cached_tokens", ctypes.c_uint64),
        ("prefix_cache_last_old_tokens", ctypes.c_uint32 * 32),
        ("prefix_cache_last_old_count", ctypes.c_uint64),
        ("prefix_cache_last_new_tokens", ctypes.c_uint32 * 32),
        ("prefix_cache_last_new_count", ctypes.c_uint64),
        # K2-Horizon MoVA host round trips; mirrors dense_host_nanoseconds.
        ("mova_layers", ctypes.c_uint64),
        ("mova_host_nanoseconds", ctypes.c_uint64),
        ("mova_cache_bytes", ctypes.c_uint64),
        ("mova_cache_hits", ctypes.c_uint64),
        ("mova_cache_misses", ctypes.c_uint64),
        ("mova_cache_admissions", ctypes.c_uint64),
        ("mova_cache_evictions", ctypes.c_uint64),
        ("mova_prefetch_predictions", ctypes.c_uint64),
        ("mova_prefetch_hits", ctypes.c_uint64),
        ("mova_prefetch_bytes", ctypes.c_uint64),
        ("paging_registered_layers", ctypes.c_uint64),
    ]


# KV cache precision codes shared with the native runtime. "auto" is resolved
# natively at prepare time, where the context limit and every attention layer's
# head_dim are known -- turbo needs a power-of-two head_dim and raises
# otherwise, so it cannot be picked blind. See v2_runtime.cpp.
#
# "auto" is deliberately NOT the default. It selects turbo4 above 32K, which
# changes generated tokens, and the regime it switches on in -- long context --
# is exactly where KV quantization damage concentrates (retrieval and
# instruction adherence degrade well before fluency does). No long-context
# quality benchmark has been run, so this stays opt-in, matching llama.cpp
# (-ctk/-ctv) and vLLM, which both ship an unquantized KV default.
CACHE_TYPE_CODES = {
    "f32": 0, "f16": 1, "bf16": 2, "q8_0": 3, "turbo3": 4, "turbo4": 5,
    "auto": 6,
}
CACHE_TYPE_NAMES = {code: name for name, code in CACHE_TYPE_CODES.items()}


_TokenCallback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p)
_DiffusionProgress = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32
)


class _DiffusionInfo(ctypes.Structure):
    _fields_ = [
        ("host_weights", ctypes.c_uint32),
        ("exact", ctypes.c_uint32),
        ("balanced", ctypes.c_uint32),
        ("max_width", ctypes.c_uint32),
        ("max_height", ctypes.c_uint32),
        ("device_bytes", ctypes.c_uint64),
        ("host_bytes", ctypes.c_uint64),
        ("latent_stride", ctypes.c_uint32),
        ("size_multiple", ctypes.c_uint32),
        ("output_channels", ctypes.c_uint32),
        ("default_steps", ctypes.c_uint32),
        ("latent_channels", ctypes.c_uint32),
        ("default_shift", ctypes.c_float),
    ]


class _DiffusionImage(ctypes.Structure):
    _fields_ = [
        ("rgba", ctypes.c_void_p),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("token_offset", ctypes.c_uint64),
    ]


# Where the image model's weights live; see flyweight_v2.h.
DIFFUSION_WEIGHTS = {"device": 0, "host": 1, "auto": 2}
# OR-ed into the weights flag: exact f32 activations instead of the Q8/bf16 paths.
DIFFUSION_EXACT = 8
DIFFUSION_BALANCED = 16
# OR-ed into the weights flag: reserve the workspace for the maximum size at
# create instead of growing it on demand.
DIFFUSION_RESERVE = 32
DIFFUSION_PRECISION = {"fast": 0, "balanced": DIFFUSION_BALANCED, "exact": DIFFUSION_EXACT}


class _QwenTaskEvent(ctypes.Structure):
    _fields_ = [
        ("task_id", ctypes.c_uint64),
        ("token", ctypes.c_uint32),
        ("kind", ctypes.c_uint32),
    ]


TASK_EVENT_TOKEN = 0
TASK_EVENT_DONE = 1
TASK_EVENT_ERROR = 2
TASK_EVENT_PREFILL = 3
NATIVE_ABI_VERSION = 8
# "Let the runtime pick the size" for the host prompt cache, carried through the
# option struct as a size. Lives here rather than in the CLI so a caller that is
# not the CLI -- and the runtimes that read it -- can say the same thing.
AUTO_PROMPT_CACHE_MIB = (1 << 32) - 1

_cached_library: ctypes.CDLL | None = None


# Mirrors FlyweightBackend in native/include/flyweight_backend.hpp.
_BACKENDS = {"auto": -1, "cuda": 0, "cpu": 1, "rocm": 2}
# The backends that run on a GPU; they share every code path past the driver.
GPU_BACKENDS = ("cuda", "rocm")


def _library() -> ctypes.CDLL:
    global _cached_library
    if _cached_library is not None:
        return _cached_library
    root = Path(__file__).with_name("_native")
    # Prefer the current platform's library extension first. A stale .so left in
    # _native (e.g. from a Linux build) must not shadow the Windows .dll, or
    # ctypes raises WinError 193 trying to load an ELF image.
    if os.name == "nt":
        names = ("flyweight_v2.dll", "flyweight_v2.dylib", "flyweight_v2.so")
    elif sys.platform == "darwin":
        names = ("flyweight_v2.dylib", "flyweight_v2.so", "flyweight_v2.dll")
    else:
        names = ("flyweight_v2.so", "flyweight_v2.dylib", "flyweight_v2.dll")
    for name in names:
        path = root / name
        if path.is_file():
            lib = ctypes.CDLL(str(path))
            try:
                lib.flyweight_v2_last_error.restype = ctypes.c_char_p
                lib.flyweight_v2_version.argtypes = []
                lib.flyweight_v2_version.restype = ctypes.c_uint32
                lib.flyweight_v2_runtime_options_size.argtypes = []
                lib.flyweight_v2_runtime_options_size.restype = ctypes.c_uint64
                lib.flyweight_v2_runtime_info_size.argtypes = []
                lib.flyweight_v2_runtime_info_size.restype = ctypes.c_uint64
                lib.flyweight_v2_placement_plan_size.argtypes = []
                lib.flyweight_v2_placement_plan_size.restype = ctypes.c_uint64
                version = int(lib.flyweight_v2_version())
                native_options_size = int(lib.flyweight_v2_runtime_options_size())
                native_info_size = int(lib.flyweight_v2_runtime_info_size())
                expected_options_size = ctypes.sizeof(_QwenRuntimeOptions)
                expected_info_size = ctypes.sizeof(_QwenRuntimeInfo)
                native_plan_size = int(lib.flyweight_v2_placement_plan_size())
                if (
                    version != NATIVE_ABI_VERSION
                    or native_options_size != expected_options_size
                    or native_info_size != expected_info_size
                    or native_plan_size != ctypes.sizeof(_PlacementPlan)
                ):
                    raise V2Error(
                        "native v2 ABI mismatch: "
                        f"library version={version}, options={native_options_size}, "
                        f"info={native_info_size}; Python expects "
                        f"version={NATIVE_ABI_VERSION}, options={expected_options_size}, "
                        f"info={expected_info_size}. Rebuild the native library."
                    )
                lib.flyweight_v2_model_config.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_ModelConfig),
                ]
                lib.flyweight_v2_model_config.restype = ctypes.c_int
                lib.flyweight_v2_model_chat_template.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_model_chat_template.restype = ctypes.c_int
                lib.flyweight_v2_model_open_ple.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                lib.flyweight_v2_model_open_ple.restype = ctypes.c_int
                lib.flyweight_v2_model_attach_mtp.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                ]
                lib.flyweight_v2_model_attach_mtp.restype = ctypes.c_int
                lib.flyweight_v2_model_attach_vision.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                ]
                lib.flyweight_v2_model_attach_vision.restype = ctypes.c_int
                lib.flyweight_v2_vision_info.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_VisionInfo),
                ]
                lib.flyweight_v2_vision_info.restype = ctypes.c_int
                lib.flyweight_v2_vision_resize.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.POINTER(_VisionResize),
                ]
                lib.flyweight_v2_vision_resize.restype = ctypes.c_int
                lib.flyweight_v2_qwen_vision_encode.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                ]
                lib.flyweight_v2_qwen_vision_encode.restype = ctypes.c_int
                lib.flyweight_v2_diffusion_create.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                lib.flyweight_v2_diffusion_create.restype = ctypes.c_int
                lib.flyweight_v2_diffusion_destroy.argtypes = [ctypes.c_void_p]
                lib.flyweight_v2_diffusion_destroy.restype = None
                lib.flyweight_v2_diffusion_info.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_DiffusionInfo),
                ]
                lib.flyweight_v2_diffusion_info.restype = ctypes.c_int
                lib.flyweight_v2_diffusion_encode_text.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                ]
                lib.flyweight_v2_diffusion_encode_text.restype = ctypes.c_int
                lib.flyweight_v2_diffusion_transformer_step.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_float,
                    ctypes.c_void_p,
                ]
                lib.flyweight_v2_diffusion_transformer_step.restype = ctypes.c_int
                lib.flyweight_v2_diffusion_decode_latents.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                ]
                lib.flyweight_v2_diffusion_decode_latents.restype = ctypes.c_int
                lib.flyweight_v2_diffusion_generate.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_float,
                    ctypes.c_uint64,
                    ctypes.c_void_p,
                    _DiffusionProgress,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                lib.flyweight_v2_diffusion_generate.restype = ctypes.c_int
                lib.flyweight_v2_diffusion_edit.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_uint32,
                    ctypes.POINTER(_DiffusionImage),
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_float,
                    ctypes.c_uint64,
                    ctypes.c_void_p,
                    _DiffusionProgress,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                lib.flyweight_v2_diffusion_edit.restype = ctypes.c_int
                lib.flyweight_v2_diffusion_encode_prompt.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
                    ctypes.POINTER(_DiffusionImage), ctypes.c_uint32,
                    ctypes.c_void_p, ctypes.c_uint64,
                ]
                lib.flyweight_v2_diffusion_encode_prompt.restype = ctypes.c_int
                lib.flyweight_v2_diffusion_encode_vision.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32),
                ]
                lib.flyweight_v2_diffusion_encode_vision.restype = ctypes.c_int
                lib.flyweight_v2_diffusion_encode_image.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.c_void_p, ctypes.c_uint64,
                ]
                lib.flyweight_v2_diffusion_encode_image.restype = ctypes.c_int
                lib.flyweight_v2_hf_quant_options.argtypes = [
                    ctypes.c_char_p,
                    ctypes.POINTER(_HfQuantOption),
                    ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint32),
                ]
                lib.flyweight_v2_hf_quant_options.restype = ctypes.c_int
                lib.flyweight_v2_model_attention_window.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint32),
                ]
                lib.flyweight_v2_model_attention_window.restype = ctypes.c_int
                lib.flyweight_v2_model_compress_ratios.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_int32,
                ]
                lib.flyweight_v2_model_compress_ratios.restype = ctypes.c_int
                lib.flyweight_v2_model_target_layers.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_int32,
                ]
                lib.flyweight_v2_model_target_layers.restype = ctypes.c_int
                lib.flyweight_v2_dspark_encode.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_float), ctypes.c_uint64,
                ]
                lib.flyweight_v2_dspark_encode.restype = ctypes.c_int
                lib.flyweight_v2_dspark_runtime_create.argtypes = [
                    ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p),
                ]
                lib.flyweight_v2_dspark_runtime_create.restype = ctypes.c_int
                lib.flyweight_v2_dspark_runtime_free.argtypes = [ctypes.c_void_p]
                lib.flyweight_v2_dspark_runtime_reset.argtypes = [ctypes.c_void_p]
                lib.flyweight_v2_dspark_runtime_reset.restype = ctypes.c_int
                lib.flyweight_v2_dspark_inject.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint64,
                ]
                lib.flyweight_v2_dspark_inject.restype = ctypes.c_int
                lib.flyweight_v2_dspark_cached.argtypes = [
                    ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_float), ctypes.c_uint64,
                ]
                lib.flyweight_v2_dspark_cached.restype = ctypes.c_int
                lib.flyweight_v2_dspark_heads.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                    ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_uint32),
                ]
                lib.flyweight_v2_dspark_heads.restype = ctypes.c_int
                lib.flyweight_v2_dspark_attention.argtypes = [
                    ctypes.c_void_p, ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                    ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_uint64,
                ]
                lib.flyweight_v2_dspark_attention.restype = ctypes.c_int
                lib.flyweight_v2_dspark_attention_stage.argtypes = [
                    ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float),
                    ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_uint64,
                ]
                lib.flyweight_v2_dspark_attention_stage.restype = ctypes.c_int
                lib.flyweight_v2_dspark_ffn_stage.argtypes = [
                    ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float),
                    ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_uint64,
                ]
                lib.flyweight_v2_dspark_ffn_stage.restype = ctypes.c_int
                lib.flyweight_v2_dspark_decode_hidden.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_uint64,
                ]
                lib.flyweight_v2_dspark_decode_hidden.restype = ctypes.c_int
                lib.flyweight_v2_pretokenize.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_uint64),
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_pretokenize.restype = ctypes.c_int
                lib.flyweight_v2_quant_supported.argtypes = [ctypes.c_uint32]
                lib.flyweight_v2_quant_supported.restype = ctypes.c_int
                _float_p = ctypes.POINTER(ctypes.c_float)
                lib.flyweight_v2_deepseek4_hyper_connection.argtypes = [
                    _float_p, _float_p, _float_p, _float_p,
                    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                    ctypes.c_float, ctypes.c_float, _float_p,
                    _float_p, _float_p, _float_p, _float_p, _float_p, _float_p,
                ]
                lib.flyweight_v2_deepseek4_hyper_connection.restype = ctypes.c_int
                lib.flyweight_v2_matvec.argtypes = [
                    ctypes.c_void_p, ctypes.c_char_p, _float_p,
                    ctypes.c_int32, _float_p, ctypes.c_int32,
                ]
                lib.flyweight_v2_matvec.restype = ctypes.c_int
                lib.flyweight_v2_grouped_matvec.argtypes = [
                    ctypes.c_void_p, ctypes.c_char_p, _float_p,
                    ctypes.c_int32, _float_p, ctypes.c_int32, ctypes.c_int32,
                ]
                lib.flyweight_v2_grouped_matvec.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_attention.argtypes = [
                    _float_p, _float_p, _float_p, ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                    ctypes.c_float, _float_p,
                ]
                lib.flyweight_v2_deepseek4_attention.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_rope.argtypes = [
                    _float_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                    ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_int32,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    ctypes.c_int32,
                ]
                lib.flyweight_v2_deepseek4_rope.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_head.argtypes = [
                    _float_p, _float_p, _float_p, _float_p,
                    ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
                    _float_p, _float_p,
                ]
                lib.flyweight_v2_deepseek4_head.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_runtime_create.argtypes = [
                    ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p),
                ]
                lib.flyweight_v2_deepseek4_runtime_create.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_runtime_configure.argtypes = [
                    ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
                ]
                lib.flyweight_v2_deepseek4_runtime_configure.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_runtime_free.argtypes = [ctypes.c_void_p]
                lib.flyweight_v2_deepseek4_runtime_free.restype = None
                lib.flyweight_v2_deepseek4_runtime_reset.argtypes = [ctypes.c_void_p]
                lib.flyweight_v2_deepseek4_runtime_reset.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_forward.argtypes = [
                    ctypes.c_void_p, ctypes.c_uint32, _float_p,
                ]
                lib.flyweight_v2_deepseek4_forward.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_capture_layers.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
                ]
                lib.flyweight_v2_deepseek4_capture_layers.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_captured.argtypes = [
                    ctypes.c_void_p, _float_p, ctypes.c_uint64,
                ]
                lib.flyweight_v2_deepseek4_captured.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_lm_head.argtypes = [
                    ctypes.c_void_p, _float_p, ctypes.c_uint32,
                    _float_p, ctypes.c_uint64,
                ]
                lib.flyweight_v2_deepseek4_lm_head.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_prefill.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
                ]
                lib.flyweight_v2_deepseek4_prefill.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_forward_batch.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
                    _float_p, ctypes.c_uint64,
                ]
                lib.flyweight_v2_deepseek4_forward_batch.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_forward_batch_capture.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
                    _float_p, ctypes.c_uint64, _float_p, ctypes.c_uint64,
                ]
                lib.flyweight_v2_deepseek4_forward_batch_capture.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_snapshot.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
                lib.flyweight_v2_deepseek4_snapshot.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_restore.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                lib.flyweight_v2_deepseek4_restore.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_snapshot_free.argtypes = [ctypes.c_void_p]
                lib.flyweight_v2_deepseek4_runtime_info.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(_Deepseek4Info),
                ]
                lib.flyweight_v2_deepseek4_runtime_info.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_half_round_trip.argtypes = [ctypes.c_float]
                lib.flyweight_v2_deepseek4_half_round_trip.restype = ctypes.c_float
                lib.flyweight_v2_deepseek4_gather_block.argtypes = [
                    _float_p, _float_p, ctypes.c_int32, ctypes.c_int32,
                    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                    _float_p, _float_p, ctypes.POINTER(ctypes.c_int32),
                ]
                lib.flyweight_v2_deepseek4_gather_block.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_visible_keys.argtypes = [
                    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                    ctypes.c_int32, ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_int32),
                ]
                lib.flyweight_v2_deepseek4_visible_keys.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_runtime_gpu_attach.argtypes = [ctypes.c_void_p]
                lib.flyweight_v2_deepseek4_runtime_gpu_attach.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_runtime_gpu.argtypes = [
                    ctypes.c_void_p, ctypes.c_int32,
                ]
                lib.flyweight_v2_deepseek4_runtime_gpu.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_runtime_gpu_share.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p,
                ]
                lib.flyweight_v2_deepseek4_runtime_gpu_share.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_gpu_matvec_check.argtypes = [
                    ctypes.c_void_p, ctypes.c_char_p, _float_p, ctypes.c_int32,
                    ctypes.c_int32, _float_p, _float_p, ctypes.c_int32,
                    ctypes.c_int32, ctypes.POINTER(ctypes.c_double),
                ]
                lib.flyweight_v2_deepseek4_gpu_matvec_check.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_indexer_key.argtypes = [
                    ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                    _float_p, ctypes.c_int32,
                ]
                lib.flyweight_v2_deepseek4_indexer_key.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_indexer_scores.argtypes = [
                    _float_p, _float_p, _float_p, ctypes.c_int32, ctypes.c_int32,
                    ctypes.c_int32, _float_p,
                ]
                lib.flyweight_v2_deepseek4_indexer_scores.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_top_k.argtypes = [
                    _float_p, ctypes.c_int32, ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_uint8),
                ]
                lib.flyweight_v2_deepseek4_top_k.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_compress.argtypes = [
                    _float_p, _float_p, ctypes.c_int32, ctypes.c_int32, _float_p,
                ]
                lib.flyweight_v2_deepseek4_compress.restype = ctypes.c_int
                lib.flyweight_v2_expert_matvec.argtypes = [
                    ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, _float_p,
                    ctypes.c_int32, _float_p, ctypes.c_int32,
                ]
                lib.flyweight_v2_expert_matvec.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_router.argtypes = [
                    _float_p, _float_p, ctypes.c_int32, ctypes.c_int32,
                    ctypes.c_float, ctypes.c_float, ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int32), _float_p,
                ]
                lib.flyweight_v2_deepseek4_router.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_swiglu.argtypes = [
                    _float_p, _float_p, ctypes.c_int32, ctypes.c_float, _float_p,
                ]
                lib.flyweight_v2_deepseek4_swiglu.restype = ctypes.c_int
                lib.flyweight_v2_deepseek4_rms_norm.argtypes = [
                    _float_p, _float_p, ctypes.c_int32, ctypes.c_int32,
                    ctypes.c_float, _float_p,
                ]
                lib.flyweight_v2_deepseek4_rms_norm.restype = ctypes.c_int
                lib.flyweight_v2_qwen_validate.argtypes = [ctypes.c_void_p]
                lib.flyweight_v2_qwen_validate.restype = ctypes.c_int
                lib.flyweight_v2_qwen_tensor_role.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.POINTER(_TensorInfo),
                ]
                lib.flyweight_v2_qwen_tensor_role.restype = ctypes.c_int
                lib.flyweight_v2_qwen_layer_tensor.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_char_p,
                    ctypes.POINTER(_TensorInfo),
                ]
                lib.flyweight_v2_qwen_layer_tensor.restype = ctypes.c_int
                lib.flyweight_v2_qwen_embedding.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_uint64,
                ]
                lib.flyweight_v2_qwen_embedding.restype = ctypes.c_int
                lib.flyweight_v2_qwen_lm_head.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                ]
                lib.flyweight_v2_qwen_lm_head.restype = ctypes.c_int
                lib.flyweight_v2_qwen_token_text.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_char_p,
                    ctypes.c_uint64,
                ]
                lib.flyweight_v2_qwen_token_text.restype = ctypes.c_int
                lib.flyweight_v2_token_id.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_uint32),
                ]
                lib.flyweight_v2_token_id.restype = ctypes.c_int
                lib.flyweight_v2_tokenize.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_tokenize.restype = ctypes.c_int
                lib.flyweight_v2_tokenize_data.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_tokenize_data.restype = ctypes.c_int
                lib.flyweight_v2_tensor_read.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                ]
                lib.flyweight_v2_tensor_read.restype = ctypes.c_int
                lib.flyweight_v2_tensor_read_slice.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                ]
                lib.flyweight_v2_tensor_read_slice.restype = ctypes.c_int
                lib.flyweight_v2_tensor_view.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                lib.flyweight_v2_tensor_view.restype = ctypes.c_int
                lib.flyweight_v2_qwen_runtime_create.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_QwenRuntimeOptions),
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                lib.flyweight_v2_qwen_runtime_create.restype = ctypes.c_int
                lib.flyweight_v2_qwen_runtime_destroy.argtypes = [ctypes.c_void_p]
                lib.flyweight_v2_qwen_runtime_info.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_QwenRuntimeInfo),
                ]
                lib.flyweight_v2_qwen_runtime_info.restype = ctypes.c_int
                lib.flyweight_v2_qwen_runtime_layer_on_gpu.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                ]
                lib.flyweight_v2_qwen_runtime_layer_on_gpu.restype = ctypes.c_int
                lib.flyweight_v2_qwen_runtime_plan.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_PlacementPlan),
                ]
                lib.flyweight_v2_qwen_runtime_plan.restype = ctypes.c_int
                lib.flyweight_v2_qwen_runtime_reset.argtypes = [ctypes.c_void_p]
                lib.flyweight_v2_qwen_runtime_reset.restype = ctypes.c_int
                lib.flyweight_v2_qwen_runtime_cancel.argtypes = [ctypes.c_void_p]
                lib.flyweight_v2_qwen_runtime_cancel.restype = ctypes.c_int
                lib.flyweight_v2_qwen_runtime_dump_kv.argtypes = [
                    ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p,
                ]
                lib.flyweight_v2_qwen_runtime_dump_kv.restype = ctypes.c_int
                lib.flyweight_v2_qwen_prompt_cache_save.argtypes = [
                    ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_qwen_prompt_cache_save.restype = ctypes.c_int
                lib.flyweight_v2_qwen_prompt_cache_load.argtypes = [
                    ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_qwen_prompt_cache_load.restype = ctypes.c_int
                lib.flyweight_v2_qwen_imatrix_count.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_qwen_imatrix_count.restype = ctypes.c_int
                lib.flyweight_v2_qwen_imatrix_entry.argtypes = [
                    ctypes.c_void_p, ctypes.c_uint64,
                    ctypes.c_char_p, ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_float), ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64),
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_qwen_imatrix_entry.restype = ctypes.c_int
                lib.flyweight_v2_qwen_runtime_prepare.argtypes = [ctypes.c_void_p]
                lib.flyweight_v2_qwen_runtime_prepare.restype = ctypes.c_int
                lib.flyweight_v2_qwen_runtime_synchronize.argtypes = [ctypes.c_void_p]
                lib.flyweight_v2_qwen_runtime_synchronize.restype = ctypes.c_int
                lib.flyweight_v2_qwen_runtime_decode.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint32),
                ]
                lib.flyweight_v2_qwen_runtime_decode.restype = ctypes.c_int
                if hasattr(lib, "flyweight_v2_qwen_runtime_score"):
                    lib.flyweight_v2_qwen_runtime_score.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
                        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
                        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ]
                    lib.flyweight_v2_qwen_runtime_score.restype = ctypes.c_int
                lib.flyweight_v2_qwen_runtime_generate.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    _TokenCallback,
                    ctypes.c_void_p,
                ]
                lib.flyweight_v2_qwen_runtime_generate.restype = ctypes.c_int
                lib.flyweight_v2_qwen_task_submit.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_qwen_task_submit.restype = ctypes.c_int
                lib.flyweight_v2_qwen_task_submit_sampling.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_uint64,
                    ctypes.c_float,
                    ctypes.c_uint32,
                    ctypes.c_float,
                    ctypes.c_uint64,
                    ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_qwen_task_submit_sampling.restype = ctypes.c_int
                lib.flyweight_v2_qwen_task_submit_penalties.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_uint64,
                    ctypes.c_float,
                    ctypes.c_uint32,
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_uint32,
                    ctypes.c_uint64,
                    ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_qwen_task_submit_penalties.restype = ctypes.c_int
                lib.flyweight_v2_qwen_task_submit_grammar.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_uint64,
                    ctypes.c_float,
                    ctypes.c_uint32,
                    ctypes.c_float,
                    ctypes.c_float,  # min_p
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_uint32,
                    ctypes.c_uint64,
                    ctypes.c_uint32,
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_qwen_task_submit_grammar.restype = ctypes.c_int
                lib.flyweight_v2_qwen_task_submit_vision.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_uint64,
                    ctypes.c_float,
                    ctypes.c_uint32,
                    ctypes.c_float,
                    ctypes.c_float,  # min_p
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_uint32,
                    ctypes.c_uint64,
                    ctypes.c_uint32,
                    ctypes.c_char_p,
                    ctypes.POINTER(_QwenImage),
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_qwen_task_submit_vision.restype = ctypes.c_int
                # The vision entry point plus the shared-opening anchor; the
                # one task_submit uses, with or without images.
                lib.flyweight_v2_qwen_task_submit_anchored.argtypes = [
                    *lib.flyweight_v2_qwen_task_submit_vision.argtypes[:-1],
                    ctypes.c_uint64,  # anchor
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_qwen_task_submit_anchored.restype = ctypes.c_int
                lib.flyweight_v2_qwen_engine_step.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_QwenTaskEvent),
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_qwen_engine_step.restype = ctypes.c_int
                lib.flyweight_v2_qwen_engine_idle_maintenance.argtypes = [
                    ctypes.c_void_p,
                ]
                lib.flyweight_v2_qwen_engine_idle_maintenance.restype = ctypes.c_int
                lib.flyweight_v2_qwen_expert_profile_read.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_qwen_expert_profile_read.restype = ctypes.c_int
                lib.flyweight_v2_qwen_expert_profile_load.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_qwen_expert_profile_load.restype = ctypes.c_int
                lib.flyweight_v2_qwen_task_cancel.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                ]
                lib.flyweight_v2_qwen_task_cancel.restype = ctypes.c_int
                lib.flyweight_v2_qwen_task_error.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_char_p,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.flyweight_v2_qwen_task_error.restype = ctypes.c_int
                lib.flyweight_v2_gpu_probe.argtypes = [
                    ctypes.c_int32,
                    ctypes.POINTER(_GpuInfo),
                ]
                lib.flyweight_v2_gpu_probe.restype = ctypes.c_int
                lib.flyweight_v2_gpu_available.restype = ctypes.c_int
                lib.flyweight_backend_select.argtypes = [ctypes.c_int]
                lib.flyweight_backend_select.restype = ctypes.c_int
                lib.flyweight_backend_active.restype = ctypes.c_int
                lib.flyweight_v2_gpu_init.argtypes = [ctypes.c_int32]
                lib.flyweight_v2_gpu_init.restype = ctypes.c_int
                lib.flyweight_v2_gpu_compile.argtypes = [
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_char_p),
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_char_p,
                    ctypes.c_int32,
                ]
                lib.flyweight_v2_gpu_compile.restype = ctypes.c_int
                lib.flyweight_v2_memory_plan.argtypes = [
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.POINTER(_MemoryPlan),
                ]
                lib.flyweight_v2_memory_plan.restype = ctypes.c_int
                lib.flyweight_v2_gpu_rms_norm.argtypes = [
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_int32,
                    ctypes.c_float,
                    ctypes.c_int32,
                ]
                lib.flyweight_v2_gpu_rms_norm.restype = ctypes.c_int
                lib.flyweight_v2_gpu_q4_matvec.argtypes = [
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_int32,
                    ctypes.c_int32,
                ]
                lib.flyweight_v2_gpu_q4_matvec.restype = ctypes.c_int
                lib.flyweight_v2_gpu_dense_projection.argtypes = [
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_float,
                    ctypes.c_int32,
                ]
                lib.flyweight_v2_gpu_dense_projection.restype = ctypes.c_int
                lib.flyweight_v2_gpu_dense_residual.argtypes = [
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_float,
                    ctypes.c_int32,
                ]
                lib.flyweight_v2_gpu_dense_residual.restype = ctypes.c_int
                lib.flyweight_v2_gpu_attention.argtypes = [
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_float,
                ]
                lib.flyweight_v2_gpu_attention.restype = ctypes.c_int
                lib.flyweight_v2_gpu_decoder_attention_step.argtypes = [
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_float,
                    ctypes.c_int32,
                ]
                lib.flyweight_v2_gpu_decoder_attention_step.restype = ctypes.c_int
                lib.flyweight_v2_kv_cache_create.argtypes = [
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                lib.flyweight_v2_kv_cache_create.restype = ctypes.c_int
                lib.flyweight_v2_kv_cache_destroy.argtypes = [ctypes.c_void_p]
                lib.flyweight_v2_kv_cache_reset.argtypes = [ctypes.c_void_p]
                lib.flyweight_v2_kv_cache_reset.restype = ctypes.c_int
                lib.flyweight_v2_kv_cache_position.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int32),
                ]
                lib.flyweight_v2_kv_cache_position.restype = ctypes.c_int
                # cache, then exactly ten device pointers (input, norm_weights,
                # normalized, qkv_packed, qkv_scales, qkv, attention_output,
                # out_packed, out_scales, output): an eleventh entry here made
                # ctypes reject every call before it reached C.
                lib.flyweight_v2_gpu_decoder_attention_cached.argtypes = [
                    ctypes.c_void_p,
                    *([ctypes.c_uint64] * 10),
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_float,
                    ctypes.c_int32,
                ]
                lib.flyweight_v2_gpu_decoder_attention_cached.restype = ctypes.c_int
            except AttributeError as error:
                # A library in _native that predates a C API change fails
                # here with a bare ctypes AttributeError naming the missing
                # symbol. Say what that actually means: the checked-in
                # binaries go stale whenever the native API grows.
                raise V2Error(
                    f"native v2 library at {path} is out of date ({error}); "
                    "rebuild it with python -m flyweight.native_build"
                ) from error
            _cached_library = lib
            return lib
    # What to advise depends on whether there is a checkout to build from: an
    # installed copy has no `native/`, so the build command would fail on a
    # missing CMakeLists and send the reader in a circle.
    from .native_build import source_root

    if source_root() is not None:
        raise V2Error(
            f"the native runtime is not built ({root} holds no library). "
            "Build it with: python -m flyweight.native_build  "
            "(or reinstall with `pip install -e .`, which now builds it). "
            "Run `flyweight doctor` to check the toolchain first."
        )
    raise V2Error(
        f"the native runtime is missing from this install ({root} holds no "
        "library) and there are no sources beside it to build one from. "
        "Reinstall from a wheel that bundles the library, or from a clone."
    )


# int(*)(void* user, uint32_t processed, uint32_t total); non-zero aborts.
_BAILING_PROGRESS = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32
)


def _sample_natively(
    logits_buf: Any,
    vocabulary: int,
    config: Any,
    generated: Sequence[int] | None,
    generator: Any,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
    presence_penalty: float,
    frequency_penalty: float,
    repetition_penalty: float,
    penalty_window: int,
) -> tuple[int, Any]:
    """The numpy sampler's rules in the native library, for installs without
    numpy: walking a 262144-entry vocabulary in Python cost 9 ms a token."""
    import random

    lib = _library()
    sampler = lib.flyweight_v2_sample_logits
    if sampler.argtypes is None:
        sampler.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_float, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_double, ctypes.POINTER(ctypes.c_uint32),
        ]
        sampler.restype = ctypes.c_int
    source = logits_buf
    if (presence_penalty != 0.0 or frequency_penalty != 0.0 or repetition_penalty != 1.0) \
            and generated:
        source = (ctypes.c_float * vocabulary)()
        ctypes.memmove(source, logits_buf, vocabulary * ctypes.sizeof(ctypes.c_float))
        window = generated if penalty_window <= 0 else generated[-penalty_window:]
        counts: dict[int, int] = {}
        for t in window:
            if 0 <= t < vocabulary:
                counts[t] = counts.get(t, 0) + 1
        for t, count in counts.items():
            value = source[t]
            if repetition_penalty != 1.0:
                value = value / repetition_penalty if value > 0.0 else value * repetition_penalty
            value -= presence_penalty + frequency_penalty * count
            source[t] = value
    uniform = 0.0
    if temperature > 0.0:
        seed = getattr(config, "seed", None)
        if seed is not None:
            uniform = random.Random(seed).random()
        else:
            if generator is None:
                generator = random.Random()
            uniform = generator.random()
    token = ctypes.c_uint32()
    if sampler(source, vocabulary, temperature, max(0, top_k), top_p, min_p, uniform,
               ctypes.byref(token)) != 0:
        message = lib.flyweight_v2_last_error() or b"native sampling error"
        raise V2Error(message.decode("utf-8", "replace"))
    return int(token.value), generator


def _sample_from_logits_buffer(
    logits_buf: Any,
    vocabulary: int,
    config: Any = None,
    generated: Sequence[int] | None = None,
    generator: Any = None,
) -> tuple[int, Any]:
    temperature = float(getattr(config, "temperature", 0.0) or 0.0)
    top_k = int(getattr(config, "top_k", 0) or 0)
    top_p = float(getattr(config, "top_p", 0.0) or 0.0)
    min_p = float(getattr(config, "min_p", 0.0) or 0.0)
    presence_penalty = float(getattr(config, "presence_penalty", 0.0) or 0.0)
    frequency_penalty = float(getattr(config, "frequency_penalty", 0.0) or 0.0)
    repetition_penalty = float(getattr(config, "repetition_penalty", 1.0) or 1.0)
    penalty_window = int(getattr(config, "penalty_window", 0) or 0)

    if _numpy is None:
        return _sample_natively(
            logits_buf, vocabulary, config, generated, generator,
            temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
            presence_penalty=presence_penalty, frequency_penalty=frequency_penalty,
            repetition_penalty=repetition_penalty, penalty_window=penalty_window,
        )

    view = _numpy.frombuffer(logits_buf, dtype=_numpy.float32)

    has_penalties = (
        (presence_penalty != 0.0 or frequency_penalty != 0.0 or repetition_penalty != 1.0)
        and bool(generated)
    )
    if has_penalties:
        view = view.copy()
        history: Sequence[int] = generated or ()
        window = history if penalty_window <= 0 else history[-penalty_window:]
        if repetition_penalty != 1.0:
            for t in set(window):
                if 0 <= t < view.size:
                    val = view[t]
                    view[t] = val / repetition_penalty if val > 0.0 else val * repetition_penalty
        if presence_penalty != 0.0:
            for t in set(window):
                if 0 <= t < view.size:
                    view[t] -= presence_penalty
        if frequency_penalty != 0.0:
            import collections
            for t, count in collections.Counter(window).items():
                if 0 <= t < view.size:
                    view[t] -= frequency_penalty * count

    if temperature <= 0.0:
        return int(view.argmax()), generator

    if top_k > 0 and top_k < view.size:
        candidates = _numpy.argpartition(view, -top_k)[-top_k:]
    else:
        candidates = _numpy.arange(view.size)
        if 0.0 < top_p < 1.0:
            full = _numpy.exp((view - view.max()) / temperature)
            mass = full.sum()
            width = 256
            while width < view.size:
                prefix = _numpy.argpartition(view, -width)[-width:]
                if full[prefix].sum() >= top_p * mass:
                    candidates = prefix
                    break
                width *= 2
        elif 0.0 < min_p <= 1.0:
            # min_p keeps p >= min_p * p_max, i.e. exp((v - v_max) / T) >= min_p:
            # dropping the rest here spares sorting the whole vocabulary below,
            # 4 ms a token at 262144 entries, and leaves the same set.
            scaled = view.astype(_numpy.float32) / temperature
            candidates = _numpy.flatnonzero(_numpy.exp(scaled - scaled.max()) >= min_p)

    values = view[candidates].astype(_numpy.float32) / temperature
    values -= values.max()
    probabilities = _numpy.exp(values)
    total = probabilities.sum()
    if not _numpy.isfinite(total) or total <= 0.0:
        return int(candidates[int(_numpy.argmax(values))]), generator
    probabilities /= total

    order = _numpy.argsort(probabilities)[::-1]
    candidates = candidates[order]
    probabilities = probabilities[order]
    if 0.0 < top_p < 1.0:
        cumulative = _numpy.cumsum(probabilities)
        keep = int(_numpy.searchsorted(cumulative, top_p) + 1)
        candidates = candidates[:keep]
        probabilities = probabilities[:keep]
        probabilities = probabilities / probabilities.sum()
    if 0.0 < min_p <= 1.0 and probabilities.size > 1:
        keep = max(1, int(_numpy.count_nonzero(probabilities >= min_p * probabilities[0])))
        candidates = candidates[:keep]
        probabilities = probabilities[:keep]
        probabilities = probabilities / probabilities.sum()

    seed = getattr(config, "seed", None)
    if seed is not None:
        rng = _numpy.random.default_rng(seed)
    else:
        rng = generator
        if rng is None:
            rng = _numpy.random.default_rng()
        generator = rng
    return int(candidates[rng.choice(probabilities.size, p=probabilities)]), generator


class BailingRuntime:
    """Host execution for BailingMoE3 (Ling 3.0) checkpoints.

    Straightforward f32 CPU inference: correct rather than fast, and the thing
    the eventual quantized and GPU paths are checked against. Needs a model
    opened with ``FLYWEIGHT_HF_QUANT=F32``.

    The runtime owns a position: ``eval`` continues from wherever the last call
    left off, so a prompt is one call and each generated token is another.
    ``reset`` starts a new sequence.

    With ``slots > 1`` it owns that many independent sequences instead, each
    with its own position and caches. They run INTERLEAVED, not batched: one
    forward pass at a time, and the caller decides whose turn it is by naming a
    slot. What that buys is that a long prompt on one sequence stops blocking a
    decode on another. Every method defaults to slot 0, so a caller that has
    never heard of slots keeps the single-sequence runtime it always had.
    """

    def __init__(self, model: "V2Model", capacity: int = 4096, slots: int = 1):
        self._model = model
        self._lib = model._lib
        self._handle = ctypes.c_void_p()
        self._vocabulary = int(str(model.config["vocabulary_size"]))
        self._lib.flyweight_v2_bailing_create_slots.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p)
        ]
        self._lib.flyweight_v2_bailing_eval.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float)
        ]
        self._lib.flyweight_v2_bailing_eval_slot.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
        ]
        self._lib.flyweight_v2_bailing_reset_slot.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32
        ]
        self._check(
            self._lib.flyweight_v2_bailing_create_slots(
                model._handle, ctypes.c_uint32(capacity), ctypes.c_uint32(slots),
                ctypes.byref(self._handle)
            )
        )
        self._logits = (ctypes.c_float * self._vocabulary)()
        # Built on first unseeded sample and reused; see sample().
        self._generator: Any = None
        # Keeps the progress thunk alive for as long as the native side holds
        # its pointer; see set_progress.
        self._progress: Any = None
        self.uses_gpu = self._query_uses_gpu()
        self._slots = self._query_slot_count()

    @property
    def slot_count(self) -> int:
        """How many independent sequences this runtime holds."""
        return self._slots

    def _query_slot_count(self) -> int:
        entry = self._lib.flyweight_v2_bailing_slot_count
        entry.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        value = ctypes.c_uint32(0)
        self._check(entry(self._handle, ctypes.byref(value)))
        return int(value.value)

    def _query_uses_gpu(self) -> bool:
        """Whether creation actually got the device.

        Creation picks the GPU whenever there is one and falls back to the host
        silently, so the environment does not say which path this runtime is
        on -- only the runtime does.
        """
        try:
            entry = self._lib.flyweight_v2_bailing_uses_gpu
        except AttributeError:
            # An older shared library; the host path is the safe thing to claim.
            return False
        entry.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        value = ctypes.c_int(0)
        self._check(entry(self._handle, ctypes.byref(value)))
        return bool(value.value)

    def _check(self, status: int) -> None:
        if status:
            message = self._lib.flyweight_v2_last_error() or b"native v2 error"
            raise V2Error(message.decode(errors="replace"))

    def set_progress(self, callback: Any) -> None:
        """Watch a prompt as it is evaluated, and optionally stop it.

        `callback(processed, total)` runs once per internal tile -- every 128
        tokens -- and returning False abandons the call, which then raises. A
        prompt is otherwise one uninterruptible call that can run for minutes:
        nothing to report while it does, and no way to drop a request whose
        client has already gone. Pass None to clear.

        A library without the entry point gets the pre-progress behaviour --
        the watcher is never called and a prompt runs uninterruptible --
        rather than failing every generation over an optional report. The
        uses_gpu accessor above guards the same way; this one reached
        production without the guard, and the miss cost every BailingMoE3
        request a stream error.
        """
        try:
            entry = self._lib.flyweight_v2_bailing_set_progress
        except AttributeError:
            self._progress = None
            return
        entry.argtypes = [ctypes.c_void_p, _BAILING_PROGRESS, ctypes.c_void_p]
        if callback is None:
            self._progress = None
            self._check(entry(self._handle, _BAILING_PROGRESS(0), None))
            return

        def trampoline(_user, processed, total) -> int:
            try:
                return 0 if callback(int(processed), int(total)) is not False else 1
            except Exception:
                # A raising watcher must not unwind through the native frame.
                return 1

        # Held on the runtime: the native side keeps the pointer, and a
        # collected thunk would be a call into freed memory.
        self._progress = _BAILING_PROGRESS(trampoline)
        self._check(entry(self._handle, self._progress, None))

    def _eval_into_buffer(self, tokens: Sequence[int], slot: int = 0) -> None:
        if not tokens:
            raise ValueError("eval needs at least one token")
        buffer = (ctypes.c_uint32 * len(tokens))(*tokens)
        # Slot 0 goes through the original entry point rather than through the
        # slot-taking one it now aliases. They do the same thing; calling both
        # is what keeps the alias covered, since every existing caller is a
        # slot-0 caller and would otherwise leave it untested.
        if slot == 0:
            self._check(
                self._lib.flyweight_v2_bailing_eval(
                    self._handle, buffer, ctypes.c_uint32(len(tokens)), self._logits
                )
            )
            return
        self._check(
            self._lib.flyweight_v2_bailing_eval_slot(
                self._handle, ctypes.c_uint32(slot), buffer,
                ctypes.c_uint32(len(tokens)), self._logits
            )
        )

    def eval(self, tokens: Sequence[int], slot: int = 0) -> Any:
        """Advance by `tokens` and return the logits for the last one.

        Returns a numpy array when numpy is available and a list otherwise.
        The distinction matters: converting this vocabulary (157k floats) to a
        Python list costs ~7 ms, which was larger than the entire GPU forward
        pass it was reporting on.
        """
        self._eval_into_buffer(tokens, slot)
        if _numpy is not None:
            # Copy: the buffer is reused by the next call, so handing back a
            # view would alias.
            return _numpy.frombuffer(self._logits, dtype=_numpy.float32).copy()
        return list(self._logits)

    def reset(self, slot: int = 0) -> None:
        if slot == 0:
            self._check(self._lib.flyweight_v2_bailing_reset(self._handle))
            return
        self._check(
            self._lib.flyweight_v2_bailing_reset_slot(
                self._handle, ctypes.c_uint32(slot)
            )
        )

    @property
    def mtp_available(self) -> bool:
        """Whether the checkpoint carries a nextn draft block."""
        entry = self._lib.flyweight_v2_bailing_mtp_available
        entry.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        entry.restype = ctypes.c_int
        out = ctypes.c_int()
        self._check(entry(self._handle, ctypes.byref(out)))
        return bool(out.value)

    def mtp_round(self, next_token: int, wanted: int = 4, slot: int = 0) -> list[int]:
        """One speculative draft-and-verify round; returns the committed tokens.

        ``next_token`` must not have been evaluated yet, and the last returned
        token is the next round's ``next_token``. Needs a preceding host-path
        ``eval`` to seed the draft's conditioning hidden. Greedy: the returned
        tokens are the target's argmax outputs, so drafting quality moves the
        acceptance rate, never the text.
        """
        entry = self._lib.flyweight_v2_bailing_mtp_round
        entry.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        entry.restype = ctypes.c_int
        produced = (ctypes.c_uint32 * 8)()
        count = ctypes.c_uint32()
        self._check(entry(self._handle, ctypes.c_uint32(slot),
                          ctypes.c_uint32(next_token), ctypes.c_uint32(wanted),
                          produced, ctypes.byref(count)))
        return [int(produced[index]) for index in range(count.value)]

    @property
    def mtp_stats(self) -> dict[str, int]:
        """Lifetime draft/accept/reject counters for the speculative path."""
        entry = self._lib.flyweight_v2_bailing_mtp_stats
        entry.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ]
        entry.restype = ctypes.c_int
        drafted = ctypes.c_uint64()
        accepted = ctypes.c_uint64()
        rejected = ctypes.c_uint64()
        self._check(entry(self._handle, ctypes.byref(drafted),
                          ctypes.byref(accepted), ctypes.byref(rejected)))
        return {
            "drafted": int(drafted.value),
            "accepted": int(accepted.value),
            "rejected": int(rejected.value),
        }

    def save_state(self, slot: int = 0) -> bytes:
        """The live sequence's cache, so it can be restored instead of re-run.

        Sized by the tokens the runtime actually holds, not by its capacity: a
        32-token side-call snapshots a few hundred kilobytes.
        """
        if slot == 0:
            save = self._lib.flyweight_v2_bailing_cache_save
            save.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64),
            ]
            leading: tuple = (self._handle,)
        else:
            save = self._lib.flyweight_v2_bailing_cache_save_slot
            save.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
                ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64),
            ]
            leading = (self._handle, ctypes.c_uint32(slot))
        # Two calls: the first asks how big the snapshot is and deliberately
        # touches nothing else, the second fills a buffer of that size.
        length = ctypes.c_uint64()
        self._check(save(*leading, None, 0, ctypes.byref(length)))
        buffer = ctypes.create_string_buffer(length.value)
        self._check(save(*leading, buffer, length.value, ctypes.byref(length)))
        return buffer.raw[: length.value]

    def load_state(self, snapshot: bytes, slot: int = 0) -> None:
        """Restore a sequence saved by ``save_state``."""
        if slot == 0:
            load = self._lib.flyweight_v2_bailing_cache_load
            load.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
            self._check(load(self._handle, snapshot, len(snapshot)))
            return
        load = self._lib.flyweight_v2_bailing_cache_load_slot
        load.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64
        ]
        self._check(
            load(self._handle, ctypes.c_uint32(slot), snapshot, len(snapshot))
        )

    def eval_into(self, tokens: Sequence[int], slot: int = 0) -> None:
        """Advance the caches, leaving the logits in the internal buffer.

        The server path never wants the logits as Python objects -- it samples
        from them and discards them -- and materializing 157k floats per token
        costs more than the model does.
        """
        self._eval_into_buffer(tokens, slot)



    def sample(
        self, config: Any = None, generated: Sequence[int] | None = None
    ) -> int:
        """Pick the next token from the logits currently in the buffer.

        Greedy when no temperature is set. Sampling runs on the ctypes buffer
        through numpy rather than a Python list, for the same reason as above.
        """
        token, self._generator = _sample_from_logits_buffer(
            self._logits,
            self._vocabulary,
            config,
            generated=generated,
            generator=self._generator,
        )
        return token

    def generate(
        self,
        tokens: Sequence[int],
        max_tokens: int = 32,
        stop: Sequence[int] | None = None,
    ) -> list[int]:
        """Greedy decode. Returns only the generated ids, not the prompt."""
        terminators = set(stop or ())
        produced: list[int] = []
        # The prompt goes through in one call; every step after is one token,
        # which is what makes the caches worth having.
        #
        # The argmax runs over the ctypes buffer directly rather than a copy:
        # a Python-level max() over 157k logits costs ~2 ms and the copy ~7 ms,
        # which together dwarfed the model.
        step = tokens
        for _ in range(max_tokens):
            self._eval_into_buffer(step)
            if _numpy is not None:
                view = _numpy.frombuffer(self._logits, dtype=_numpy.float32)
                best = int(view.argmax())
            else:
                best = max(range(self._vocabulary), key=self._logits.__getitem__)
            produced.append(best)
            if best in terminators:
                break
            step = [best]
        return produced

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle:
            self._lib.flyweight_v2_bailing_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "BailingRuntime":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_RAON_PROGRESS = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32
)


# Raon-1's MLA cache holds one normalized latent per position that serves as
# both key and value, so it takes a single storage type, and only the float
# ones: the quantized KV types grade keys and values separately and have not
# been measured on a shared latent. `auto` is f16, llama.cpp's default cache
# type for this model.
class _Mistral5Options(ctypes.Structure):
    _fields_ = [
        ("context_limit", ctypes.c_uint32),
        ("slots", ctypes.c_uint32),
        ("device", ctypes.c_int32),
        ("device_mode", ctypes.c_int32),
        ("chunk_tokens", ctypes.c_uint32),
        ("image_max_tokens", ctypes.c_uint32),
        ("expert_cache_bytes", ctypes.c_uint64),
        ("cache_type_k", ctypes.c_int32),
        ("cache_type_v", ctypes.c_int32),
        ("vision_model", ctypes.c_void_p),
        ("draft", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _Mistral5Stats(ctypes.Structure):
    _fields_ = [
        ("vocabulary", ctypes.c_uint32),
        ("uses_gpu", ctypes.c_uint32),
        ("chunk_tokens", ctypes.c_uint32),
        ("expert_slots", ctypes.c_uint32),
        ("expert_total", ctypes.c_uint32),
        ("hidden", ctypes.c_uint32),
        ("dense_bytes", ctypes.c_uint64),
        ("sequence_bytes", ctypes.c_uint64),
        ("expert_cache_bytes", ctypes.c_uint64),
        ("expert_hits", ctypes.c_uint64),
        ("expert_misses", ctypes.c_uint64),
        ("expert_uploads", ctypes.c_uint64),
        ("image_max_tokens", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("vision_bytes", ctypes.c_uint64),
    ]


MISTRAL5_CACHE_TYPES = ("f32", "f16", "bf16", "q8_0", "turbo3", "turbo4")


def is_mistral5_folder(path: "str | Path | None") -> bool:
    """Mistral's own checkpoint folder (params.json beside the shards):
    what ``--mmproj`` names to give a Mistral 5 GGUF its vision tower."""
    return path is not None and Path(path).is_dir() and (Path(path) / "params.json").is_file()


def mistral5_has_vision(model: "V2Model") -> bool:
    return any(tensor.get("name") == "v.patch_embd.weight" for tensor in model.tensors())


def open_mistral5_vision(
    model: "V2Model", mmproj: "str | Path | None"
) -> "tuple[bool, V2Model | None]":
    """Where a Mistral 5 runtime's vision tower comes from: (tower available,
    a separate model to read it from). The text checkpoint's own tensors when
    it has them (Mistral's folder); else Mistral's folder by ``--mmproj``,
    since the GGUFs published so far carry no tower."""
    if mmproj is None:
        return mistral5_has_vision(model), None
    if not is_mistral5_folder(mmproj):
        raise V2Error(f"--mmproj for Mistral 5 is Mistral's checkpoint folder "
                      f"(with params.json), not {mmproj}")
    source = V2Model(mmproj)
    try:
        if not mistral5_has_vision(source):
            raise V2Error(f"{mmproj} has no vision tower")
        if str(source.info["architecture"]) != "mistral5":
            raise V2Error(f"{mmproj} is not a Mistral 5 checkpoint")
    except BaseException:
        source.close()
        raise
    return True, source


def mistral5_cache_types(
    cache_type_k: str | None, cache_type_v: str | None, capacity: int
) -> tuple[str, str]:
    """The attention cache types Mistral 5 and Dory 2.0 give a --cache-type-k/v pair.

    ``auto`` leaves f16 for q8_0 above 32K tokens, as it does for the other
    models; every other type is stored as asked.
    """
    auto = "q8_0" if capacity > 32768 else "f16"
    key, value = (auto if name == "auto" else name
                  for name in (cache_type_k or "f16", cache_type_v or "f16"))
    return key, value


class Mistral5Runtime:
    """Execution for Mistral 5 ("NemoChonk") checkpoints.

    Holds ``slots`` independent sequences. The recurrent state, the attention
    caches and the routed-expert cache are native; a sequence can be saved and
    restored whole, which is what prefix reuse needs on a model whose state
    cannot be rewound. The interface mirrors ``BailingRuntime`` so the shared
    streaming engine can drive it.
    """

    _DEVICE_MODES = {"auto": 0, "cpu": 1, "gpu": 2}
    # A guess is checked from this probability on: below it the second row
    # costs more time than the words it wins.
    DRAFT_MIN_CHANCE = 0.7
    # In one-token steps, as measured on an RTX 5070 Ti Laptop: a guess, and
    # the second row of a pass. Where they add up to more than the guesses
    # win, drafting rests for a while.
    _GUESS_COST, _CHECK_COST = 0.1, 0.45
    _DRAFT_MEMORY, _DRAFT_REST = 32, 64

    def __init__(
        self, model: "V2Model", capacity: int = 4096, slots: int = 1, *,
        device: int = 0, mode: str = "auto", chunk_tokens: int = 0,
        expert_cache_bytes: int = 0, cache_type_k: str = "f16", cache_type_v: str = "f16",
        image_max_tokens: int = 0, vision_model: "V2Model | None" = None,
        draft: bool = False,
    ):
        if mode not in self._DEVICE_MODES:
            raise ValueError(f"mode must be one of {sorted(self._DEVICE_MODES)}")
        if not {cache_type_k, cache_type_v} <= set(MISTRAL5_CACHE_TYPES):
            raise ValueError("cache_type_k/v must be one of " + ", ".join(MISTRAL5_CACHE_TYPES))
        self._model = model
        self._lib = lib = model._lib
        self._handle = ctypes.c_void_p()
        u32, u64, handle = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p
        signatures: tuple[tuple[Any, list[Any]], ...] = (
            (lib.flyweight_v2_mistral5_create, [
                handle, ctypes.POINTER(_Mistral5Options), ctypes.POINTER(handle)]),
            (lib.flyweight_v2_mistral5_reset, [handle, u32]),
            (lib.flyweight_v2_mistral5_position, [handle, u32, ctypes.POINTER(u32)]),
            (lib.flyweight_v2_mistral5_eval, [
                handle, u32, ctypes.POINTER(u32), u32, ctypes.POINTER(ctypes.c_float)]),
            (lib.flyweight_v2_mistral5_encode_image, [
                handle, ctypes.c_void_p, u32, u32, ctypes.c_void_p]),
            (lib.flyweight_v2_mistral5_eval_embedded, [
                handle, u32, ctypes.POINTER(u32), u32, ctypes.POINTER(u32), ctypes.c_void_p, u32,
                ctypes.POINTER(ctypes.c_float)]),
            (lib.flyweight_v2_mistral5_state_size, [handle, u32, ctypes.POINTER(u64)]),
            (lib.flyweight_v2_mistral5_state_save, [handle, u32, ctypes.c_void_p, u64]),
            (lib.flyweight_v2_mistral5_state_load, [handle, u32, ctypes.c_char_p, u64]),
            (lib.flyweight_v2_mistral5_stats, [handle, ctypes.POINTER(_Mistral5Stats)]),
            (lib.flyweight_v2_mistral5_drafts, [handle]),
            (lib.flyweight_v2_mistral5_guess, [
                handle, u32, u32, ctypes.POINTER(u32), ctypes.POINTER(ctypes.c_float)]),
            (lib.flyweight_v2_mistral5_eval_pair, [
                handle, u32, ctypes.POINTER(u32), ctypes.POINTER(ctypes.c_float)]),
            (lib.flyweight_v2_mistral5_take_back, [handle, u32]),
        )
        for function, arguments in signatures:
            function.argtypes = arguments
            function.restype = ctypes.c_int
        self._lib.flyweight_v2_mistral5_destroy.argtypes = [handle]
        self._lib.flyweight_v2_mistral5_destroy.restype = None
        options = _Mistral5Options(
            context_limit=int(capacity), slots=max(1, int(slots)), device=int(device),
            device_mode=self._DEVICE_MODES[mode], chunk_tokens=int(chunk_tokens),
            expert_cache_bytes=int(expert_cache_bytes),
            cache_type_k=CACHE_TYPE_CODES[cache_type_k],
            cache_type_v=CACHE_TYPE_CODES[cache_type_v],
            image_max_tokens=max(0, int(image_max_tokens)),
            vision_model=vision_model._handle.value if vision_model is not None else None,
            draft=int(bool(draft)),
        )
        # The tower reads its tensors from this model for as long as it runs.
        self._vision_model = vision_model
        self._check(self._lib.flyweight_v2_mistral5_create(
            model._handle, ctypes.byref(options), ctypes.byref(self._handle)))
        stats = self.stats
        self._vocabulary = int(stats["vocabulary"])
        self._chunk = int(stats["chunk_tokens"])
        # Two rows, for a token and the guess behind it; `_logits` is the one
        # to sample from.
        self._pair = (ctypes.c_float * (2 * self._vocabulary))()
        self._rows = tuple(
            (ctypes.c_float * self._vocabulary).from_buffer(
                self._pair, row * self._vocabulary * ctypes.sizeof(ctypes.c_float))
            for row in (0, 1))
        self._logits = self._rows[0]
        # Whether an attached draft block guesses the next token.
        self.drafts = bool(draft) and bool(
            self._lib.flyweight_v2_mistral5_drafts(self._handle))
        self._draft_gain, self._draft_rest = 0.0, 0
        self._generator: Any = None
        self._progress: Any = None
        self.slot_count = max(1, int(slots))
        # What the attention cache holds; the host has no other type than f32.
        self.cache_types = (
            (cache_type_k, cache_type_v) if stats["uses_gpu"] else ("f32", "f32"))

    def _check(self, status: int) -> None:
        if status:
            message = self._lib.flyweight_v2_last_error() or b"native mistral5 error"
            raise V2Error(message.decode(errors="replace"))

    @property
    def stats(self) -> dict[str, int]:
        out = _Mistral5Stats()
        self._check(self._lib.flyweight_v2_mistral5_stats(self._handle, ctypes.byref(out)))
        return {name: int(getattr(out, name)) for name, _ in out._fields_ if name != "reserved"}

    @property
    def uses_gpu(self) -> bool:
        return bool(self._handle) and bool(self.stats["uses_gpu"])

    def position(self, slot: int = 0) -> int:
        out = ctypes.c_uint32()
        self._check(self._lib.flyweight_v2_mistral5_position(
            self._handle, slot, ctypes.byref(out)))
        return int(out.value)

    def set_progress(self, callback: Any) -> None:
        self._progress = callback

    def eval_into(
        self, tokens: Sequence[int], slot: int = 0,
        embedded: "tuple[Sequence[int], Any] | None" = None,
    ) -> None:
        """Append tokens. `embedded`, (positions, rows), puts rows of the
        model's hidden width (float32, row-major, anything with the buffer
        protocol) in place of the embeddings of the tokens at those ascending
        positions: an image's rows from the vision tower."""
        if not tokens:
            raise ValueError("eval needs at least one token")
        total = len(tokens)
        positions: list[int] = []
        rows: Any = None
        width = 0
        if embedded is not None and len(embedded[0]):
            positions = [int(p) for p in embedded[0]]
            if any(b <= a for a, b in zip(positions, positions[1:])) or positions[-1] >= total \
                    or positions[0] < 0:
                raise ValueError("embedded positions must ascend within the tokens")
            view = memoryview(embedded[1]).cast("B")
            if view.nbytes % (4 * len(positions)):
                raise ValueError("embedded rows do not split into one row per position")
            width = view.nbytes // (4 * len(positions))
            if width != self.hidden_size:
                raise ValueError(f"embedded rows are {width} wide, the model needs "
                                 f"{self.hidden_size}")
            rows = (ctypes.c_uint8 * view.nbytes).from_buffer_copy(view)
        # One native call per chunk when someone is watching, so a long prompt
        # reports as it goes and can be abandoned between chunks.
        step = self._chunk if self._progress is not None and self._chunk else total
        taken = 0
        for offset in range(0, total, step):
            piece = tokens[offset : offset + step]
            end = offset + len(piece)
            buffer = (ctypes.c_uint32 * len(piece))(*piece)
            logits = self._logits if end == total else None
            here = taken
            while taken < len(positions) and positions[taken] < end:
                taken += 1
            if taken > here:
                at = (ctypes.c_uint32 * (taken - here))(*(p - offset for p in positions[here:taken]))
                self._check(self._lib.flyweight_v2_mistral5_eval_embedded(
                    self._handle, slot, buffer, len(piece), at,
                    ctypes.addressof(rows) + here * width * 4, taken - here, logits))
            else:
                self._check(self._lib.flyweight_v2_mistral5_eval(
                    self._handle, slot, buffer, len(piece), logits))
            if self._progress is not None and self._progress(end, total) is False:
                raise V2Error("prefill cancelled")

    def guess(self, token: int, slot: int = 0) -> tuple[int, float]:
        """The likeliest token behind `token`, which is about to follow the
        slot's last one, and its probability. Once after each evaluation."""
        found, chance = ctypes.c_uint32(), ctypes.c_float()
        self._check(self._lib.flyweight_v2_mistral5_guess(
            self._handle, slot, token, ctypes.byref(found), ctypes.byref(chance)))
        return int(found.value), float(chance.value)

    def eval_pair(self, token: int, guess: int, slot: int = 0) -> None:
        """Append `token` and a guess behind it. `sample` reads the row behind
        `token`; `keep_guess` or `take_back` has to follow."""
        self._check(self._lib.flyweight_v2_mistral5_eval_pair(
            self._handle, slot, (ctypes.c_uint32 * 2)(token, guess), self._pair))
        self._logits = self._rows[0]

    def keep_guess(self) -> None:
        """The guess was right: `sample` reads the row behind it."""
        self._logits = self._rows[1]

    def take_back(self, slot: int = 0) -> None:
        """The guess was wrong: the slot is as if only `token` had been read."""
        self._check(self._lib.flyweight_v2_mistral5_take_back(self._handle, slot))

    def advance(
        self, token: int, choose: "Callable[[], int]", slot: int = 0, *,
        room: int = 2, avoid: "Container[int]" = (),
    ) -> list[int]:
        """Append `token` and return what `choose` picks behind it: one token,
        or two where a guess held. All but the last returned are evaluated.

        `choose` samples as it would without drafting, so a guess only decides
        how much one pass yields. `room` is how many tokens may still come, and
        a guess in `avoid` (tokens that end the reply) is not tried."""
        guess, chance, tried = 0, 0.0, False
        if self.drafts and room >= 2:
            if self._draft_rest:
                self._draft_rest -= 1
            else:
                guess, chance = self.guess(token, slot)
                tried = True
        if not tried or chance < self.DRAFT_MIN_CHANCE or guess in avoid:
            self.eval_into([token], slot)
            if tried:
                self._count_draft(-self._GUESS_COST)
            return [choose()]
        self.eval_pair(token, guess, slot)
        first = choose()
        if first != guess:
            self.take_back(slot)
            self._count_draft(-self._GUESS_COST - self._CHECK_COST)
            return [first]
        self._count_draft(1.0 - self._GUESS_COST - self._CHECK_COST)
        self.keep_guess()
        return [first, choose()]

    def _count_draft(self, gain: float) -> None:
        self._draft_gain += (gain - self._draft_gain) / self._DRAFT_MEMORY
        if self._draft_gain < -self._GUESS_COST / 2:
            self._draft_gain, self._draft_rest = 0.0, self._DRAFT_REST

    @property
    def hidden_size(self) -> int:
        return int(self.stats["hidden"])

    def encode_image(self, pixels: Any, height: int, width: int) -> Any:
        """The vision tower: pixels [height][width][3] (float32, normalized,
        sides multiples of 28) -> (height / 28) * (width / 28) rows of the
        hidden width, float32, for ``eval``'s ``embedded``."""
        view = memoryview(pixels).cast("B")
        if view.nbytes != 3 * height * width * 4:
            raise ValueError("pixels must be float32 [height][width][3]")
        source = (ctypes.c_uint8 * view.nbytes).from_buffer_copy(view)
        count = (height // 28) * (width // 28) * self.hidden_size
        rows = (ctypes.c_float * count)()
        self._check(self._lib.flyweight_v2_mistral5_encode_image(
            self._handle, ctypes.addressof(source), height, width, ctypes.addressof(rows)))
        if _numpy is not None:
            return _numpy.frombuffer(rows, dtype=_numpy.float32).reshape(-1, self.hidden_size).copy()
        return rows

    def eval(self, tokens: Sequence[int], slot: int = 0,
             embedded: "tuple[Sequence[int], Any] | None" = None) -> Any:
        self.eval_into(tokens, slot, embedded)
        if _numpy is not None:
            return _numpy.frombuffer(self._logits, dtype=_numpy.float32).copy()
        return list(self._logits)

    def sample(
        self, config: Any = None, generated: Sequence[int] | None = None
    ) -> int:
        token, self._generator = _sample_from_logits_buffer(
            self._logits, self._vocabulary, config,
            generated=generated, generator=self._generator,
        )
        return token

    def reset(self, slot: int = 0) -> None:
        self._check(self._lib.flyweight_v2_mistral5_reset(self._handle, slot))

    def save_state(self, slot: int = 0) -> bytes:
        size = ctypes.c_uint64()
        self._check(self._lib.flyweight_v2_mistral5_state_size(
            self._handle, slot, ctypes.byref(size)))
        buffer = ctypes.create_string_buffer(size.value)
        self._check(self._lib.flyweight_v2_mistral5_state_save(
            self._handle, slot, buffer, size.value))
        return buffer.raw

    def load_state(self, snapshot: bytes, slot: int = 0) -> None:
        self._check(self._lib.flyweight_v2_mistral5_state_load(
            self._handle, slot, snapshot, len(snapshot)))

    def close(self) -> None:
        if self._handle:
            self._lib.flyweight_v2_mistral5_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "Mistral5Runtime":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class _Dory2Options(ctypes.Structure):
    _fields_ = [
        ("context_limit", ctypes.c_uint32),
        ("slots", ctypes.c_uint32),
        ("device", ctypes.c_int32),
        ("device_mode", ctypes.c_int32),
        ("loops", ctypes.c_uint32),
        ("chunk_tokens", ctypes.c_uint32),
        ("cache_type_k", ctypes.c_int32),
        ("cache_type_v", ctypes.c_int32),
    ]


class _Dory2Stats(ctypes.Structure):
    _fields_ = [
        ("vocabulary", ctypes.c_uint32),
        ("uses_gpu", ctypes.c_uint32),
        ("chunk_tokens", ctypes.c_uint32),
        ("hidden", ctypes.c_uint32),
        ("loops", ctypes.c_uint32),
        ("max_loops", ctypes.c_uint32),
        ("dense_bytes", ctypes.c_uint64),
        ("sequence_bytes", ctypes.c_uint64),
    ]


class Dory2Runtime:
    """Execution for Nemotron-Labs Dory 2.0 checkpoints.

    ``loops`` is how many times the recurrent layers run per token: more loops
    think harder and cost proportionally more time and attention cache. 0 takes
    the checkpoint's own count. Holds ``slots`` independent sequences; the
    interface mirrors ``BailingRuntime`` so the shared streaming engine can
    drive it.
    """

    _DEVICE_MODES = {"auto": 0, "cpu": 1, "gpu": 2}

    def __init__(
        self, model: "V2Model", capacity: int = 4096, slots: int = 1, *,
        loops: int = 0, device: int = 0, mode: str = "auto", chunk_tokens: int = 0,
        cache_type_k: str = "f16", cache_type_v: str = "f16",
    ):
        if mode not in self._DEVICE_MODES:
            raise ValueError(f"mode must be one of {sorted(self._DEVICE_MODES)}")
        if not {cache_type_k, cache_type_v} <= set(MISTRAL5_CACHE_TYPES):
            raise ValueError("cache_type_k/v must be one of " + ", ".join(MISTRAL5_CACHE_TYPES))
        if loops < 0:
            raise ValueError("loops must not be negative")
        self._model = model
        self._lib = lib = model._lib
        self._handle = ctypes.c_void_p()
        u32, u64, handle = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p
        signatures: tuple[tuple[Any, list[Any]], ...] = (
            (lib.flyweight_v2_dory2_create, [
                handle, ctypes.POINTER(_Dory2Options), ctypes.POINTER(handle)]),
            (lib.flyweight_v2_dory2_reset, [handle, u32]),
            (lib.flyweight_v2_dory2_position, [handle, u32, ctypes.POINTER(u32)]),
            (lib.flyweight_v2_dory2_eval, [
                handle, u32, ctypes.POINTER(u32), u32, ctypes.POINTER(ctypes.c_float)]),
            (lib.flyweight_v2_dory2_state_size, [handle, u32, ctypes.POINTER(u64)]),
            (lib.flyweight_v2_dory2_state_save, [handle, u32, ctypes.c_void_p, u64]),
            (lib.flyweight_v2_dory2_state_load, [handle, u32, ctypes.c_char_p, u64]),
            (lib.flyweight_v2_dory2_stats, [handle, ctypes.POINTER(_Dory2Stats)]),
        )
        for function, arguments in signatures:
            function.argtypes = arguments
            function.restype = ctypes.c_int
        lib.flyweight_v2_dory2_destroy.argtypes = [handle]
        lib.flyweight_v2_dory2_destroy.restype = None
        options = _Dory2Options(
            context_limit=int(capacity), slots=max(1, int(slots)), device=int(device),
            device_mode=self._DEVICE_MODES[mode], loops=int(loops),
            chunk_tokens=int(chunk_tokens),
            cache_type_k=CACHE_TYPE_CODES[cache_type_k],
            cache_type_v=CACHE_TYPE_CODES[cache_type_v],
        )
        self._check(lib.flyweight_v2_dory2_create(
            model._handle, ctypes.byref(options), ctypes.byref(self._handle)))
        stats = self.stats
        self._vocabulary = stats["vocabulary"]
        self._chunk = stats["chunk_tokens"]
        self._logits = (ctypes.c_float * self._vocabulary)()
        self._generator: Any = None
        self._progress: Any = None
        self.slot_count = max(1, int(slots))
        # What the attention cache holds; the host has no other type than f32.
        self.cache_types = (
            (cache_type_k, cache_type_v) if stats["uses_gpu"] else ("f32", "f32"))

    def _check(self, status: int) -> None:
        if status:
            message = self._lib.flyweight_v2_last_error() or b"native dory2 error"
            raise V2Error(message.decode(errors="replace"))

    @property
    def stats(self) -> dict[str, int]:
        out = _Dory2Stats()
        self._check(self._lib.flyweight_v2_dory2_stats(self._handle, ctypes.byref(out)))
        return {name: int(getattr(out, name)) for name, _ in out._fields_}

    @property
    def uses_gpu(self) -> bool:
        return bool(self._handle) and bool(self.stats["uses_gpu"])

    def position(self, slot: int = 0) -> int:
        out = ctypes.c_uint32()
        self._check(self._lib.flyweight_v2_dory2_position(self._handle, slot, ctypes.byref(out)))
        return int(out.value)

    def set_progress(self, callback: Any) -> None:
        self._progress = callback

    def eval_into(self, tokens: Sequence[int], slot: int = 0) -> None:
        if not tokens:
            raise ValueError("eval needs at least one token")
        total = len(tokens)
        # One native call per chunk when someone is watching, so a long prompt
        # reports as it goes and can be abandoned between chunks.
        step = self._chunk if self._progress is not None and self._chunk else total
        for offset in range(0, total, step):
            piece = tokens[offset : offset + step]
            end = offset + len(piece)
            buffer = (ctypes.c_uint32 * len(piece))(*piece)
            self._check(self._lib.flyweight_v2_dory2_eval(
                self._handle, slot, buffer, len(piece), self._logits if end == total else None))
            if self._progress is not None and self._progress(end, total) is False:
                raise V2Error("prefill cancelled")

    def eval(self, tokens: Sequence[int], slot: int = 0) -> Any:
        self.eval_into(tokens, slot)
        if _numpy is not None:
            return _numpy.frombuffer(self._logits, dtype=_numpy.float32).copy()
        return list(self._logits)

    def sample(self, config: Any = None, generated: Sequence[int] | None = None) -> int:
        token, self._generator = _sample_from_logits_buffer(
            self._logits, self._vocabulary, config,
            generated=generated, generator=self._generator,
        )
        return token

    def reset(self, slot: int = 0) -> None:
        self._check(self._lib.flyweight_v2_dory2_reset(self._handle, slot))

    def save_state(self, slot: int = 0) -> bytes:
        size = ctypes.c_uint64()
        self._check(self._lib.flyweight_v2_dory2_state_size(self._handle, slot, ctypes.byref(size)))
        buffer = ctypes.create_string_buffer(size.value)
        self._check(self._lib.flyweight_v2_dory2_state_save(self._handle, slot, buffer, size.value))
        return buffer.raw

    def load_state(self, snapshot: bytes, slot: int = 0) -> None:
        self._check(self._lib.flyweight_v2_dory2_state_load(
            self._handle, slot, snapshot, len(snapshot)))

    def close(self) -> None:
        if self._handle:
            self._lib.flyweight_v2_dory2_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "Dory2Runtime":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


RAON_CACHE_TYPES = ("f32", "f16", "bf16")


class Inkling2Runtime:
    """Execution for Inkling 2 (inkling2) checkpoints.

    Native execution owns the KV cache, the looped-layer convolution state and
    the block/message banks. Prefill is a sequence of single-token steps, so a
    long prompt costs one forward per token. The interface mirrors
    ``BailingRuntime`` so the shared streaming engine can drive it.
    """

    def __init__(self, model: "V2Model", capacity: int = 4096, slots: int = 1):
        self._model = model
        self._lib = model._lib
        self._handle = ctypes.c_void_p()
        self._vocabulary = int(str(model.config["vocab_size_unpadded"]))
        self._lib.flyweight_v2_inkling2_create.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)
        ]
        self._lib.flyweight_v2_inkling2_eval.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ]
        self._lib.flyweight_v2_inkling2_reset.argtypes = [ctypes.c_void_p]
        self._lib.flyweight_v2_inkling2_uses_gpu.argtypes = [ctypes.c_void_p]
        self._lib.flyweight_v2_inkling2_uses_gpu.restype = ctypes.c_int
        self._check(
            self._lib.flyweight_v2_inkling2_create(
                model._handle, ctypes.c_uint32(capacity), ctypes.byref(self._handle)
            )
        )
        self._logits = (ctypes.c_float * self._vocabulary)()
        self._tokens: list[int] = []
        self._generator: Any = None
        self._progress: Any = None
        self.slot_count = 1

    @property
    def uses_gpu(self) -> bool:
        if not self._handle:
            return False
        return bool(self._lib.flyweight_v2_inkling2_uses_gpu(self._handle))

    def set_progress(self, callback: Any) -> None:
        self._progress = callback

    def _check(self, status: int) -> None:
        if status:
            message = self._lib.flyweight_v2_last_error() or b"native inkling2 error"
            raise V2Error(message.decode(errors="replace"))

    def eval_into(self, tokens: Sequence[int], slot: int = 0) -> None:
        if not tokens:
            raise ValueError("eval needs at least one token")
        if self._progress is None or len(tokens) == 1:
            buffer = (ctypes.c_uint32 * len(tokens))(*tokens)
            self._check(
                self._lib.flyweight_v2_inkling2_eval(
                    self._handle, buffer, ctypes.c_uint32(len(tokens)), self._logits
                )
            )
            self._tokens.extend(int(token) for token in tokens)
            return
        total = len(tokens)
        chunk_size = 64
        for offset in range(0, total, chunk_size):
            piece = tokens[offset : offset + chunk_size]
            buffer = (ctypes.c_uint32 * len(piece))(*piece)
            is_last = offset + len(piece) == total
            self._check(
                self._lib.flyweight_v2_inkling2_eval(
                    self._handle,
                    buffer,
                    ctypes.c_uint32(len(piece)),
                    self._logits if is_last else None,
                )
            )
            self._tokens.extend(int(token) for token in piece)
            if self._progress(offset + len(piece), total) is False:
                raise V2Error("prefill cancelled")

    def eval(self, tokens: Sequence[int], slot: int = 0) -> Any:
        self.eval_into(tokens, slot)
        if _numpy is not None:
            return _numpy.frombuffer(self._logits, dtype=_numpy.float32).copy()
        return list(self._logits)

    def sample(
        self, config: Any = None, generated: Sequence[int] | None = None
    ) -> int:
        token, self._generator = _sample_from_logits_buffer(
            self._logits,
            self._vocabulary,
            config,
            generated=generated,
            generator=self._generator,
        )
        return token

    def reset(self, slot: int = 0) -> None:
        self._check(self._lib.flyweight_v2_inkling2_reset(self._handle))
        self._tokens.clear()

    def save_state(self, slot: int = 0) -> bytes:
        # No native snapshot yet: record the tokens and replay them on restore.
        return b"".join(struct.pack("<I", token) for token in self._tokens)

    def load_state(self, snapshot: bytes, slot: int = 0) -> None:
        tokens = [
            struct.unpack_from("<I", snapshot, offset)[0]
            for offset in range(0, len(snapshot), 4)
        ]
        self.reset()
        if tokens:
            self.eval_into(tokens)

    def close(self) -> None:
        if self._handle:
            self._lib.flyweight_v2_inkling2_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "Inkling2Runtime":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def raon_cache_type(cache_type_k: str | None = "f16", cache_type_v: str | None = None) -> str:
    """The one cache type a Raon-1 runtime takes, from the --cache-type-k/v pair."""
    key = cache_type_k or "f16"
    value = cache_type_v or key
    key = "f16" if key == "auto" else key
    value = "f16" if value == "auto" else value
    if key != value:
        raise ValueError(
            f"raon1 stores one latent as both key and value, so --cache-type-k ({key}) "
            f"and --cache-type-v ({value}) must match")
    if key not in RAON_CACHE_TYPES:
        raise ValueError(
            f"raon1 supports an f32, f16 or bf16 cache, not {key}")
    return key


class RaonRuntime:
    """Execution for Raon-1 (raon1) checkpoints.

    Features Raon-mHC (4 parallel streams with Helmert orthonormal combination),
    hybrid attention cadence (RDA recurrent delta-rule linear attention and NoPE
    multi-head latent attention), and SiTU-GLU dense and sparse MoE blocks.
    """

    def __init__(
        self,
        model: "V2Model",
        capacity: int = 4096,
        slots: int = 1,
        expert_mode: str = "auto",
        gpu_layers: int | str | Sequence[int] | set[int] | None = None,
        gpu_cache_mib: int = 0,
        cache_type: str = "f32",
    ):
        self._model = model
        self._lib = model._lib
        self._handle = ctypes.c_void_p()
        self._vocabulary = int(str(model.config["vocabulary_size"]))
        self.cache_type = raon_cache_type(cache_type)
        mode_val = 1 if expert_mode == "cpu" else (0 if expert_mode in ("gpu", "streamed_gpu") else 2)
        explicit, count, selection_bytes = parse_layer_selection(gpu_layers)
        gpu_layers_arg = count if explicit else -1
        selection_arg = selection_bytes if selection_bytes is not None else None

        self._lib.flyweight_v2_raon_create_with_options.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p)
        ]
        self._lib.flyweight_v2_raon_eval.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float)
        ]
        self._lib.flyweight_v2_raon_eval_slot.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
        ]
        self._lib.flyweight_v2_raon_reset_slot.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32
        ]
        self._lib.flyweight_v2_raon_create_ex.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p)
        ]
        self._check(
            self._lib.flyweight_v2_raon_create_ex(
                model._handle, ctypes.c_uint32(capacity), ctypes.c_uint32(slots),
                ctypes.c_int32(mode_val), ctypes.c_int32(gpu_layers_arg),
                selection_arg, ctypes.c_int32(CACHE_TYPE_CODES[self.cache_type]),
                ctypes.byref(self._handle)
            )
        )
        self._logits = (ctypes.c_float * self._vocabulary)()
        self._generator: Any = None
        self._progress: Any = None
        self._slots = self._query_slot_count()

    @property
    def slot_count(self) -> int:
        """How many independent sequences this runtime holds."""
        return self._slots

    @property
    def uses_gpu(self) -> bool:
        entry = self._lib.flyweight_v2_raon_uses_gpu
        entry.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        value = ctypes.c_int(0)
        self._check(entry(self._handle, ctypes.byref(value)))
        return bool(value.value)

    def layer_on_gpu(self, layer: int) -> int:
        entry = self._lib.flyweight_v2_raon_layer_on_gpu
        entry.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        entry.restype = ctypes.c_int
        return entry(self._handle, ctypes.c_uint32(layer))

    @property
    def placement(self) -> dict[str, int]:
        """Where prepare put weights and arenas; see FlyweightV2PlacementPlan."""
        value = _PlacementPlan()
        entry = self._lib.flyweight_v2_raon_plan
        entry.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PlacementPlan)]
        self._check(entry(self._handle, ctypes.byref(value)))
        return {field: int(getattr(value, field)) for field, _ in _PlacementPlan._fields_}

    def _query_slot_count(self) -> int:
        entry = self._lib.flyweight_v2_raon_slot_count
        entry.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        value = ctypes.c_uint32(0)
        self._check(entry(self._handle, ctypes.byref(value)))
        return int(value.value)

    def _check(self, status: int) -> None:
        if status:
            message = self._lib.flyweight_v2_last_error() or b"native v2 error"
            raise V2Error(message.decode(errors="replace"))

    def set_progress(self, callback: Any) -> None:
        try:
            entry = self._lib.flyweight_v2_raon_set_progress
        except AttributeError:
            self._progress = None
            return
        entry.argtypes = [ctypes.c_void_p, _RAON_PROGRESS, ctypes.c_void_p]
        if callback is None:
            self._progress = None
            self._check(entry(self._handle, _RAON_PROGRESS(0), None))
            return

        def trampoline(_user, processed, total) -> int:
            try:
                return 0 if callback(int(processed), int(total)) is not False else 1
            except Exception:
                return 1

        self._progress = _RAON_PROGRESS(trampoline)
        self._check(entry(self._handle, self._progress, None))

    def _eval_into_buffer(self, tokens: Sequence[int], slot: int = 0) -> None:
        if not tokens:
            raise ValueError("eval needs at least one token")
        buffer = (ctypes.c_uint32 * len(tokens))(*tokens)
        if slot == 0:
            self._check(
                self._lib.flyweight_v2_raon_eval(
                    self._handle, buffer, ctypes.c_uint32(len(tokens)), self._logits
                )
            )
            return
        self._check(
            self._lib.flyweight_v2_raon_eval_slot(
                self._handle, ctypes.c_uint32(slot), buffer,
                ctypes.c_uint32(len(tokens)), self._logits
            )
        )

    def eval(self, tokens: Sequence[int], slot: int = 0) -> Any:
        self._eval_into_buffer(tokens, slot)
        if _numpy is not None:
            return _numpy.frombuffer(self._logits, dtype=_numpy.float32).copy()
        return list(self._logits)

    def eval_into(self, tokens: Sequence[int], slot: int = 0) -> None:
        self._eval_into_buffer(tokens, slot)

    def reset(self, slot: int = 0) -> None:
        if slot == 0:
            self._check(self._lib.flyweight_v2_raon_reset(self._handle))
            return
        self._check(
            self._lib.flyweight_v2_raon_reset_slot(
                self._handle, ctypes.c_uint32(slot)
            )
        )

    def save_state(self, slot: int = 0) -> bytes:
        if slot == 0:
            save = self._lib.flyweight_v2_raon_cache_save
            save.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64),
            ]
            leading: tuple = (self._handle,)
        else:
            save = self._lib.flyweight_v2_raon_cache_save_slot
            save.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
                ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64),
            ]
            leading = (self._handle, ctypes.c_uint32(slot))
        length = ctypes.c_uint64()
        self._check(save(*leading, None, 0, ctypes.byref(length)))
        buffer = ctypes.create_string_buffer(length.value)
        self._check(save(*leading, buffer, length.value, ctypes.byref(length)))
        return buffer.raw[: length.value]

    def load_state(self, snapshot: bytes, slot: int = 0) -> None:
        if slot == 0:
            load = self._lib.flyweight_v2_raon_cache_load
            load.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
            self._check(load(self._handle, snapshot, len(snapshot)))
            return
        load = self._lib.flyweight_v2_raon_cache_load_slot
        load.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64
        ]
        self._check(
            load(self._handle, ctypes.c_uint32(slot), snapshot, len(snapshot))
        )

    def sample(
        self, config: Any = None, generated: Sequence[int] | None = None
    ) -> int:
        token, self._generator = _sample_from_logits_buffer(
            self._logits,
            self._vocabulary,
            config,
            generated=generated,
            generator=self._generator,
        )
        return token

    def generate(
        self,
        tokens: Sequence[int],
        max_tokens: int = 32,
        stop: Sequence[int] | None = None,
        config: Any = None,
    ) -> list[int]:
        terminators = set(stop or ())
        produced: list[int] = []
        step = tokens
        for _ in range(max_tokens):
            self._eval_into_buffer(step)
            best = self.sample(config, generated=produced)
            produced.append(best)
            if best in terminators:
                break
            step = [best]
        return produced

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle:
            self._lib.flyweight_v2_raon_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "RaonRuntime":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class V2Model:
    def __init__(
        self,
        path: str | Path,
        *,
        mtp_model: str | Path | None = None,
        mmproj: str | Path | None = None,
        ple: str | Path | None = None,
    ):
        self.path = Path(path)
        # qwen4exp's n-gram table from a file of its own (a table-only GGUF,
        # or the shard of another quant that holds it).
        self.ple_path = Path(ple) if ple is not None else None
        self.mtp_model_path = Path(mtp_model) if mtp_model is not None else None
        self.mmproj_path = Path(mmproj) if mmproj is not None else None
        self._lib = _library()
        self._handle = ctypes.c_void_p()
        self._tensor_catalog: dict[str, dict[str, object]] | None = None
        try:
            self._check(
                self._lib.flyweight_v2_model_open_ple(
                    str(self.path).encode(),
                    str(self.ple_path).encode() if self.ple_path is not None else None,
                    ctypes.byref(self._handle),
                )
            )
            if self.mtp_model_path is not None:
                self._check(
                    self._lib.flyweight_v2_model_attach_mtp(
                        self._handle, str(self.mtp_model_path).encode()
                    )
                )
            if self.mmproj_path is not None:
                self._check(
                    self._lib.flyweight_v2_model_attach_vision(
                        self._handle, str(self.mmproj_path).encode()
                    )
                )
        except Exception:
            self.close()
            raise
        self._architecture = str(self.info["architecture"])

    @property
    def vision(self) -> dict[str, object] | None:
        """The attached vision tower's geometry, or None without one.

        ``row_width`` is how many floats one merged image token carries into
        the language model (the projection, plus one block per deepstack
        layer); ``image_mean``/``image_std`` are the per-channel
        normalization the tower was trained with.
        """
        value = _VisionInfo()
        self._check(self._lib.flyweight_v2_vision_info(self._handle, ctypes.byref(value)))
        if not value.attached:
            return None
        return {
            "patch_size": int(value.patch_size),
            "spatial_merge_size": int(value.spatial_merge_size),
            "embedding_length": int(value.embedding_length),
            "projection_dim": int(value.projection_dim),
            "block_count": int(value.block_count),
            "deepstack_layers": int(value.deepstack_layers),
            "row_width": int(value.row_width),
            "image_mean": tuple(float(v) for v in value.image_mean),
            "image_std": tuple(float(v) for v in value.image_std),
        }

    def vision_resize(
        self, width: int, height: int, *, min_tokens: int = 1, max_tokens: int = 4096
    ) -> dict[str, int]:
        """What an image resizes to before encoding: pixel sides (multiples
        of the merged patch, aspect kept), the merged token grid, and the
        token count the language model will see."""
        value = _VisionResize()
        self._check(
            self._lib.flyweight_v2_vision_resize(
                self._handle, int(width), int(height), int(min_tokens), int(max_tokens),
                ctypes.byref(value),
            )
        )
        return {
            "width": int(value.width),
            "height": int(value.height),
            "grid_w": int(value.grid_w),
            "grid_h": int(value.grid_h),
            "tokens": int(value.tokens),
        }

    @staticmethod
    def hf_quant_options(path: str | Path) -> list[dict[str, object]]:
        """What a safetensors checkpoint could be loaded as, without loading it.

        One entry per quantization, each with the exact ``arena_bytes`` the load
        would produce and, when a cache for it is already on disk,
        ``cache_bytes`` and ``cache_path`` -- which is the difference between
        opening in a second and repacking the whole checkpoint.

        Raises V2Error for anything that is not a readable HF checkpoint this
        runtime understands, GGUF files included: there is nothing to choose.
        """
        lib = _library()
        buffer = (_HfQuantOption * 16)()
        count = ctypes.c_uint32()
        status = lib.flyweight_v2_hf_quant_options(
            str(path).encode(), buffer, len(buffer), ctypes.byref(count)
        )
        if status:
            message = lib.flyweight_v2_last_error() or b"native v2 error"
            raise V2Error(message.decode(errors="replace"))
        return [
            {
                "name": buffer[index].name.decode(),
                "arena_bytes": int(buffer[index].arena_bytes),
                "cache_bytes": int(buffer[index].cache_bytes),
                "cache_path": buffer[index].cache_path.decode(),
                "unavailable": buffer[index].unavailable.decode(),
            }
            for index in range(int(count.value))
        ]

    def _check(self, status: int) -> None:
        if status:
            message = self._lib.flyweight_v2_last_error() or b"native v2 error"
            raise V2Error(message.decode(errors="replace"))

    def close(self) -> None:
        if self._handle:
            self._lib.flyweight_v2_model_close(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "V2Model":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def info(self) -> dict[str, object]:
        value = _Info()
        self._check(self._lib.flyweight_v2_model_info(self._handle, ctypes.byref(value)))
        return {
            "gguf_version": value.gguf_version,
            "tensor_count": value.tensor_count,
            "metadata_count": value.metadata_count,
            "file_size": value.file_size,
            "alignment": value.alignment,
            "architecture": value.architecture.decode(errors="replace"),
            "name": value.name.decode(errors="replace"),
            "format": value.format.decode(errors="replace"),
        }

    def tensors(self) -> Iterator[dict[str, object]]:
        if self._tensor_catalog is not None:
            yield from (dict(tensor) for tensor in self._tensor_catalog.values())
            return
        count = int(self.info["tensor_count"])
        for index in range(count):
            value = _TensorInfo()
            self._check(
                self._lib.flyweight_v2_tensor_info(
                    self._handle, index, ctypes.byref(value)
                )
            )
            yield {
                "index": index,
                "name": value.name.decode(errors="replace"),
                "shape": tuple(value.shape[: value.dimensions]),
                "ggml_type": value.ggml_type,
                "offset": value.offset,
                "size": value.size,
            }

    def _ensure_tensor_catalog(self) -> dict[str, dict[str, object]]:
        if self._tensor_catalog is None:
            catalog = {}
            count = int(self.info["tensor_count"])
            for index in range(count):
                value = _TensorInfo()
                self._check(
                    self._lib.flyweight_v2_tensor_info(
                        self._handle, index, ctypes.byref(value)
                    )
                )
                tensor = {
                    "index": index,
                    "name": value.name.decode(errors="replace"),
                    "shape": tuple(value.shape[: value.dimensions]),
                    "ggml_type": value.ggml_type,
                    "offset": value.offset,
                    "size": value.size,
                }
                catalog[tensor["name"]] = tensor
            self._tensor_catalog = catalog
        return self._tensor_catalog

    @property
    def config(self) -> dict[str, int | float | str | tuple[bool, ...] | tuple[int, ...]]:
        value = _ModelConfig()
        self._check(
            self._lib.flyweight_v2_model_config(self._handle, ctypes.byref(value))
        )
        float_fields = {
            "rms_norm_epsilon",
            "rope_freq_base",
            "sinkhorn_epsilon",
            "compress_rope_freq_base",
            "rope_scaling_factor",
            "yarn_beta_fast",
            "yarn_beta_slow",
            "logit_scale",
            "final_logit_softcap",
            "expert_group_count",
            "expert_group_used",
            "qk_clip",
            "relative_clip",
            "log_scale_alpha",
            "situ_beta",
            "situ_linear_beta",
            "expert_weights_scale",
        }
        config = {
            field: (
                getattr(value, field).decode(errors="replace")
                if field == "architecture"
                else float(getattr(value, field))
                if field in float_fields
                else int(getattr(value, field))
            )
            for field, _ in _ModelConfig._fields_
        }
        windows: list[int] = []
        for layer in range(value.layer_count):
            window = ctypes.c_uint32()
            self._check(
                self._lib.flyweight_v2_model_attention_window(
                    self._handle, layer, ctypes.byref(window)
                )
            )
            windows.append(int(window.value))
        config["attention_windows"] = tuple(windows)
        config["sliding_window_pattern"] = tuple(bool(window) for window in windows)
        config["compress_ratios"] = self.compress_ratios
        config["target_layers"] = self.target_layers
        return config

    @property
    def target_layers(self) -> tuple[int, ...]:
        count = self._lib.flyweight_v2_model_target_layers(self._handle, None, 0)
        if count < 0:
            self._check(count)
        if not count:
            return ()
        buffer = (ctypes.c_uint32 * count)()
        written = self._lib.flyweight_v2_model_target_layers(
            self._handle, buffer, count
        )
        if written < 0:
            self._check(written)
        return tuple(int(buffer[index]) for index in range(written))

    def dspark_encode(self, features):
        import numpy as np

        values = np.ascontiguousarray(features, dtype=np.float32).reshape(-1)
        output = np.empty(int(self.config["hidden_size"]), dtype=np.float32)
        self._check(self._lib.flyweight_v2_dspark_encode(
            self._handle,
            values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), values.size,
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), output.size,
        ))
        return output

    def unsupported_quant_types(self) -> dict[int, list[str]]:
        """Tensors whose GGML type no backend can decode, keyed by type.

        Unsloth's dynamic quants mix a different type per tensor, so a
        checkpoint can be mostly decodable and still carry a handful of tensors
        in a format the runtime has no kernel for. Empty means the whole file
        is executable as far as its weight formats go.
        """
        offenders: dict[int, list[str]] = {}
        for tensor in self.tensors():
            kind = int(tensor["ggml_type"])
            if not self._lib.flyweight_v2_quant_supported(kind):
                offenders.setdefault(kind, []).append(str(tensor["name"]))
        return offenders

    def pretokenize(self, text: str) -> tuple[str, ...]:
        """Split `text` the way this model's pre-tokenizer does, before BPE."""
        raw = text.encode("utf-8")
        count = ctypes.c_uint64()
        self._check(
            self._lib.flyweight_v2_pretokenize(
                self._handle, raw, None, 0, ctypes.byref(count)
            )
        )
        offsets = (ctypes.c_uint64 * count.value)()
        self._check(
            self._lib.flyweight_v2_pretokenize(
                self._handle, raw, offsets, count.value, ctypes.byref(count)
            )
        )
        return tuple(
            raw[offsets[index] : offsets[index + 1]].decode("utf-8", errors="replace")
            for index in range(count.value - 1)
        )

    @property
    def compress_ratios(self) -> tuple[int, ...]:
        """DeepSeek-V4 per-layer attention kinds; empty on other architectures.

        0 selects sliding-window attention, 4 compressed sparse attention over
        4:1 compressed tokens, and 128 heavily compressed attention.
        """
        count = self._lib.flyweight_v2_model_compress_ratios(self._handle, None, 0)
        if count < 0:
            self._check(count)
        if count == 0:
            return ()
        buffer = (ctypes.c_uint32 * count)()
        written = self._lib.flyweight_v2_model_compress_ratios(self._handle, buffer, count)
        if written < 0:
            self._check(written)
        return tuple(int(value) for value in buffer[:written])

    @property
    def chat_template(self) -> str | None:
        """Return the model-authored Jinja chat template embedded in GGUF."""
        length = ctypes.c_uint64()
        self._check(
            self._lib.flyweight_v2_model_chat_template(
                self._handle, None, 0, ctypes.byref(length)
            )
        )
        if length.value == 0:
            return None
        output = ctypes.create_string_buffer(length.value + 1)
        self._check(
            self._lib.flyweight_v2_model_chat_template(
                self._handle, output, len(output), ctypes.byref(length)
            )
        )
        return output.raw[: length.value].decode("utf-8", errors="strict")

    def tensor(self, name: str) -> dict[str, object]:
        if self._tensor_catalog is not None:
            try:
                return {
                    key: value
                    for key, value in self._tensor_catalog[name].items()
                    if key != "index"
                }
            except KeyError as error:
                raise V2Error(f"tensor not found: {name}") from error
        value = _TensorInfo()
        self._check(
            self._lib.flyweight_v2_tensor_find(
                self._handle, name.encode(), ctypes.byref(value)
            )
        )
        return {
            "name": value.name.decode(errors="replace"),
            "shape": tuple(value.shape[: value.dimensions]),
            "ggml_type": value.ggml_type,
            "offset": value.offset,
            "size": value.size,
        }

    @staticmethod
    def _read_buffer(size: int) -> tuple[memoryview, object]:
        storage = bytearray(size)
        pointer = (ctypes.c_ubyte * size).from_buffer(storage)
        return memoryview(storage).toreadonly(), pointer

    def read_tensor(self, name: str) -> memoryview:
        try:
            info = self._ensure_tensor_catalog()[name]
        except KeyError as error:
            raise V2Error(f"tensor not found: {name}") from error
        output, pointer = self._read_buffer(int(info["size"]))
        self._check(
            self._lib.flyweight_v2_tensor_read(
                self._handle, int(info["index"]), pointer, len(output)
            )
        )
        return output

    def read_tensor_slice(self, name: str, offset: int, size: int) -> memoryview:
        if offset < 0 or size < 0:
            raise ValueError("tensor slice offset and size must be non-negative")
        try:
            info = self._ensure_tensor_catalog()[name]
        except KeyError as error:
            raise V2Error(f"tensor not found: {name}") from error
        if offset + size > int(info["size"]):
            raise ValueError("tensor slice is outside the tensor")
        output, pointer = self._read_buffer(size)
        self._check(
            self._lib.flyweight_v2_tensor_read_slice(
                self._handle, int(info["index"]), offset, pointer, size
            )
        )
        return output

    def view_tensor(self, name: str) -> memoryview:
        try:
            info = self._ensure_tensor_catalog()[name]
        except KeyError as error:
            raise V2Error(f"tensor not found: {name}") from error
        return self.view_tensor_slice(name, 0, int(info["size"]))

    def view_tensor_slice(self, name: str, offset: int, size: int) -> memoryview:
        if offset < 0 or size < 0:
            raise ValueError("tensor view offset and size must be non-negative")
        try:
            info = self._ensure_tensor_catalog()[name]
        except KeyError as error:
            raise V2Error(f"tensor not found: {name}") from error
        if offset + size > int(info["size"]):
            raise ValueError("tensor view is outside the tensor")
        if size == 0:
            return memoryview(b"")
        pointer = ctypes.c_void_p()
        self._check(
            self._lib.flyweight_v2_tensor_view(
                self._handle,
                int(info["index"]),
                offset,
                size,
                ctypes.byref(pointer),
            )
        )
        address = pointer.value
        if address is None:
            raise V2Error("native tensor view returned a null address")
        array = (ctypes.c_ubyte * size).from_address(address)
        return memoryview(array).cast("B").toreadonly()

    def validate_qwen(self) -> None:
        self._check(self._lib.flyweight_v2_qwen_validate(self._handle))

    def qwen_tensor(self, role: str) -> dict[str, object]:
        value = _TensorInfo()
        self._check(
            self._lib.flyweight_v2_qwen_tensor_role(
                self._handle, role.encode(), ctypes.byref(value)
            )
        )
        return {
            "name": value.name.decode(errors="replace"),
            "shape": tuple(value.shape[: value.dimensions]),
            "ggml_type": value.ggml_type,
            "offset": value.offset,
            "size": value.size,
        }

    def qwen_layer_tensor(self, layer: int, role: str) -> dict[str, object]:
        value = _TensorInfo()
        self._check(
            self._lib.flyweight_v2_qwen_layer_tensor(
                self._handle, layer, role.encode(), ctypes.byref(value)
            )
        )
        return {
            "name": value.name.decode(errors="replace"),
            "shape": tuple(value.shape[: value.dimensions]),
            "ggml_type": value.ggml_type,
            "offset": value.offset,
            "size": value.size,
        }

    def qwen_embedding(self, token: int, elements: int) -> list[float]:
        output = (ctypes.c_float * elements)()
        self._check(
            self._lib.flyweight_v2_qwen_embedding(self._handle, token, output, elements)
        )
        return list(output)

    def qwen_lm_head(self, hidden: list[float], vocabulary: int) -> list[float]:
        values = (ctypes.c_float * len(hidden))(*hidden)
        logits = (ctypes.c_float * vocabulary)()
        self._check(
            self._lib.flyweight_v2_qwen_lm_head(
                self._handle, values, logits, vocabulary, len(hidden)
            )
        )
        return list(logits)

    def token_text(self, token: int) -> str:
        # Some GGUF vocabularies store very long strings in a single token
        # (whole words/sentences). Grow the decode buffer until it fits instead
        # of failing with "token output buffer is too small".
        capacity = 4096
        while True:
            output = ctypes.create_string_buffer(capacity)
            code = self._lib.flyweight_v2_qwen_token_text(
                self._handle, int(token), output, len(output)
            )
            if code == 0:
                return output.value.decode("utf-8", errors="replace")
            if capacity >= 1 << 20:
                self._check(code)
            capacity *= 4

    def tokenize(self, text: str, capacity: int = 4096) -> list[int]:
        # Qwen uses both pipe-delimited control tokens (``<|im_start|>``)
        # and ordinary angle-delimited control tokens (``<think>`` and
        # ``</think>``).  Only treat an angle-delimited candidate as special
        # when it exists verbatim in the GGUF vocabulary.
        #
        # A candidate that is *not* in the vocabulary has to be left inside the
        # surrounding run rather than tokenized on its own.  ``<[^<>]+>`` is a
        # broad pattern -- it happily spans ordinary prose containing a ``<``
        # and a later ``>`` -- and splitting there invents a piece boundary the
        # pre-tokenizer never would, which silently blocks merges across it.
        pieces: list[int] = []
        plain_start = 0
        for match in _SPECIAL_TOKEN_PATTERN.finditer(text):
            if match.start() < plain_start:
                continue  # overlapped by a candidate already consumed
            try:
                token = self.token_id(match.group(0))
            except V2Error:
                continue
            if match.start() > plain_start:
                pieces.extend(
                    self._tokenize_plain(text[plain_start : match.start()], capacity)
                )
            pieces.append(token)
            plain_start = match.end()
        if plain_start < len(text):
            pieces.extend(self._tokenize_plain(text[plain_start:], capacity))
        return pieces

    def tokenize_data(self, text: str) -> list[int]:
        """Tokens of text that is data: a control token spelled out in it stays
        ordinary text, so a message cannot end its own turn or open another."""
        encoded = text.encode("utf-8", "replace")
        # Every token covers at least one byte.
        tokens = (ctypes.c_uint32 * max(1, len(encoded)))()
        count = ctypes.c_uint64()
        self._check(self._lib.flyweight_v2_tokenize_data(
            self._handle, encoded, len(encoded), tokens, len(tokens),
            ctypes.byref(count)))
        return list(tokens[: count.value])

    def _tokenize_plain(self, text: str, capacity: int) -> list[int]:
        encoded = text.encode("utf-8")
        while True:
            tokens = (ctypes.c_uint32 * capacity)()
            count = ctypes.c_uint64()
            status = self._lib.flyweight_v2_tokenize(
                self._handle,
                encoded,
                tokens,
                capacity,
                ctypes.byref(count),
            )
            if status == 0:
                return [int(tokens[index]) for index in range(count.value)]
            if capacity >= 1 << 20:
                self._check(status)
            capacity *= 4

    def token_id(self, text: str) -> int:
        token = ctypes.c_uint32()
        self._check(
            self._lib.flyweight_v2_token_id(
                self._handle, text.encode("utf-8"), ctypes.byref(token)
            )
        )
        return int(token.value)

    def decode_token_bytes(self, tokens: list[int]) -> bytes:
        """Raw UTF-8 bytes for a token sequence (byte-level BPE unmapped).

        A single BPE token frequently holds only part of a multi-byte UTF-8
        character, so per-token *string* decoding replaces the halves with
        U+FFFD. Streaming callers must accumulate these bytes through an
        incremental UTF-8 decoder instead of decoding token-by-token (that bug
        corrupted emoji/box-drawing characters in generated files).
        """
        encoded = bytearray()
        for token in tokens:
            piece = self.token_text(token)
            # Gemma 4's generated vocabulary pieces can carry SentencePiece's
            # visible word-boundary marker. Prompt tokenization may represent
            # the same boundary as a standalone space token, so round-trip
            # tests alone do not expose this; generated text must explicitly
            # map every marker back to an ASCII space.
            if getattr(self, "_architecture", "") == "gemma4":
                piece = piece.replace("▁", " ")
            if piece.startswith("<|") and piece.endswith("|>"):
                encoded.extend(piece.encode("utf-8"))
                continue
            for character in piece:
                codepoint = ord(character)
                if codepoint not in _GGUF_BYTE_DECODER:
                    encoded.extend(character.encode("utf-8"))
                else:
                    encoded.append(_GGUF_BYTE_DECODER[codepoint])
        return bytes(encoded)

    def decode_tokens(self, tokens: list[int]) -> str:
        return self.decode_token_bytes(tokens).decode("utf-8", errors="replace")

    def native_qwen_runtime(
        self,
        *,
        device: int = 0,
        context_limit: int = 0,
        gpu_cache_bytes: int = 0,
        moe_device: str | None = None,
        expert_mode: str | None = None,
        mtp_drafts: int = 0,
        expert_top_k: int = 0,
        expert_top_p: float = 0.0,
        cache_type_k: str = "f16",
        cache_type_v: str = "f16",
        prefill_checkpoint_interval: int = 256,
        prefill_checkpoint_slots: int = 4,
        parallel_sequences: int = 1,
        prompt_cache_mib: int = 0,
        swa_full: bool = False,
        prefill_cache_seed: int | str | None = None,
        expert_paging: str = "auto",
        cpu_prefetch_mib: int = 0,
        cpu_prefetch_auto: bool = False,
        next_layer_prefetch: int = 0,
        cpu_threads: int = 0,
        hybrid_prefill: str | None = None,
        expert_residency: str | None = None,
        dense_requant: str = "off",
        prefill_expert_stream_mib: int = -1,
        routed_moe: bool | None = None,
        scratch_context: int = 0,
        context_explicit: bool = False,
        vision_max_tokens: int = 0,
        gpu_layers: int | str | Sequence[int] | set[int] | None = None,
    ) -> "V2QwenRuntime":
        return V2QwenRuntime(
            self,
            device=device,
            context_limit=context_limit,
            gpu_cache_bytes=gpu_cache_bytes,
            moe_device=moe_device,
            expert_mode=expert_mode,
            mtp_drafts=mtp_drafts,
            expert_top_k=expert_top_k,
            expert_top_p=expert_top_p,
            cache_type_k=cache_type_k,
            cache_type_v=cache_type_v,
            prefill_checkpoint_interval=prefill_checkpoint_interval,
            prefill_checkpoint_slots=prefill_checkpoint_slots,
            parallel_sequences=parallel_sequences,
            prompt_cache_mib=prompt_cache_mib,
            swa_full=swa_full,
            prefill_cache_seed=prefill_cache_seed,
            expert_paging=expert_paging,
            cpu_prefetch_mib=cpu_prefetch_mib,
            cpu_prefetch_auto=cpu_prefetch_auto,
            next_layer_prefetch=next_layer_prefetch,
            cpu_threads=cpu_threads,
            hybrid_prefill=hybrid_prefill,
            expert_residency=expert_residency,
            dense_requant=dense_requant,
            prefill_expert_stream_mib=prefill_expert_stream_mib,
            routed_moe=routed_moe,
            scratch_context=scratch_context,
            context_explicit=context_explicit,
            vision_max_tokens=vision_max_tokens,
            gpu_layers=gpu_layers,
        )

    def native_runtime(self, **options: Any) -> "V2QwenRuntime":
        """Create the native runtime for any supported GGUF architecture.

        ``expert_mode="auto"`` is the default for routed models.
        ``native_qwen_runtime`` remains as a compatibility alias.
        """
        return self.native_qwen_runtime(**options)

    @staticmethod
    def select_backend(backend: str = "auto") -> str:
        """Choose where the runtime executes. Returns the backend selected.

        Must be called before a runtime is prepared: allocations belong to
        whichever backend was active when they were made.

        "auto" prefers CUDA, then ROCm, and falls back to the CPU backend when
        neither driver is present, which is the behaviour a caller almost
        always wants -- the alternative is a hard failure on a machine that
        could have run the model slowly.
        """
        lib = _library()
        if backend not in _BACKENDS:
            raise ValueError(
                f"unknown backend {backend!r}; expected one of "
                + ", ".join(sorted(_BACKENDS))
            )
        if backend == "auto":
            # Ask each GPU backend whether a driver is present before settling.
            backend = "cpu"
            for candidate in GPU_BACKENDS:
                lib.flyweight_backend_select(_BACKENDS[candidate])
                if lib.flyweight_v2_gpu_available() == 1:
                    backend = candidate
                    break
        if lib.flyweight_backend_select(_BACKENDS[backend]) != 0:
            raise V2Error(f"native backend {backend!r} is unavailable")
        return backend

    @staticmethod
    def active_backend() -> str:
        lib = _library()
        value = int(lib.flyweight_backend_active())
        for name, code in _BACKENDS.items():
            if name != "auto" and code == value:
                return name
        return "unknown"

    @staticmethod
    def gpu_info(device: int = 0) -> dict[str, int | str]:
        """The active GPU backend's view of `device`.

        `platform` is "cuda", "rocm" or "none"; `arch` is "sm_120" or
        "gfx1030". The compute capability is NVIDIA's and reads 0.0 on ROCm.
        """
        lib = _library()
        value = _GpuInfo()
        status = lib.flyweight_v2_gpu_probe(device, ctypes.byref(value))
        if status:
            message = lib.flyweight_v2_last_error() or b"native v2 GPU probe failed"
            raise V2Error(message.decode(errors="replace"))
        info: dict[str, int | str] = {
            field: int(getattr(value, field))
            for field, _ in _GpuInfo._fields_
            if field not in ("platform", "arch")
        }
        info["platform"] = _GPU_PLATFORMS.get(int(value.platform), "none")
        info["arch"] = value.arch.decode(errors="replace")
        return info

    @staticmethod
    def memory_plan(
        budget: int,
        static_weights: int,
        kv_state: int,
        workspace: int,
        active_experts: int,
        staging: int,
    ) -> dict[str, int]:
        lib = _library()
        value = _MemoryPlan()
        status = lib.flyweight_v2_memory_plan(
            budget,
            static_weights,
            kv_state,
            workspace,
            active_experts,
            staging,
            ctypes.byref(value),
        )
        if status:
            message = lib.flyweight_v2_last_error() or b"native v2 memory planner failed"
            raise V2Error(message.decode(errors="replace"))
        return {field: int(getattr(value, field)) for field, _ in _MemoryPlan._fields_}

    @staticmethod
    def gpu_rms_norm(
        input_ptr: int,
        weights_ptr: int,
        output_ptr: int,
        size: int,
        epsilon: float,
        one_centered: bool = True,
    ) -> None:
        lib = _library()
        status = lib.flyweight_v2_gpu_rms_norm(
            input_ptr, weights_ptr, output_ptr, size, epsilon, int(one_centered)
        )
        if status:
            message = lib.flyweight_v2_last_error() or b"native v2 RMSNorm failed"
            raise V2Error(message.decode(errors="replace"))

    @staticmethod
    def gpu_prepare(
        kernel_source: str, device: int = 0, options: list[str] | None = None
    ) -> str:
        lib = _library()
        if lib.flyweight_v2_gpu_available() != 1:
            raise V2Error("no GPU driver and runtime compiler (CUDA+NVRTC or HIP+hipRTC)")
        status = lib.flyweight_v2_gpu_init(device)
        if status:
            raise V2Error(f"native v2 GPU initialization failed with status {status}")
        if options is None:
            include_dirs: list[Path] = []
            for variable in ("CUDA_PATH", "CUDA_HOME"):
                value = os.environ.get(variable)
                if value:
                    include_dirs.append(Path(value) / "include")
                    include_dirs.append(
                        Path(value) / "targets" / "x86_64-linux" / "include"
                    )
            try:
                import cupy

                cuda_path = cupy.cuda.get_cuda_path()
                if cuda_path:
                    include_dirs.append(Path(cuda_path) / "include")
                    include_dirs.append(
                        Path(cuda_path) / "targets" / "x86_64-linux" / "include"
                    )
            except (ImportError, RuntimeError):
                pass
            include_dirs.extend(
                (
                    Path("/usr/local/cuda/include"),
                    Path("/opt/cuda/include"),
                    Path("/opt/cuda/targets/x86_64-linux/include"),
                )
            )
            options = [
                f"-I{directory}"
                for directory in dict.fromkeys(
                    str(path)
                    for path in include_dirs
                    if (path / "cuda_fp16.h").is_file()
                )
            ]
        encoded = [
            (option.encode() if isinstance(option, str) else option)
            for option in (options or [])
        ]
        option_array = (ctypes.c_char_p * len(encoded))(*encoded)
        log = ctypes.create_string_buffer(16384)
        status = lib.flyweight_v2_gpu_compile(
            kernel_source.encode(), option_array, len(encoded), device, log, len(log)
        )
        if status:
            detail = log.value.decode(errors="replace").strip()
            raise V2Error(f"native v2 CUDA compilation failed ({status}): {detail}")
        return log.value.decode(errors="replace")

    @staticmethod
    def gpu_q4_matvec(
        packed_ptr: int,
        scales_ptr: int,
        input_ptr: int,
        output_ptr: int,
        rows: int,
        columns: int,
        stream_ptr: int = 0,
    ) -> None:
        lib = _library()
        status = lib.flyweight_v2_gpu_q4_matvec(
            packed_ptr, scales_ptr, input_ptr, output_ptr, stream_ptr, rows, columns
        )
        if status:
            message = lib.flyweight_v2_last_error() or b"native v2 Q4 matvec failed"
            raise V2Error(message.decode(errors="replace"))

    @staticmethod
    def gpu_dense_projection(
        input_ptr: int,
        norm_weights_ptr: int,
        normalized_ptr: int,
        packed_ptr: int,
        scales_ptr: int,
        projection_ptr: int,
        rows: int,
        columns: int,
        epsilon: float,
        one_centered: bool = True,
    ) -> None:
        lib = _library()
        status = lib.flyweight_v2_gpu_dense_projection(
            input_ptr,
            norm_weights_ptr,
            normalized_ptr,
            packed_ptr,
            scales_ptr,
            projection_ptr,
            rows,
            columns,
            epsilon,
            int(one_centered),
        )
        if status:
            message = (
                lib.flyweight_v2_last_error() or b"native v2 dense projection failed"
            )
            raise V2Error(message.decode(errors="replace"))

    @staticmethod
    def gpu_dense_residual(
        input_ptr: int,
        norm_weights_ptr: int,
        normalized_ptr: int,
        packed_ptr: int,
        scales_ptr: int,
        output_ptr: int,
        rows: int,
        columns: int,
        epsilon: float,
        one_centered: bool = True,
    ) -> None:
        lib = _library()
        status = lib.flyweight_v2_gpu_dense_residual(
            input_ptr,
            norm_weights_ptr,
            normalized_ptr,
            packed_ptr,
            scales_ptr,
            output_ptr,
            rows,
            columns,
            epsilon,
            int(one_centered),
        )
        if status:
            message = lib.flyweight_v2_last_error() or b"native v2 dense residual failed"
            raise V2Error(message.decode(errors="replace"))

    @staticmethod
    def gpu_attention(
        query_ptr: int,
        keys_ptr: int,
        values_ptr: int,
        output_ptr: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        tokens: int,
        scale: float,
    ) -> None:
        lib = _library()
        status = lib.flyweight_v2_gpu_attention(
            query_ptr,
            keys_ptr,
            values_ptr,
            output_ptr,
            heads,
            kv_heads,
            head_dim,
            tokens,
            scale,
        )
        if status:
            message = lib.flyweight_v2_last_error() or b"native v2 attention failed"
            raise V2Error(message.decode(errors="replace"))

    @staticmethod
    def gpu_decoder_attention_step(
        input_ptr: int,
        norm_weights_ptr: int,
        normalized_ptr: int,
        qkv_packed_ptr: int,
        qkv_scales_ptr: int,
        qkv_ptr: int,
        cache_keys_ptr: int,
        cache_values_ptr: int,
        attention_output_ptr: int,
        out_packed_ptr: int,
        out_scales_ptr: int,
        output_ptr: int,
        hidden_size: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        position: int,
        capacity: int,
        epsilon: float,
        one_centered: bool = True,
    ) -> None:
        lib = _library()
        status = lib.flyweight_v2_gpu_decoder_attention_step(
            input_ptr,
            norm_weights_ptr,
            normalized_ptr,
            qkv_packed_ptr,
            qkv_scales_ptr,
            qkv_ptr,
            cache_keys_ptr,
            cache_values_ptr,
            attention_output_ptr,
            out_packed_ptr,
            out_scales_ptr,
            output_ptr,
            hidden_size,
            heads,
            kv_heads,
            head_dim,
            position,
            capacity,
            epsilon,
            int(one_centered),
        )
        if status:
            message = (
                lib.flyweight_v2_last_error()
                or b"native v2 decoder attention step failed"
            )
            raise V2Error(message.decode(errors="replace"))


def _constraint_specification(
    tools: Sequence[Mapping[str, Any]] | None,
    response_format: Mapping[str, Any] | None,
    forbid_tool_calls: bool = False,
) -> bytes | None:
    """The sampler-constraint spec as the native library reads it.

    The bare tool array is the historical wire form and stays whenever it
    suffices, so an older native library keeps parsing what it always did;
    the object form exists to carry the response constraint and the tool-call
    ban beside it.
    """
    if response_format or forbid_tool_calls:
        document: Any = {"tools": list(tools or [])}
        if response_format:
            document["response_format"] = dict(response_format)
        if forbid_tool_calls:
            document["tool_calls"] = "forbidden"
    elif tools:
        document = list(tools)
    else:
        return None
    return json.dumps(document).encode("utf-8")


@dataclasses.dataclass(frozen=True)
class PromptImage:
    """One picture in a prompt, ready for the vision tower.

    ``pixels`` is ``height * width * 3`` little-endian float32 values, HWC,
    normalized with the tower's mean/std, with sides from
    ``V2Model.vision_resize``. ``token_offset`` is the prompt index of the
    first placeholder token; ``tokens`` placeholders follow it. ``hash``
    identifies the content for prefix-cache reuse.
    """

    pixels: bytes
    width: int
    height: int
    token_offset: int
    tokens: int
    hash: int


def parse_layer_selection(
    spec: int | str | Sequence[int] | set[int] | None,
) -> tuple[int, int, bytes | None]:
    """Parse a layer offloading specification.

    Supports:
        - None or 'auto': auto-fit (explicit=0, count=0, selection=None)
        - 'all': offload all layers (explicit=1, count=1<<30, selection=None)
        - integer count (e.g. 10): offload N layers (explicit=1, count=N, selection=None)
        - layer ranges (e.g. '1-10')
        - specific layers (e.g. '1,3,8,10')
        - mixed ranges and specific layers (e.g. '1-5,8,10-12')
        - collections of integers (e.g. [1, 3, 8, 10], {1, 3, 8}, range(1, 11))

    Returns:
        (gpu_layers_explicit, gpu_layers_count, gpu_layer_selection_bytes)
    """
    if spec is None:
        return 0, 0, None
    if isinstance(spec, str):
        normalized = spec.strip().lower()
        if not normalized or normalized == "auto":
            return 0, 0, None
        if normalized == "all":
            return 1, 1 << 30, None
        if "," in spec or "-" in spec:
            layers: set[int] = set()
            for part in spec.split(","):
                p = part.strip()
                if not p:
                    raise ValueError(f"empty entry in layer selection: {spec!r}")
                if "-" in p:
                    range_parts = p.split("-")
                    if len(range_parts) != 2:
                        raise ValueError(f"invalid layer range: {p!r}")
                    try:
                        start = int(range_parts[0].strip())
                        end = int(range_parts[1].strip())
                    except ValueError as error:
                        raise ValueError(f"invalid layer range indices in {p!r}") from error
                    if start < 0 or end < 0 or start > end:
                        raise ValueError(
                            f"invalid layer range {start}-{end}: indices must be non-negative and start <= end"
                        )
                    layers.update(range(start, end + 1))
                else:
                    try:
                        idx = int(p)
                    except ValueError as error:
                        raise ValueError(f"invalid layer index in {p!r}") from error
                    if idx < 0:
                        raise ValueError(f"invalid layer index {idx}: must be non-negative")
                    layers.add(idx)
            canonical = ",".join(str(x) for x in sorted(layers))
            return 1, len(layers), canonical.encode("utf-8")
        try:
            count = int(spec.strip())
        except ValueError as error:
            raise ValueError(
                f"expected auto, all, a non-negative integer count, or a layer selection; got {spec!r}"
            ) from error
        if count < 0:
            raise ValueError("gpu_layers must be non-negative (None = auto-fit)")
        return 1, min(count, 0xFFFFFFFF), None
    if isinstance(spec, int):
        if spec < 0:
            raise ValueError("gpu_layers must be non-negative (None = auto-fit)")
        return 1, min(spec, 0xFFFFFFFF), None
    if isinstance(spec, (list, tuple, set, range)):
        layers_set: set[int] = set()
        for x in spec:
            idx = int(x)
            if idx < 0:
                raise ValueError(f"invalid layer index {idx}: must be non-negative")
            layers_set.add(idx)
        canonical = ",".join(str(x) for x in sorted(layers_set))
        return 1, len(layers_set), canonical.encode("utf-8")
    raise TypeError(
        f"gpu_layers must be int, str, sequence of ints, or None; got {type(spec).__name__}"
    )


class V2QwenRuntime:
    """Owns a native Qwen or Gemma 4 execution plan and its CUDA state.

    The model must outlive this object.  ``decode_ready`` is deliberately
    exposed so callers cannot confuse the catalog/planning milestone with the
    upcoming one-call native token executor.
    """

    def __init__(
        self,
        model: V2Model,
        *,
        device: int = 0,
        context_limit: int = 0,
        gpu_cache_bytes: int = 0,
        moe_device: str | None = None,
        expert_mode: str | None = None,
        mtp_drafts: int = 0,
        expert_top_k: int = 0,
        expert_top_p: float = 0.0,
        cache_type_k: str = "f16",
        cache_type_v: str = "f16",
        prefill_checkpoint_interval: int = 256,
        prefill_checkpoint_slots: int = 4,
        parallel_sequences: int = 1,
        prompt_cache_mib: int = 0,
        swa_full: bool = False,
        prefill_cache_seed: int | str | None = None,
        expert_paging: str = "auto",
        cpu_prefetch_mib: int = 0,
        cpu_prefetch_auto: bool = False,
        next_layer_prefetch: int = 0,
        cpu_threads: int = 0,
        hybrid_prefill: str | None = None,
        expert_residency: str | None = None,
        dense_requant: str = "off",
        prefill_expert_stream_mib: int = -1,
        routed_moe: bool | None = None,
        scratch_context: int = 0,
        # The caller chose context_limit: the runtime must not shrink it to
        # fit the card. A dense model spills more feed-forward to the host
        # instead; a run that still does not fit is refused with the numbers.
        context_explicit: bool = False,
        # The --image-max-tokens ceiling, so the tower's workspace is reserved
        # at load and the expert cache sizes around it. 0 leaves the workspace
        # to be allocated on first use, which is right for a run with no
        # images and wrong for one with them: by then the cache holds the VRAM.
        vision_max_tokens: int = 0,
        # llama.cpp's -ngl: a dense model's feed-forward blocks, or a MoE
        # model's whole expert layers, kept on the GPU. None auto-fits.
        # Also accepts layer ranges (e.g. '1-10'), specific layers ('1,3,8,10'),
        # or mixed ('1-5,8,10-12').
        gpu_layers: int | str | Sequence[int] | set[int] | None = None,
    ):
        # gpu_cache_bytes is the total CUDA budget (base allocations + expert
        # cache). 0 = auto-fit to free VRAM; any positive value is an exact
        # manual budget.
        if device < 0 or context_limit < 0 or gpu_cache_bytes < 0:
            raise ValueError("native Qwen runtime options must be non-negative")
        explicit_gpu_layers, gpu_layers_count, gpu_layer_selection_bytes = (
            parse_layer_selection(gpu_layers)
        )
        if gpu_layer_selection_bytes:
            layer_count = model.config.get("layer_count")
            model_layer_count = layer_count if isinstance(layer_count, int) else 0
            selected_indices = [
                int(x) for x in gpu_layer_selection_bytes.decode("utf-8").split(",") if x
            ]
            for idx in selected_indices:
                if model_layer_count and idx >= model_layer_count:
                    raise ValueError(
                        f"layer selection index {idx} exceeds model layer count ({model_layer_count})"
                    )
        # Context for the slots past the first. Every slot reserves its whole
        # context at prepare whether a conversation fills it or not, so sizing
        # the side slots for side traffic hands the difference to the expert
        # cache. The native side refuses the combinations that would leave a
        # slot nothing could be routed to.
        if scratch_context < 0:
            raise ValueError("scratch_context must be non-negative")
        # Mid-prefill recurrent-state checkpoints: interval=0 disables them (only
        # the end-of-prompt snapshot is kept). slots is the total snapshot pool.
        if prefill_checkpoint_interval < 0 or prefill_checkpoint_slots < 0:
            raise ValueError("prefill checkpoint options must be non-negative")
        # Independent decode slots (llama.cpp --parallel): each is a full KV +
        # DeltaNet state arena, so side-requests don't evict the main conversation.
        if parallel_sequences < 1:
            raise ValueError("parallel_sequences must be >= 1")
        # Host RAM budget (MiB) for spilling evicted slot state so recycled
        # conversations restore from RAM instead of reprefilling; 0 disables.
        if prompt_cache_mib < 0:
            raise ValueError("prompt_cache_mib must be non-negative")
        if expert_mode is not None and moe_device is not None:
            if _resolve_expert_mode(expert_mode)[0] != _resolve_expert_mode(
                moe_device
            )[0]:
                raise ValueError("expert_mode and moe_device select different policies")
        requested_expert_mode = expert_mode or moe_device or "auto"
        resolved_expert_mode, native_expert_mode, strict_resident = (
            _resolve_expert_mode(requested_expert_mode)
        )
        legacy_policy = resolved_expert_mode in {
            "legacy-hybrid",
            "legacy-paging",
        }
        if prefill_cache_seed is None:
            prefill_cache_seed = "off" if legacy_policy else "auto"
        if expert_residency is None:
            # Decode must be allowed to replace seeded experts. Freezing residency
            # for the whole request left the device cache at whatever the prefill
            # seed guessed -- ~99% of decode expert lookups missed and fell to the
            # CPU. See the expert cache notes in the native runtime.
            expert_residency = "mutable"
        prefill_cache_seed_count, prefill_cache_seed_auto = (
            _normalize_prefill_cache_seed(prefill_cache_seed)
        )
        if expert_paging not in {"auto", "staged", "direct"}:
            raise ValueError("expert_paging must be 'auto', 'staged', or 'direct'")
        if cpu_prefetch_mib < 0:
            raise ValueError("cpu_prefetch_mib must be non-negative")
        if cpu_prefetch_mib and cpu_prefetch_auto:
            raise ValueError("cpu_prefetch_mib and cpu_prefetch_auto are mutually exclusive")
        if not 0 <= next_layer_prefetch <= 64:
            raise ValueError("next_layer_prefetch must be between 0 and 64")
        if cpu_threads < 0:
            raise ValueError('cpu_threads must be non-negative (0 = automatic)')
        if hybrid_prefill is not None and hybrid_prefill not in {"split", "cpu"}:
            raise ValueError("hybrid_prefill must be 'split' or 'cpu'")
        if expert_residency not in {"mutable", "immutable"}:
            raise ValueError("expert_residency must be 'mutable' or 'immutable'")
        if dense_requant not in {"auto", "q8", "off"}:
            raise ValueError("dense_requant must be 'auto', 'q8', or 'off'")
        if prefill_expert_stream_mib < -1 or prefill_expert_stream_mib > 65536:
            raise ValueError(
                "prefill_expert_stream_mib must be -1 (auto), 0 (off), or a "
                "budget in MiB")
        if next_layer_prefetch and mtp_drafts:
            raise ValueError("next_layer_prefetch does not support MTP yet")
        # `auto` expert placement defaults prompt processing to the host, but
        # this used to REPLACE an explicit --hybrid-prefill rather than default
        # it: passing `split` under the default expert mode silently got `cpu`,
        # so the flag did nothing and prefill ran every routed expert on the
        # host. Measured cost of the override on qwen4exp: ~11% of prefill
        # (58.0 -> 64.3 tok/s). None means "not asked", and only that is
        # defaulted.
        effective_hybrid_prefill = hybrid_prefill
        if effective_hybrid_prefill is None:
            effective_hybrid_prefill = (
                "cpu" if resolved_expert_mode == "auto" else "split"
            )
        # The routed MoE path needs four other settings to line up, and its
        # failure mode when they do not is silence: the stream gate closes and
        # prefill runs exactly as before, several times slower, with nothing
        # said. So this supplies each prerequisite only where the caller left it
        # unset, and refuses outright where the caller asked for the opposite.
        # `None` is what makes that distinction expressible, which is why the
        # defaulting lives here and not in the native prepare.
        # None is auto: the native side turns the routed kernels on wherever
        # every expert role has one, and sizes the stream arena to match.
        # An explicit True keeps the old contract of supplying what it needs
        # and refusing the incompatible; the streaming path no longer needs
        # DMA registration (it packs through a pinned mirror), so direct
        # paging and a cache seed are no longer among the prerequisites.
        if routed_moe:
            if hybrid_prefill == "split":
                raise ValueError(
                    "routed_moe needs hybrid_prefill='cpu': the streaming path "
                    "it runs in is gated on host-side prefill placement, and "
                    "'split' leaves the routed experts on the per-route cache "
                    "path instead"
                )
            if hybrid_prefill is None:
                effective_hybrid_prefill = "cpu"
            # -1 is "auto": the native side resolves 256 MiB for routed MMQ
            # (measured optimum) or 48 MiB otherwise, then scales with a
            # pinned→device bandwidth probe. Leave -1 alone so that probe runs.
        effective_expert_residency = expert_residency
        if mtp_drafts < 0 or mtp_drafts > 8:
            raise ValueError("mtp_drafts must be between 0 and 8")
        if expert_top_k < 0:
            raise ValueError("expert_top_k must be non-negative (0 = model default)")
        if not 0.0 <= expert_top_p <= 1.0:
            raise ValueError("expert_top_p must be within [0, 1] (0 = disabled)")
        # KV cache precision per llama.cpp's -ctk/-ctv (Phase 1: f32, f16).
        # turbo3/turbo4 are TurboQuant (arXiv:2504.19874): a fixed rotation plus
        # a Lloyd-Max codebook, at 3.5 and 4.5 bits per value. They need a
        # head_dim that is a power of two between 32 and 512.
        cache_types = CACHE_TYPE_CODES
        if cache_type_k not in cache_types or cache_type_v not in cache_types:
            raise ValueError(
                "cache_type_k/v must be one of " + ", ".join(sorted(cache_types))
            )
        self.model, self._lib = model, model._lib
        self.device = device
        # Free VRAM either side of prepare, so the placement report can show
        # what the card lost beyond the arenas the runtime itemises.
        self.gpu_free_before_prepare: int | None = None
        self.gpu_free_after_prepare: int | None = None
        self.parallel_sequences = parallel_sequences
        self.prompt_cache_mib = prompt_cache_mib
        self.requested_expert_mode = requested_expert_mode
        self.expert_mode = resolved_expert_mode
        self._handle = ctypes.c_void_p()
        # Set by open_expert_profile.
        self.expert_profile: ExpertProfile | None = None
        options = _QwenRuntimeOptions(
            device,
            native_expert_mode,
            mtp_drafts,
            expert_top_k,
            context_limit,
            gpu_cache_bytes,
            expert_top_p,
            cache_types[cache_type_k],
            cache_types[cache_type_v],
            prefill_checkpoint_interval,
            prefill_checkpoint_slots,
            parallel_sequences,
            prompt_cache_mib,
            int(swa_full),
            prefill_cache_seed_count,
            {"auto": 0, "staged": 1, "direct": 2}[expert_paging],
            cpu_prefetch_mib,
            int(cpu_prefetch_auto),
            next_layer_prefetch,
            cpu_threads,
            int(effective_hybrid_prefill == "cpu"),
            int(effective_expert_residency == "immutable"),
            int(prefill_cache_seed_auto),
            int(strict_resident),
            {"auto": 0, "q8": 1, "off": 2}[dense_requant],
            prefill_expert_stream_mib,
            2 if routed_moe is None else int(bool(routed_moe)),
            scratch_context,
            int(context_explicit),
            vision_max_tokens,
            explicit_gpu_layers,
            gpu_layers_count,
            gpu_layer_selection_bytes,
        )
        self._gpu_layer_selection_buf = gpu_layer_selection_bytes
        self._options = options
        model._check(
            self._lib.flyweight_v2_qwen_runtime_create(
                model._handle, ctypes.byref(options), ctypes.byref(self._handle)
            )
        )

    def is_layer_on_gpu(self, layer: int) -> bool:
        """Whether a given layer runs its feed-forward/experts on the GPU."""
        res = self._lib.flyweight_v2_qwen_runtime_layer_on_gpu(
            self._handle, ctypes.c_uint32(layer)
        )
        if res < 0:
            raise IndexError(f"layer index {layer} out of range")
        return bool(res)

    @property
    def gpu_layers(self) -> list[int]:
        """List of layer indices running feed-forward or experts on the GPU."""
        count = int(self.info["layers"])
        return [i for i in range(count) if self.is_layer_on_gpu(i)]

    def close(self) -> None:
        if self._handle:
            self._lib.flyweight_v2_qwen_runtime_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "V2QwenRuntime":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def info(self) -> dict[str, object]:
        value = _QwenRuntimeInfo()
        self.model._check(
            self._lib.flyweight_v2_qwen_runtime_info(self._handle, ctypes.byref(value))
        )
        boolean_fields = {"cuda_ready", "decode_ready"}
        array_fields = {
            "prefix_cache_last_old_tokens",
            "prefix_cache_last_new_tokens",
        }
        result: dict[str, object] = {
            field: bool(getattr(value, field))
            if field in boolean_fields
            else list(getattr(value, field))
            if field in array_fields
            else int(getattr(value, field))
            for field, _ in _QwenRuntimeInfo._fields_
        }
        native_mode = int(result["moe_device"])
        fallback_reason = ""
        resolved_mode = self.expert_mode
        if self.expert_mode in {"auto", "legacy-hybrid"} and native_mode == 1:
            resolved_mode = "cpu"
            fallback_reason = (
                "automatic GPU expert working set did not fit; using CPU experts"
            )
        result.update(
            {
                "requested_expert_mode": self.requested_expert_mode,
                "expert_mode": resolved_mode,
                "expert_mode_alias": (
                    self.requested_expert_mode
                    if self.requested_expert_mode != self.expert_mode
                    else ""
                ),
                "expert_fallback_reason": fallback_reason,
                "cache_type_k": CACHE_TYPE_NAMES.get(
                    int(result["resolved_cache_type_k"]), "?"
                ),
                "cache_type_v": CACHE_TYPE_NAMES.get(
                    int(result["resolved_cache_type_v"]), "?"
                ),
            }
        )
        return result

    def reset(self) -> None:
        self.model._check(self._lib.flyweight_v2_qwen_runtime_reset(self._handle))

    def cancel(self) -> None:
        self.model._check(self._lib.flyweight_v2_qwen_runtime_cancel(self._handle))

    def encode_image(
        self, pixels: bytes | bytearray | memoryview, width: int, height: int
    ) -> "array.array[float]":
        """Run the attached vision tower over one image.

        ``pixels`` is ``height * width * 3`` little-endian float32 values,
        HWC, already normalized with the tower's mean/std and with sides
        resized per ``V2Model.vision_resize``. Returns ``tokens * row_width``
        floats, one row per merged token in row-major grid order.
        """
        vision = self.model.vision
        if vision is None:
            raise V2Error("no vision tower is attached to this model")
        side = int(vision["patch_size"]) * int(vision["spatial_merge_size"])
        if width <= 0 or height <= 0 or width % side or height % side:
            raise V2Error(f"image sides must be positive multiples of {side}")
        view = memoryview(pixels).cast("B")
        expected = width * height * 3 * 4
        if len(view) != expected:
            raise V2Error(f"expected {expected} pixel bytes, got {len(view)}")
        tokens = (width // side) * (height // side)
        capacity = tokens * int(vision["row_width"])
        output = (ctypes.c_float * capacity)()
        source = (ctypes.c_char * len(view)).from_buffer_copy(view)
        self.model._check(
            self._lib.flyweight_v2_qwen_vision_encode(
                self._handle, source, int(width), int(height), output, capacity
            )
        )
        result = array.array("f")
        result.frombytes(bytes(output))
        return result

    def dump_kv(self, layer: int, path: str) -> None:
        """Write one attention layer's live KV window for bench_turboquant.

        Decodes whatever precision the cache runs at to f32, so the dump shows
        the distribution the codec would really see. Requires at least one
        decoded token, and the layer must be an attention layer rather than a
        Gated DeltaNet one.
        """
        self.model._check(
            self._lib.flyweight_v2_qwen_runtime_dump_kv(
                self._handle, ctypes.c_uint32(layer), str(path).encode("utf-8")
            )
        )

    # Runtime options that only decide where things run or how much is held,
    # never what a cached state means: a saved conversation stays valid across
    # them. Everything else is in the fingerprint, so an option added later
    # invalidates saved caches until someone decides it belongs here -- the
    # safe direction to be wrong in. The cache types are replaced by the
    # resolved ones, which is what "auto" actually picked.
    _PROMPT_CACHE_PLACEMENT_OPTIONS = frozenset({
        "device", "moe_device", "context_limit", "gpu_cache_bytes",
        "cache_type_k", "cache_type_v",
        "prefill_checkpoint_interval", "prefill_checkpoint_slots",
        "parallel_sequences", "prompt_cache_mib", "prefill_cache_seed",
        "expert_paging", "cpu_prefetch_mib", "cpu_prefetch_auto",
        "next_layer_prefetch", "cpu_threads", "hybrid_prefill_cpu",
        "immutable_residency", "prefill_cache_seed_auto", "strict_resident",
        "prefill_expert_stream_mib", "scratch_context", "context_explicit",
        "vision_max_tokens", "gpu_layers_explicit",
        "gpu_layers", "gpu_layer_selection",
    })

    def prompt_cache_fingerprint(self) -> str:
        """What a saved prompt cache depends on, as one stable string.

        The weights (each file by path, size and modification time), the
        native library build, the resolved KV cache types, and every runtime
        option that can change what a cached state means. The native side
        stores it in each file and skips any whose string differs; it also
        checks the state layout itself, which catches a mismatch this misses
        but not one that keeps the layout and changes the meaning. Needs a
        prepared runtime, because "auto" cache types resolve at prepare.
        """
        def identity(path: Path | None) -> list[object] | None:
            if path is None:
                return None
            stat = path.stat()
            return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]

        info = self.info
        options = {
            name: getattr(self._options, name)
            for name, _ in _QwenRuntimeOptions._fields_
            if name not in self._PROMPT_CACHE_PLACEMENT_OPTIONS
        }
        return json.dumps({
            "format": 1,
            "model": identity(self.model.path),
            "mtp_model": identity(self.model.mtp_model_path),
            "ple": identity(self.model.ple_path),
            "mmproj": identity(self.model.mmproj_path),
            "native": identity(Path(self._lib._name)),
            "cache_type_k": info["cache_type_k"],
            "cache_type_v": info["cache_type_v"],
            "options": options,
        }, sort_keys=True)

    def save_prompt_cache(self, directory: str | Path, fingerprint: str) -> int:
        """Spill every slot into the host prompt cache and write it to disk.

        Returns how many entries were written; one already on disk unchanged
        is not rewritten. Must not run beside a generation.
        """
        written = ctypes.c_uint64()
        self.model._check(
            self._lib.flyweight_v2_qwen_prompt_cache_save(
                self._handle, str(directory).encode("utf-8"),
                fingerprint.encode("utf-8"), ctypes.byref(written),
            )
        )
        return int(written.value)

    def load_prompt_cache(
        self, directory: str | Path, fingerprint: str
    ) -> tuple[int, int]:
        """Read saved entries back into the host prompt cache, newest first.

        Returns (entries, bytes) loaded. Entries whose fingerprint or state
        layout does not match this runtime are skipped, as are any past the
        cache's budget.
        """
        loaded = ctypes.c_uint64()
        size = ctypes.c_uint64()
        self.model._check(
            self._lib.flyweight_v2_qwen_prompt_cache_load(
                self._handle, str(directory).encode("utf-8"),
                fingerprint.encode("utf-8"), ctypes.byref(loaded),
                ctypes.byref(size),
            )
        )
        return int(loaded.value), int(size.value)

    def imatrix_entries(self) -> list[tuple[str, list[float], int]]:
        """The importance matrix the run accumulated: (name, sums, rows) each.

        Sums are per-input-channel sums of squared activations, in the layout
        the imatrix file format stores (per-expert rows concatenated for a
        stacked tensor). Empty unless the runtime was prepared with
        FLYWEIGHT_IMATRIX=1 and has prefilled something since.
        """
        count = ctypes.c_uint64(0)
        self.model._check(
            self._lib.flyweight_v2_qwen_imatrix_count(
                self._handle, ctypes.byref(count)
            )
        )
        entries: list[tuple[str, list[float], int]] = []
        for slot in range(count.value):
            name = ctypes.create_string_buffer(512)
            width = ctypes.c_uint64(0)
            rows = ctypes.c_uint64(0)
            self.model._check(
                self._lib.flyweight_v2_qwen_imatrix_entry(
                    self._handle, ctypes.c_uint64(slot),
                    name, ctypes.c_uint64(len(name)),
                    None, ctypes.c_uint64(0),
                    ctypes.byref(width), ctypes.byref(rows),
                )
            )
            sums = (ctypes.c_float * width.value)()
            self.model._check(
                self._lib.flyweight_v2_qwen_imatrix_entry(
                    self._handle, ctypes.c_uint64(slot),
                    None, ctypes.c_uint64(0),
                    sums, ctypes.c_uint64(width.value),
                    ctypes.byref(width), ctypes.byref(rows),
                )
            )
            entries.append(
                (name.value.decode("utf-8"), list(sums), rows.value)
            )
        return entries

    def prepare(self) -> None:
        """Allocate native CUDA arenas and upload persistent model weights."""
        self.gpu_free_before_prepare = self._gpu_free()
        self.model._check(self._lib.flyweight_v2_qwen_runtime_prepare(self._handle))
        self.gpu_free_after_prepare = self._gpu_free()

    def _gpu_free(self) -> int | None:
        if V2Model.active_backend() not in GPU_BACKENDS:
            return None
        try:
            return int(V2Model.gpu_info(self.device)["free_memory"])
        except V2Error:
            return None

    @property
    def placement(self) -> dict[str, int]:
        """Where prepare put weights and arenas; see FlyweightV2PlacementPlan."""
        value = _PlacementPlan()
        self.model._check(
            self._lib.flyweight_v2_qwen_runtime_plan(self._handle, ctypes.byref(value))
        )
        plan = {field: int(getattr(value, field)) for field, _ in _PlacementPlan._fields_}
        if self.gpu_free_before_prepare is not None and self.gpu_free_after_prepare is not None:
            plan["gpu_used_by_prepare_bytes"] = max(
                0, self.gpu_free_before_prepare - self.gpu_free_after_prepare)
        return plan

    def synchronize(self) -> None:
        self.model._check(self._lib.flyweight_v2_qwen_runtime_synchronize(self._handle))

    def decode(self, input_token: int) -> int:
        """Run one complete greedy token step inside native C++/CUDA."""
        output = ctypes.c_uint32()
        self.model._check(
            self._lib.flyweight_v2_qwen_runtime_decode(
                self._handle, input_token, ctypes.byref(output)
            )
        )
        return int(output.value)

    def score(
        self,
        tokens: Sequence[int],
        first: int,
        *,
        window: int = 1,
        top: int = 0,
        ids: Any = None,
    ) -> dict[str, Any]:
        """What the model gives each token of a text it is made to read.

        `tokens[:first]` is read as a prompt; every later token goes through
        the reply path, `window` at a time (1, or up to drafts + 1 for the pass
        that checks drafts). Returns numpy arrays with a row per token from
        `first` on: `target` (its log-probability), `best` (the likeliest
        token), `picked` (the engine's own choice), and `ids` with `logprobs`:
        the `top` likeliest, or those of the `ids` array given (rows x n;
        entries outside the vocabulary are skipped).

        Prompt reuse applies as in a chat. Call `reset` first for a fresh read.
        """
        if _numpy is None:
            raise V2Error("scoring needs numpy")
        if not hasattr(self._lib, "flyweight_v2_qwen_runtime_score"):
            raise V2Error("the native library has no scoring; rebuild it")
        rows = len(tokens) - first
        if first < 2 or rows < 1:
            raise ValueError("scoring needs two prompt tokens and one to score")
        text = _numpy.ascontiguousarray(tokens, dtype=_numpy.uint32)
        if ids is not None:
            wanted = _numpy.array(ids, dtype=_numpy.uint32, order="C")
            if wanted.ndim != 2 or wanted.shape[0] != rows:
                raise ValueError(f"ids must have {rows} rows")
        else:
            wanted = _numpy.zeros((rows, top), dtype=_numpy.uint32)
        logprobs = _numpy.zeros(wanted.shape, dtype=_numpy.float32)
        target = _numpy.zeros(rows, dtype=_numpy.float32)
        best, picked = (_numpy.zeros(rows, dtype=_numpy.uint32) for _ in range(2))
        self.model._check(
            self._lib.flyweight_v2_qwen_runtime_score(
                self._handle, text.ctypes.data, len(text), first, window,
                wanted.shape[1], 0 if ids is None else 1, wanted.ctypes.data,
                logprobs.ctypes.data, target.ctypes.data, best.ctypes.data,
                picked.ctypes.data,
            )
        )
        return {"target": target, "best": best, "picked": picked,
                "ids": wanted, "logprobs": logprobs}

    def generate(self, prompt_tokens: list[int], max_tokens: int, callback) -> None:
        """Run prompt ingestion and greedy decode inside the native token loop.

        Runs to `max_tokens` and does NOT stop at end-of-turn: the loop has no
        stop set, so a caller that wants one returns False from `callback` --
        which is how a fixed-length benchmark and a real generation can share
        it. Left to run past the model's own end token, generation continues
        into invented turns (`<|im_end|><|im_start|>Human...`), so anything
        showing output to a person wants the callback to stop.

        The cooperative engine (`task_submit`) takes a stop-token list instead
        and is what the server uses.
        """
        if not prompt_tokens:
            raise ValueError("prompt_tokens must not be empty")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        values = (ctypes.c_uint32 * len(prompt_tokens))(*prompt_tokens)
        callback_error: list[BaseException] = []

        def receive(token: int, _user: int) -> int:
            try:
                return 0 if callback(int(token)) is not False else 1
            except BaseException as error:
                callback_error.append(error)
                return 1

        callback_ref = _TokenCallback(receive)
        self.model._check(
            self._lib.flyweight_v2_qwen_runtime_generate(
                self._handle,
                values,
                len(prompt_tokens),
                max_tokens,
                callback_ref,
                None,
            )
        )
        if callback_error:
            raise callback_error[0]

    def task_submit(
        self,
        prompt_tokens: list[int],
        max_tokens: int,
        stop_tokens: tuple[int, ...] | list[int] = (),
        *,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.95,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        penalty_window: int = 64,
        seed: int | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_format: Mapping[str, Any] | None = None,
        forbid_tool_calls: bool = False,
        images: Sequence["PromptImage"] | None = None,
        anchor: int = 0,
    ) -> int:
        """Queue a request on the cooperative engine; returns its task id.

        `anchor` is where the prompt's shared opening ends -- the system prompt
        and tool declarations -- or 0 when unknown. The first prefill
        checkpoint goes there, so a later prompt repeating that opening (a new
        session, a subagent) reuses all of it rather than the nearest spread
        checkpoint below it.

        `images` are the prompt's pictures for a model with a vision tower:
        each a PromptImage whose pixels are already resized and normalized
        (see V2Model.vision_resize) and whose token_offset points at the
        first of its placeholder tokens in `prompt_tokens`.

        `tools` constrains the sampler while a tool call is open, so a required
        parameter cannot be skipped: each entry is `{"name": str, "parameters":
        [{"name": str, "required": bool}]}`. `response_format` constrains the
        visible answer to one JSON value: `{"shape": "object" | "array" |
        "value", "thinking_open": bool}`. `forbid_tool_calls` is for a request
        that declared no tools: the sampler refuses to open tool markup, which
        nothing downstream would parse. Omitting all three samples freely.

        The wire spec stays the bare tool array unless a response format or
        the ban is present, so an older native library keeps parsing what it
        always did.
        """
        if not prompt_tokens:
            raise ValueError("prompt_tokens must not be empty")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if not 0.0 <= min_p <= 1.0:
            raise ValueError("min_p must be in [0, 1]")
        values = (ctypes.c_uint32 * len(prompt_tokens))(*prompt_tokens)
        stops = (ctypes.c_uint32 * len(stop_tokens))(*stop_tokens) if stop_tokens else None
        task_id = ctypes.c_uint64()
        specification = _constraint_specification(
            tools, response_format, forbid_tool_calls
        )
        holders: list[Any] = []
        entries: Any = None
        if images:
            # Pixel buffers must outlive the call: the native side copies
            # them during submit, so keeping the ctypes views in a list here
            # is enough.
            entries = (_QwenImage * len(images))()
            for index, image in enumerate(images):
                view = memoryview(image.pixels).cast("B")
                expected = image.width * image.height * 3 * 4
                if len(view) != expected:
                    raise V2Error(
                        f"image {index}: expected {expected} pixel bytes, got {len(view)}"
                    )
                holder = (ctypes.c_char * len(view)).from_buffer_copy(view)
                holders.append(holder)
                entries[index].pixels = ctypes.cast(holder, ctypes.c_void_p)
                entries[index].width = image.width
                entries[index].height = image.height
                entries[index].token_offset = image.token_offset
                entries[index].hash = image.hash & ((1 << 64) - 1)
        self.model._check(
            self._lib.flyweight_v2_qwen_task_submit_anchored(
                self._handle,
                values,
                len(prompt_tokens),
                max_tokens,
                stops,
                len(stop_tokens),
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty,
                presence_penalty,
                frequency_penalty,
                penalty_window,
                0 if seed is None else seed & ((1 << 64) - 1),
                int(seed is not None),
                specification,
                entries,
                len(images) if images else 0,
                max(0, int(anchor)),
                ctypes.byref(task_id),
            )
        )
        del holders
        return int(task_id.value)

    def engine_step(self, capacity: int = 256) -> list[tuple[int, int, int]]:
        """Run one engine scheduling cycle; returns (task_id, token, kind) events."""
        events = (_QwenTaskEvent * capacity)()
        count = ctypes.c_uint64()
        self.model._check(
            self._lib.flyweight_v2_qwen_engine_step(
                self._handle, events, capacity, ctypes.byref(count)
            )
        )
        return [
            (int(e.task_id), int(e.token), int(e.kind))
            for e in events[: count.value]
        ]

    def engine_idle_maintenance(self) -> None:
        """Do the deferrable housekeeping while no task is waiting on the GPU.

        Spilling a displaced conversation to the host prompt cache is 878 MiB
        of copying on the 27B. Admission used to pay it in front of the next
        prompt; doing it here moves it into the gap between requests.
        """
        self.model._check(
            self._lib.flyweight_v2_qwen_engine_idle_maintenance(self._handle)
        )
        if self.expert_profile is not None:
            self.expert_profile.save(self)

    def open_expert_profile(self, model_path: str | os.PathLike[str]) -> int:
        """Start with the experts earlier runs of this model used most.

        Call after :meth:`prepare`. From then on the engine's idle moments save
        what this run adds. Returns how many experts moved to the GPU.
        """
        from .expert_profile import ExpertProfile, profile_path

        path = profile_path(model_path)
        if path is None or not int(self.info["expert_cache_slots"]):
            return 0
        self.expert_profile = ExpertProfile(path)
        return self.expert_profile.load(self)

    def read_expert_profile(self) -> array.array[float]:
        """How often this run's replies used each expert, layer by layer."""
        count = ctypes.c_uint64()
        read = self._lib.flyweight_v2_qwen_expert_profile_read
        self.model._check(read(self._handle, None, 0, ctypes.byref(count)))
        uses = (ctypes.c_float * count.value)()
        if count.value:
            self.model._check(
                read(self._handle, uses, count.value, ctypes.byref(count))
            )
        return array.array("f", uses)

    def load_expert_profile(self, uses: Sequence[float]) -> int:
        """Fill the GPU expert cache with the experts such counts rank highest.

        Call after :meth:`prepare` and before the first request. Returns how
        many moved in: 0 where the runtime has no expert cache to fill.
        """
        placed = ctypes.c_uint64()
        self.model._check(
            self._lib.flyweight_v2_qwen_expert_profile_load(
                self._handle,
                (ctypes.c_float * len(uses))(*uses),
                len(uses),
                ctypes.byref(placed),
            )
        )
        return placed.value

    def task_cancel(self, task_id: int) -> None:
        self.model._check(self._lib.flyweight_v2_qwen_task_cancel(self._handle, task_id))

    def task_error(self, task_id: int) -> str:
        """The native exception text behind a task's error event, or ''."""
        buffer = ctypes.create_string_buffer(1024)
        length = ctypes.c_uint64()
        self.model._check(
            self._lib.flyweight_v2_qwen_task_error(
                self._handle, task_id, buffer, len(buffer), ctypes.byref(length)
            )
        )
        if length.value >= len(buffer):
            buffer = ctypes.create_string_buffer(int(length.value) + 1)
            self.model._check(
                self._lib.flyweight_v2_qwen_task_error(
                    self._handle, task_id, buffer, len(buffer), ctypes.byref(length)
                )
            )
        return buffer.value.decode("utf-8", errors="replace")


class V2KvCache:
    def __init__(
        self,
        cache_keys_ptr: int,
        cache_values_ptr: int,
        capacity: int,
        kv_heads: int,
        head_dim: int,
    ):
        self._lib = _library()
        self._handle = ctypes.c_void_p()
        status = self._lib.flyweight_v2_kv_cache_create(
            cache_keys_ptr,
            cache_values_ptr,
            capacity,
            kv_heads,
            head_dim,
            ctypes.byref(self._handle),
        )
        if status:
            message = (
                self._lib.flyweight_v2_last_error()
                or b"native v2 KV cache creation failed"
            )
            raise V2Error(message.decode(errors="replace"))

    def close(self) -> None:
        if self._handle:
            self._lib.flyweight_v2_kv_cache_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "V2KvCache":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def position(self) -> int:
        value = ctypes.c_int32()
        status = self._lib.flyweight_v2_kv_cache_position(
            self._handle, ctypes.byref(value)
        )
        if status:
            raise V2Error("native v2 KV cache position query failed")
        return int(value.value)

    def reset(self) -> None:
        status = self._lib.flyweight_v2_kv_cache_reset(self._handle)
        if status:
            raise V2Error("native v2 KV cache reset failed")

    def decoder_attention_step(
        self,
        input_ptr: int,
        norm_weights_ptr: int,
        normalized_ptr: int,
        qkv_packed_ptr: int,
        qkv_scales_ptr: int,
        qkv_ptr: int,
        attention_output_ptr: int,
        out_packed_ptr: int,
        out_scales_ptr: int,
        output_ptr: int,
        hidden_size: int,
        heads: int,
        epsilon: float,
        one_centered: bool = True,
    ) -> None:
        status = self._lib.flyweight_v2_gpu_decoder_attention_cached(
            self._handle,
            input_ptr,
            norm_weights_ptr,
            normalized_ptr,
            qkv_packed_ptr,
            qkv_scales_ptr,
            qkv_ptr,
            attention_output_ptr,
            out_packed_ptr,
            out_scales_ptr,
            output_ptr,
            hidden_size,
            heads,
            epsilon,
            int(one_centered),
        )
        if status:
            message = (
                self._lib.flyweight_v2_last_error()
                or b"native v2 cached decoder step failed"
            )
            raise V2Error(message.decode(errors="replace"))


class V2Diffusion:
    """Z-Image-Turbo on the native tower: text encoder, DiT and VAE decoder.

    The three ``V2Model`` handles are the diffusers component directories
    (``text_encoder``, ``transformer``, ``vae``) opened as models; they must
    outlive the tower. Latents are ``[16][height/8][width/8]`` float32 arrays,
    images come back as ``height*width*3`` interleaved RGB bytes.

    ``max_width`` / ``max_height`` cap what a request may ask for; zero means
    the model's own largest side. The workspace behind them starts at 1024x1024
    (or the cap, if smaller) and grows on demand unless ``reserve`` asks for
    the whole cap at create -- the guarantee, at the cost of holding the
    memory from the start.

    ``weights`` places the encoder's and DiT's weights: ``"device"``,
    ``"host"`` (pinned host memory, streamed a layer at a time through a few
    hundred MiB of device memory, so a chat model can share the card), or
    ``"auto"`` (host when they would take more than half the card).
    ``precision`` is ``"fast"`` (Q8 activations, bf16 attention and
    convolutions on tensor cores), ``"balanced"`` (bf16 activations into a
    tensor-core GEMM over the stored Q8_0 weights, bf16 attention and
    convolutions) or ``"exact"`` (f32 everywhere but the stored weights;
    several times slower).
    """

    def __init__(
        self,
        encoder: V2Model,
        transformer: V2Model,
        vae: V2Model,
        *,
        device: int = 0,
        max_width: int = 0,
        max_height: int = 0,
        max_prompt_tokens: int = 512,
        weights: str = "auto",
        precision: str = "fast",
        reserve: bool = False,
    ) -> None:
        if weights not in DIFFUSION_WEIGHTS:
            raise ValueError(f"weights must be one of {sorted(DIFFUSION_WEIGHTS)}")
        if precision not in DIFFUSION_PRECISION:
            raise ValueError(f"precision must be one of {sorted(DIFFUSION_PRECISION)}")
        self._lib = _library()
        self._models = (encoder, transformer, vae)
        self._handle = ctypes.c_void_p()
        self.max_width = max_width
        self.max_height = max_height
        self.max_prompt_tokens = max_prompt_tokens
        self.caption_width = int(str(encoder.config.get("hidden_size", 0)))
        self._check(
            self._lib.flyweight_v2_diffusion_create(
                encoder._handle, transformer._handle, vae._handle,
                ctypes.c_int32(device), ctypes.c_uint32(max_width),
                ctypes.c_uint32(max_height), ctypes.c_uint32(max_prompt_tokens),
                ctypes.c_uint32(DIFFUSION_WEIGHTS[weights] | DIFFUSION_PRECISION[precision]
                                | (DIFFUSION_RESERVE if reserve else 0)),
                ctypes.byref(self._handle),
            )
        )
        # Geometry follows from which image model the snapshot held, so read it
        # back rather than assuming one model's.
        geometry = self.info
        # A zero cap meant the model's own maximum; read back what that was.
        self.max_width = int(geometry["max_width"])
        self.max_height = int(geometry["max_height"])
        self.latent_stride = int(geometry["latent_stride"])
        self.latent_channels = int(geometry["latent_channels"])
        self.output_channels = int(geometry["output_channels"])
        self.size_multiple = int(geometry["size_multiple"])
        self.default_steps = int(geometry["default_steps"])
        self.default_shift = float(geometry["default_shift"])

    @property
    def info(self) -> dict[str, int | bool | float]:
        """Where the weights ended up and what the tower holds on the device."""
        value = _DiffusionInfo()
        self._check(self._lib.flyweight_v2_diffusion_info(self._handle, ctypes.byref(value)))
        return {
            "host_weights": bool(value.host_weights),
            "exact": bool(value.exact),
            "balanced": bool(value.balanced),
            "max_width": int(value.max_width),
            "max_height": int(value.max_height),
            "device_bytes": int(value.device_bytes),
            "host_bytes": int(value.host_bytes),
            "latent_stride": int(value.latent_stride),
            "size_multiple": int(value.size_multiple),
            "output_channels": int(value.output_channels),
            "latent_channels": int(value.latent_channels),
            "default_steps": int(value.default_steps),
            "default_shift": float(value.default_shift),
        }

    def close(self) -> None:
        if self._handle:
            self._lib.flyweight_v2_diffusion_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _check(self, status: int) -> None:
        if status:
            message = self._lib.flyweight_v2_last_error() or b"native v2 error"
            raise V2Error(message.decode(errors="replace"))

    @staticmethod
    def _floats(values: Any, count: int, name: str) -> "array.array[float]":
        data = values if isinstance(values, array.array) and values.typecode == "f" else array.array("f", values)
        if len(data) != count:
            raise ValueError(f"{name} must hold {count} floats, got {len(data)}")
        return data

    def encode_text(self, tokens: Sequence[int]) -> "array.array[float]":
        """hidden_states[-2] of the encoder: ``len(tokens) * caption_width`` floats."""
        ids = (ctypes.c_uint32 * len(tokens))(*tokens)
        out = array.array("f", bytes(4 * len(tokens) * self.caption_width))
        buffer = (ctypes.c_float * len(out)).from_buffer(out)
        self._check(
            self._lib.flyweight_v2_diffusion_encode_text(
                self._handle, ids, ctypes.c_uint64(len(tokens)), buffer, ctypes.c_uint64(len(out))
            )
        )
        return out

    def transformer_step(
        self, latents: Any, latent_h: int, latent_w: int, caption: Any, caption_tokens: int, time: float
    ) -> "array.array[float]":
        """One DiT forward: the raw model output for the latents."""
        count = self.latent_channels * latent_h * latent_w
        x = self._floats(latents, count, "latents")
        c = self._floats(caption, caption_tokens * self.caption_width, "caption")
        out = array.array("f", bytes(4 * count))
        self._check(
            self._lib.flyweight_v2_diffusion_transformer_step(
                self._handle,
                (ctypes.c_float * count).from_buffer(x), ctypes.c_uint32(latent_h), ctypes.c_uint32(latent_w),
                (ctypes.c_float * len(c)).from_buffer(c), ctypes.c_uint64(caption_tokens),
                ctypes.c_float(time), (ctypes.c_float * count).from_buffer(out),
            )
        )
        return out

    def decode_latents(self, latents: Any, latent_h: int, latent_w: int) -> bytes:
        """VAE decode, interleaved 8-bit pixels: RGB, or RGBA where the model has alpha."""
        count = self.latent_channels * latent_h * latent_w
        x = self._floats(latents, count, "latents")
        stride, channels = self.latent_stride, self.output_channels
        rgb = ctypes.create_string_buffer(latent_h * stride * latent_w * stride * channels)
        self._check(
            self._lib.flyweight_v2_diffusion_decode_latents(
                self._handle, (ctypes.c_float * count).from_buffer(x),
                ctypes.c_uint32(latent_h), ctypes.c_uint32(latent_w), rgb,
            )
        )
        return rgb.raw

    def generate(
        self,
        tokens: Sequence[int],
        width: int,
        height: int,
        *,
        steps: int | None = None,
        shift: float | None = None,
        seed: int = 0,
        caption_drop: int = 0,
        initial_latents: Any = None,
        progress: Any = None,
    ) -> bytes:
        """The whole pipeline: ``width*height*output_channels`` interleaved bytes.

        ``caption_drop`` leading tokens are encoded but kept out of the
        conditioning, which is how a prompt with a system-role prefix reaches
        Qwen-Image-2.1's transformer.

        ``steps`` and ``shift`` default to the model's own; a ``shift`` of zero
        means the sampler's shift follows the image's token count, which is how
        Qwen-Image-2.1 is sampled.

        ``progress(step, steps)`` is called after the encoder and after each
        denoising step; returning a true value cancels the run.
        """
        ids = (ctypes.c_uint32 * len(tokens))(*tokens)
        stride = self.latent_stride
        rgb = ctypes.create_string_buffer(width * height * self.output_channels)
        latents = None
        if initial_latents is not None:
            latents = self._floats(
                initial_latents,
                self.latent_channels * (height // stride) * (width // stride),
                "initial_latents",
            )

        def on_progress(_user: Any, step: int, total: int) -> int:
            if progress is None:
                return 0
            return 1 if progress(step, total) else 0

        callback = _DiffusionProgress(on_progress)
        self._check(
            self._lib.flyweight_v2_diffusion_generate(
                self._handle, ids, ctypes.c_uint64(len(tokens)), ctypes.c_uint32(caption_drop),
                ctypes.c_uint32(width), ctypes.c_uint32(height),
                ctypes.c_uint32(self.default_steps if steps is None else steps),
                ctypes.c_float(self.default_shift if shift is None else shift),
                ctypes.c_uint64(seed),
                (ctypes.c_float * len(latents)).from_buffer(latents) if latents is not None else None,
                callback, None, rgb,
            )
        )
        return rgb.raw

    def edit(
        self,
        tokens: Sequence[int],
        images: Sequence[tuple[bytes, int, int, int]],
        width: int,
        height: int,
        *,
        steps: int | None = None,
        shift: float | None = None,
        seed: int = 0,
        caption_drop: int = 0,
        initial_latents: Any = None,
        progress: Any = None,
    ) -> bytes:
        """``generate`` with condition images (Qwen-Image-2.1 only).

        Each image is ``(rgba_bytes, width, height, token_offset)``: RGBA at a
        size whose sides are multiples of 32, and where its run of
        ``<|image_pad|>`` tokens -- ``(width // 32) * (height // 32)`` of them
        -- starts in ``tokens``.
        """
        ids = (ctypes.c_uint32 * len(tokens))(*tokens)
        buffers, records = self._image_records(images)
        rgb = ctypes.create_string_buffer(width * height * self.output_channels)
        latents = None
        if initial_latents is not None:
            stride = self.latent_stride
            latents = self._floats(
                initial_latents, self.latent_channels * (height // stride) * (width // stride),
                "initial_latents")

        def on_progress(_user: Any, step: int, total: int) -> int:
            if progress is None:
                return 0
            return 1 if progress(step, total) else 0

        callback = _DiffusionProgress(on_progress)
        self._check(
            self._lib.flyweight_v2_diffusion_edit(
                self._handle, ids, ctypes.c_uint64(len(tokens)), ctypes.c_uint32(caption_drop),
                records, ctypes.c_uint32(len(images)),
                ctypes.c_uint32(width), ctypes.c_uint32(height),
                ctypes.c_uint32(self.default_steps if steps is None else steps),
                ctypes.c_float(self.default_shift if shift is None else shift),
                ctypes.c_uint64(seed),
                (ctypes.c_float * len(latents)).from_buffer(latents) if latents is not None else None,
                callback, None, rgb,
            )
        )
        del buffers
        return rgb.raw

    @staticmethod
    def _image_records(images: Sequence[tuple[bytes, int, int, int]]) -> tuple[list, Any]:
        buffers = [ctypes.create_string_buffer(rgba, len(rgba)) for rgba, _, _, _ in images]
        records = (_DiffusionImage * max(1, len(images)))()
        for index, ((rgba, image_width, image_height, offset), buffer) in enumerate(zip(images, buffers)):
            if len(rgba) != image_width * image_height * 4:
                raise ValueError("condition image bytes do not match width * height * 4")
            records[index] = _DiffusionImage(
                ctypes.cast(buffer, ctypes.c_void_p), image_width, image_height, offset)
        return buffers, records

    def encode_prompt(self, tokens: Sequence[int], images: Sequence[tuple[bytes, int, int, int]]) -> "array.array[float]":
        """The text encoder over a prompt with images in its token runs: ``len(tokens) * caption_width`` floats."""
        ids = (ctypes.c_uint32 * len(tokens))(*tokens)
        buffers, records = self._image_records(images)
        out = array.array("f", bytes(4 * len(tokens) * self.caption_width))
        buffer = (ctypes.c_float * len(out)).from_buffer(out)
        self._check(
            self._lib.flyweight_v2_diffusion_encode_prompt(
                self._handle, ids, ctypes.c_uint64(len(tokens)), records, ctypes.c_uint32(len(images)),
                buffer, ctypes.c_uint64(len(out)),
            )
        )
        del buffers
        return out

    def encode_vision(self, rgba: bytes, width: int, height: int) -> list["array.array[float]"]:
        """The vision tower's planes for one RGBA image, each ``tokens * caption_width`` floats."""
        tokens = (width // 32) * (height // 32)
        capacity = tokens * self.caption_width * 8
        out = array.array("f", bytes(4 * capacity))
        planes = ctypes.c_uint32(0)
        pixels = ctypes.create_string_buffer(rgba, len(rgba))
        self._check(
            self._lib.flyweight_v2_diffusion_encode_vision(
                self._handle, pixels, ctypes.c_uint32(width), ctypes.c_uint32(height),
                (ctypes.c_float * capacity).from_buffer(out), ctypes.c_uint64(capacity), ctypes.byref(planes),
            )
        )
        size = tokens * self.caption_width
        return [out[i * size:(i + 1) * size] for i in range(planes.value)]

    def encode_image(self, rgba: bytes, width: int, height: int) -> "array.array[float]":
        """The autoencoder's normalized latents of one RGBA image: ``latent_channels * (h/16) * (w/16)`` floats."""
        stride = self.latent_stride
        count = self.latent_channels * (height // stride) * (width // stride)
        out = array.array("f", bytes(4 * count))
        pixels = ctypes.create_string_buffer(rgba, len(rgba))
        self._check(
            self._lib.flyweight_v2_diffusion_encode_image(
                self._handle, pixels, ctypes.c_uint32(width), ctypes.c_uint32(height),
                (ctypes.c_float * count).from_buffer(out), ctypes.c_uint64(count),
            )
        )
        return out
