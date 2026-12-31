#pragma once

#include <stdint.h>

#if defined(_WIN32)
#  if defined(FLYWEIGHT_V2_BUILD)
#    define FLYWEIGHT_V2_API __declspec(dllexport)
#  else
#    define FLYWEIGHT_V2_API __declspec(dllimport)
#  endif
#else
#  define FLYWEIGHT_V2_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FlyweightV2Model FlyweightV2Model;
typedef struct FlyweightV2KvCache FlyweightV2KvCache;
typedef struct FlyweightV2QwenRuntime FlyweightV2QwenRuntime;
typedef struct FlyweightV2Deepseek4Runtime FlyweightV2Deepseek4Runtime;
typedef struct FlyweightV2DsparkRuntime FlyweightV2DsparkRuntime;
typedef struct FlyweightV2Deepseek4Snapshot FlyweightV2Deepseek4Snapshot;

typedef struct FlyweightV2ModelInfo {
    uint32_t gguf_version;
    uint64_t tensor_count;
    uint64_t metadata_count;
    uint64_t file_size;
    uint32_t alignment;
    char architecture[64];
    char name[128];
    char format[32];
} FlyweightV2ModelInfo;

typedef struct FlyweightV2TensorInfo {
    uint32_t dimensions;
    uint64_t shape[4];
    uint32_t ggml_type;
    uint64_t offset;
    uint64_t size;
    char name[192];
} FlyweightV2TensorInfo;
typedef struct FlyweightV2ModelConfig {
    char architecture[64];
    uint32_t hidden_size, layer_count, attention_heads, attention_kv_heads;
    uint32_t context_length, intermediate_size, expert_count;
    uint32_t expert_used_count, vocabulary_size;
    uint32_t rotary_dimension, full_attention_interval, sliding_window;
    uint32_t sliding_window_pattern_length;
    float rms_norm_epsilon, rope_freq_base;
    /* Terminator ids straight from the GGUF tokenizer metadata. UINT32_MAX when
       the key is absent. `eot` ends one chat turn where `eos` ends generation;
       models that close a turn with a dedicated end-of-turn token never emit
       `eos` in conversation, so a stop set built from `eos` alone runs on. */
    uint32_t eos_token_id, eot_token_id, bos_token_id;
    /* DeepSeek-V4 (`deepseek4`) geometry. Zero on every other architecture.
       `compress_ratios_length` is the length of the per-layer attention-kind
       array, which does not fit a flat struct; read it with
       flyweight_v2_model_compress_ratios. */
    uint32_t q_lora_rank, kv_lora_rank, output_lora_rank, output_group_count;
    uint32_t indexer_head_count, indexer_key_length, indexer_top_k;
    uint32_t hyper_connection_count, sinkhorn_iterations;
    uint32_t expert_shared_count, hash_layer_count, compress_ratios_length;
    float sinkhorn_epsilon, compress_rope_freq_base;
    /* YaRN rope extension, needed by the compressed layers. A zero factor means
       the checkpoint asked for no scaling. */
    float rope_scaling_factor, yarn_beta_fast, yarn_beta_slow;
    uint32_t rope_original_context_length;
    uint32_t draft_block_size, target_layers_length, mask_token_id;
    /* Head-output transforms. `logit_scale` multiplies the logits and
       `final_logit_softcap` tanh-compresses them; zero means the checkpoint
       asked for neither. Both are monotonic, so they change sampling but never
       a greedy argmax. */
    float logit_scale, final_logit_softcap;
    /* `noaux_tc` group-limited routing: experts are split into
       `expert_group_count` groups and only the best `expert_group_used` supply
       candidates. Zero means routing is not group limited. Appended at the end
       so the struct stays layout-compatible with existing callers. */
    uint32_t expert_group_count, expert_group_used;
    uint32_t norm_groups;
    uint32_t value_expert_count, value_expert_used_count;
    /* Inkling 2 (inkling2). Zero on every other architecture. `layer_count`
       above is the number of layer applications; the core repeats `num_loops`
       times. The embedding/output rows are padded past `vocab_size_unpadded`. */
    uint32_t num_loops, loop_core_start, loop_core_end, loop_gate_rank;
    uint32_t attn_res_block_size;
    uint32_t relative_length, relative_extent, log_scale_floor;
    float qk_clip, relative_clip, log_scale_alpha;
    uint32_t vocab_size_unpadded;
    uint32_t conv_kernel;
    float situ_beta, situ_linear_beta, expert_weights_scale;
} FlyweightV2ModelConfig;

typedef struct FlyweightV2BailingRuntime FlyweightV2BailingRuntime;
typedef struct FlyweightV2RaonRuntime FlyweightV2RaonRuntime;
typedef struct FlyweightV2Inkling2Runtime FlyweightV2Inkling2Runtime;
typedef struct FlyweightV2Mistral5Runtime FlyweightV2Mistral5Runtime;
typedef struct FlyweightV2Dory2Runtime FlyweightV2Dory2Runtime;

/* Inkling 2: a looped MoE transformer. The runtime owns its recurrent
   convolution state and KV cache; eval processes the tokens in order and
   returns the logits of the last one. */
FLYWEIGHT_V2_API int flyweight_v2_inkling2_create(const FlyweightV2Model* model, uint32_t context_limit, FlyweightV2Inkling2Runtime** out);
FLYWEIGHT_V2_API void flyweight_v2_inkling2_destroy(FlyweightV2Inkling2Runtime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_inkling2_reset(FlyweightV2Inkling2Runtime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_inkling2_position(FlyweightV2Inkling2Runtime* runtime, uint32_t* out);
FLYWEIGHT_V2_API int flyweight_v2_inkling2_eval(FlyweightV2Inkling2Runtime* runtime, const uint32_t* tokens, uint32_t count, float* logits);
FLYWEIGHT_V2_API int flyweight_v2_inkling2_uses_gpu(const FlyweightV2Inkling2Runtime* runtime);

/* Mistral 5 ("NemoChonk"): gated delta products, sparse attention and latent
   experts over a residual stream several lanes wide. The runtime holds `slots`
   independent sequences of up to `context_limit` tokens each. */
enum {
    FLYWEIGHT_V2_MISTRAL5_AUTO = 0,   /* the GPU when it can run the model */
    FLYWEIGHT_V2_MISTRAL5_HOST = 1,
    FLYWEIGHT_V2_MISTRAL5_DEVICE = 2  /* the GPU, or an error */
};
typedef struct FlyweightV2Mistral5Options {
    uint32_t context_limit, slots;
    int32_t device, device_mode;
    uint32_t chunk_tokens;        /* prefill chunk on the GPU; 0 = automatic */
    /* The vision tower, for pictures of up to this many tokens (4 patches
       each); 0 = none. Its workspace is reserved before the expert cache. */
    uint32_t image_max_tokens;
    uint64_t expert_cache_bytes;  /* GPU expert cache; 0 = what is left over */
    /* GPU attention cache: 1=f16 or 3=q8_0. The host's is always f32. */
    int32_t cache_type_k, cache_type_v;
    /* Where the tower's tensors are: Mistral's folder opened on its own, for
       a GGUF that has none. Null = the model itself. */
    const FlyweightV2Model* vision_model;
    /* Nonzero: keep an attached file's draft block on the GPU, to guess with. */
    uint32_t draft, reserved;
} FlyweightV2Mistral5Options;
typedef struct FlyweightV2Mistral5Stats {
    uint32_t vocabulary, uses_gpu, chunk_tokens, expert_slots, expert_total, hidden;
    uint64_t dense_bytes, sequence_bytes, expert_cache_bytes;
    uint64_t expert_hits, expert_misses, expert_uploads;
    uint32_t image_max_tokens, reserved;   /* the vision tower; 0 = none */
    uint64_t vision_bytes;
} FlyweightV2Mistral5Stats;
FLYWEIGHT_V2_API int flyweight_v2_mistral5_create(const FlyweightV2Model* model, const FlyweightV2Mistral5Options* options, FlyweightV2Mistral5Runtime** out);
FLYWEIGHT_V2_API void flyweight_v2_mistral5_destroy(FlyweightV2Mistral5Runtime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_mistral5_reset(FlyweightV2Mistral5Runtime* runtime, uint32_t slot);
FLYWEIGHT_V2_API int flyweight_v2_mistral5_position(const FlyweightV2Mistral5Runtime* runtime, uint32_t slot, uint32_t* out);
/* Append `count` tokens to a sequence; `logits` (one float per vocabulary
   entry, or null) receives the last token's. */
FLYWEIGHT_V2_API int flyweight_v2_mistral5_eval(FlyweightV2Mistral5Runtime* runtime, uint32_t slot, const uint32_t* tokens, uint32_t count, float* logits);
/* Append tokens[0..2), the second a guess; `logits` receives both rows. Until
   the next call on this runtime, take_back removes the second token again.
   An error where the runtime does not decode on the doorbell. */
FLYWEIGHT_V2_API int flyweight_v2_mistral5_eval_pair(FlyweightV2Mistral5Runtime* runtime, uint32_t slot, const uint32_t* tokens, float* logits);
FLYWEIGHT_V2_API int flyweight_v2_mistral5_take_back(FlyweightV2Mistral5Runtime* runtime, uint32_t slot);
/* 1 when a draft file is attached and this runtime can guess with it. */
FLYWEIGHT_V2_API int flyweight_v2_mistral5_drafts(const FlyweightV2Mistral5Runtime* runtime);
/* `token` is about to follow the sequence: the likeliest token behind it, and
   its probability. Once after each evaluation; evaluates nothing. */
FLYWEIGHT_V2_API int flyweight_v2_mistral5_guess(FlyweightV2Mistral5Runtime* runtime, uint32_t slot, uint32_t token, uint32_t* next, float* probability);
/* The same, with `embedded_count` rows of the model's hidden width (`rows`,
   row-major) standing in for the embeddings of tokens at[0..embedded_count),
   positions within `tokens` in ascending order: an image's, from the vision
   tower. */
/* The vision tower (image_max_tokens > 0, GPU runtimes): pixels [height]
   [width][3], normalized, each side a multiple of 28 -> `rows`, (height / 28) *
   (width / 28) rows of the model's hidden width, for eval_embedded. */
FLYWEIGHT_V2_API int flyweight_v2_mistral5_encode_image(FlyweightV2Mistral5Runtime* runtime, const float* pixels, uint32_t height, uint32_t width, float* rows);
FLYWEIGHT_V2_API int flyweight_v2_mistral5_eval_embedded(FlyweightV2Mistral5Runtime* runtime, uint32_t slot, const uint32_t* tokens, uint32_t count, const uint32_t* at, const float* rows, uint32_t embedded_count, float* logits);
FLYWEIGHT_V2_API int flyweight_v2_mistral5_state_size(FlyweightV2Mistral5Runtime* runtime, uint32_t slot, uint64_t* bytes);
FLYWEIGHT_V2_API int flyweight_v2_mistral5_state_save(FlyweightV2Mistral5Runtime* runtime, uint32_t slot, void* buffer, uint64_t bytes);
FLYWEIGHT_V2_API int flyweight_v2_mistral5_state_load(FlyweightV2Mistral5Runtime* runtime, uint32_t slot, const void* buffer, uint64_t bytes);
FLYWEIGHT_V2_API int flyweight_v2_mistral5_stats(const FlyweightV2Mistral5Runtime* runtime, FlyweightV2Mistral5Stats* out);

/* Nemotron-Labs Dory 2.0: a hybrid of gated delta products and attention whose
   middle layers run `loops` times per token. The runtime holds `slots`
   independent sequences of up to `context_limit` tokens each. */
enum {
    FLYWEIGHT_V2_DORY2_AUTO = 0,   /* the GPU when it can run the model */
    FLYWEIGHT_V2_DORY2_HOST = 1,
    FLYWEIGHT_V2_DORY2_DEVICE = 2  /* the GPU, or an error */
};
typedef struct FlyweightV2Dory2Options {
    uint32_t context_limit, slots;
    int32_t device, device_mode;
    uint32_t loops;               /* 1..max_loops; 0 = the checkpoint's num_loops */
    uint32_t chunk_tokens;        /* prefill chunk on the GPU; 0 = automatic */
    /* GPU attention cache, as the --cache-type codes. The host's is f32. */
    int32_t cache_type_k, cache_type_v;
} FlyweightV2Dory2Options;
typedef struct FlyweightV2Dory2Stats {
    uint32_t vocabulary, uses_gpu, chunk_tokens, hidden, loops, max_loops;
    uint64_t dense_bytes, sequence_bytes;
} FlyweightV2Dory2Stats;
FLYWEIGHT_V2_API int flyweight_v2_dory2_create(const FlyweightV2Model* model, const FlyweightV2Dory2Options* options, FlyweightV2Dory2Runtime** out);
FLYWEIGHT_V2_API void flyweight_v2_dory2_destroy(FlyweightV2Dory2Runtime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_dory2_reset(FlyweightV2Dory2Runtime* runtime, uint32_t slot);
FLYWEIGHT_V2_API int flyweight_v2_dory2_position(const FlyweightV2Dory2Runtime* runtime, uint32_t slot, uint32_t* out);
/* Append `count` tokens to a sequence; `logits` (one float per vocabulary
   entry, or null) receives the last token's. */
FLYWEIGHT_V2_API int flyweight_v2_dory2_eval(FlyweightV2Dory2Runtime* runtime, uint32_t slot, const uint32_t* tokens, uint32_t count, float* logits);
/* A sequence as bytes. Only a runtime of the same model, loop count, cache
   types and backend reads one back. */
FLYWEIGHT_V2_API int flyweight_v2_dory2_state_size(FlyweightV2Dory2Runtime* runtime, uint32_t slot, uint64_t* bytes);
FLYWEIGHT_V2_API int flyweight_v2_dory2_state_save(FlyweightV2Dory2Runtime* runtime, uint32_t slot, void* buffer, uint64_t bytes);
FLYWEIGHT_V2_API int flyweight_v2_dory2_state_load(FlyweightV2Dory2Runtime* runtime, uint32_t slot, const void* buffer, uint64_t bytes);
FLYWEIGHT_V2_API int flyweight_v2_dory2_stats(const FlyweightV2Dory2Runtime* runtime, FlyweightV2Dory2Stats* out);

typedef struct FlyweightV2GpuInfo {
    int32_t available;
    int32_t device;
    /* NVIDIA compute capability. 0.0 on ROCm, which is what keeps every
       NVIDIA tensor-core path (int8 mma, fp4, flash attention) off there. */
    int32_t compute_major;
    int32_t compute_minor;
    uint64_t total_memory;
    uint64_t free_memory;
    /* FLYWEIGHT_V2_GPU_PLATFORM_*; NONE when nothing answered. */
    int32_t platform;
    int32_t warp_size;
    /* "sm_120" or "gfx1030". */
    char arch[32];
} FlyweightV2GpuInfo;

#define FLYWEIGHT_V2_GPU_PLATFORM_NONE 0
#define FLYWEIGHT_V2_GPU_PLATFORM_CUDA 1
#define FLYWEIGHT_V2_GPU_PLATFORM_ROCM 2

typedef struct FlyweightV2MemoryPlan {
    uint64_t budget;
    uint64_t static_weights;
    uint64_t kv_state;
    uint64_t workspace;
    uint64_t active_experts;
    uint64_t staging;
    uint64_t unused;
} FlyweightV2MemoryPlan;

typedef struct FlyweightV2QwenRuntimeOptions {
    int32_t device;
    int32_t moe_device; /* 0 = streamed GPU, 1 = CPU, 2 = hybrid */
    uint32_t mtp_drafts; /* 0 disables MTP; native verifier supports up to 8 */
    uint32_t expert_top_k; /* 0 = model default; else route at most this many experts/token */
    uint64_t context_limit;
    uint64_t gpu_cache_bytes;
    float expert_top_p; /* 0 or >=1 disables; else keep experts to cumulative router prob p */
    int32_t cache_type_k; /* 0=f32, 1=f16, 2=bf16, 3=q8_0, 4=turbo3, 5=turbo4, 6=auto */
    int32_t cache_type_v; /* 0=f32, 1=f16, 2=bf16, 3=q8_0, 4=turbo3, 5=turbo4, 6=auto */
    uint32_t prefill_checkpoint_interval; /* position of the first mid-prefill checkpoint; 0 disables (end snapshots only) */
    uint32_t prefill_checkpoint_slots; /* total prefix-reuse snapshot slots (slot 0 anchors the interval pin, the end-of-prompt checkpoint rotates through the rest); 0 = default (4) */
    uint32_t parallel_sequences; /* independent KV/decode slots (llama.cpp --parallel); 0/1 = single-sequence */
    uint32_t prompt_cache_mib; /* host RAM budget for spilled slot state (llama.cpp prompt cache); 0 disables */
    uint32_t swa_full; /* keep full-size SWA KV caches for unrestricted prefix reuse */
    uint32_t prefill_cache_seed; /* hottest prompt-routed experts to seed per layer; 0 disables */
    uint32_t expert_paging; /* 0=auto, 1=staged copy, 2=direct registered-host DMA */
    uint32_t cpu_prefetch_mib; /* prompt-trained host expert page warmup budget; 0 disables */
    uint32_t cpu_prefetch_auto; /* size from host memory and skip unless enough pages are cold */
    uint32_t next_layer_prefetch; /* transition-predicted experts to page-hint; 0 disables */
    uint32_t cpu_threads; /* OpenMP workers for CPU expert execution; 0 = automatic */
    uint32_t hybrid_prefill_cpu; /* 0 = split resident GPU/CPU; 1 = routed experts on CPU */
    uint32_t immutable_residency; /* hybrid decode: 0 = mutable; 1 = freeze per request/engine epoch */
    uint32_t prefill_cache_seed_auto; /* immutable hybrid: bounded automatic post-prefill placement */
    uint32_t strict_resident; /* streamed GPU: require and prepare the complete routed-expert set */
    uint32_t dense_requant; /* 0=auto from GPU pressure, 1=force BF16->Q8_0, 2=off */
    int32_t prefill_expert_stream_mib; /* GPU expert-GEMM budget for host-routed prefill: -1 auto, 0 off */
    uint32_t routed_moe; /* prefill's routed experts through the block-table MMQ:
                            0 off, 1 on, 2 auto (on wherever every expert role of
                            every MoE layer has a routed kernel). Auto also picks
                            the 256 MiB stream budget the routed kernels measured
                            best with; the per-expert path keeps 48 MiB. */
    uint64_t scratch_context; /* context for the slots past the first; 0 = all slots get
                                 context_limit. Every slot reserves its whole context at
                                 prepare whether a conversation fills it or not, so on a
                                 small card symmetric slots spend expert cache on space
                                 agentic side traffic never touches. Prompts are routed
                                 only to slots that can hold them. */
    uint32_t context_explicit; /* context_limit was chosen by the caller: never shrink it to fit,
                                  spill a dense model's feed-forward further instead, and refuse
                                  with the arithmetic when even that cannot fit */
    uint32_t vision_max_tokens; /* largest merged-token count any image will be resized to
                                   (--image-max-tokens). The tower's workspace is reserved for
                                   exactly that at prepare and counted against the base
                                   allocations, so the expert cache sizes around it instead of
                                   taking the VRAM the first image then cannot get. 0 = no
                                   reservation: the workspace is allocated on first use, which
                                   is what a caller that never sends images wants. */
    uint32_t gpu_layers_explicit; /* gpu_layers was chosen by the caller (llama.cpp -ngl); 0 = auto-fit */
    uint32_t gpu_layers; /* layers kept on the GPU; attention and KV stay there either way. Dense
                            models: blocks whose feed-forward stays on the GPU, the rest run it on the
                            CPU. MoE models (hybrid placement only): the last N MoE layers hold their
                            whole expert set pinned and the others never page; an N that does not
                            fit whole falls back to the per-expert cache over every layer. */
    const char* gpu_layer_selection; /* per-layer offloading selection (e.g. "1-10", "1,3,8,10", "1-5,8,10-12"); NULL = use gpu_layers count */
} FlyweightV2QwenRuntimeOptions;

/* Where a prepared runtime put its weights and arenas, read back after
   prepare. Every device figure is an allocation prepare made; what the card
   lost beyond their sum (CUDA context, an image model) is the
   caller's to measure. Host figures are RAM the runtime holds or maps. */
typedef struct FlyweightV2PlacementPlan {
    uint64_t gpu_total_bytes;          /* probed when the plan is read; 0 on the CPU backend */
    uint64_t gpu_free_bytes;
    uint64_t gpu_budget_bytes;         /* budget prepare planned against */
    uint32_t gpu_budget_auto;          /* 1 = auto-fit from free VRAM, 0 = --gpu-cache-mib */
    uint32_t expert_mode;              /* resolved: 0 streamed GPU, 1 CPU, 2 hybrid */
    /* device allocations */
    uint64_t static_weights_bytes;     /* resident non-expert weights */
    uint64_t workspace_bytes;          /* activations and scratch */
    uint64_t vision_workspace_bytes;
    uint64_t kv_state_bytes;           /* KV cache and recurrent state, every slot */
    uint64_t snapshot_bytes;           /* prefix-reuse checkpoint pool, every slot */
    uint64_t expert_cache_bytes;       /* routed-expert cache (both copies when persistent) */
    uint64_t expert_staging_bytes;
    uint64_t value_expert_bytes;       /* MoVA value-expert cache and workspace */
    uint64_t prefill_stream_bytes;     /* prefill expert streaming arena and scratch */
    uint64_t host_ffn_stage_bytes;     /* device staging for a spilled dense block */
    uint64_t turbo_kv_bytes;           /* turbo KV stage and prefill expansion */
    uint64_t embedding_stage_bytes;    /* host-resident embedding rows staged per step */
    /* host */
    uint64_t host_ffn_bytes;           /* spilled dense feed-forward, read from the mapping */
    uint64_t host_ffn_reencoded_bytes; /* its SIMD re-encode, heap */
    uint64_t host_pinned_bytes;        /* pinned staging and mirrors */
    uint64_t expert_weight_bytes;      /* routed expert tensors in the mapping */
    uint64_t prompt_cache_limit_bytes; /* host prompt cache budget */
    /* decisions */
    uint32_t layers;
    uint32_t dense_ffn_layers;
    uint32_t host_ffn_layers;          /* of dense_ffn_layers, run on the CPU */
    uint32_t moe_layers;
    uint32_t gpu_expert_layers;        /* whole layers pinned on the GPU; UINT32_MAX = per-expert cache */
    uint32_t parallel_sequences;
    uint64_t expert_cache_slots;
    uint64_t expert_bundles;           /* moe_layers * experts per layer */
    uint64_t context_limit;
    int32_t cache_type_k;
    int32_t cache_type_v;
    uint64_t host_kv_state_bytes;      /* KV and recurrent state kept in host RAM */
    uint64_t vision_weight_bytes;      /* the vision tower's weights: on the device, outside gpu_budget_bytes */
} FlyweightV2PlacementPlan;

typedef struct FlyweightV2QwenRuntimeInfo {
    uint32_t layers;
    uint32_t deltanet_layers;
    uint32_t attention_layers;
    uint32_t swa_layers;
    uint32_t sliding_window;
    uint32_t swa_full;
    uint32_t hidden_size;
    uint32_t expert_count;
    uint32_t expert_used_count;
    uint32_t mtp_available;
    uint32_t mtp_enabled;
    uint32_t mtp_drafts;
    uint32_t mtp_layer;
    uint64_t context_limit;
    uint64_t static_tensor_bytes;
    uint64_t expert_tensor_bytes;
    uint64_t gpu_allocated_bytes;
    uint64_t workspace_bytes;
    uint64_t state_bytes;
    uint64_t expert_staging_bytes;
    uint64_t expert_cache_bytes;
    uint64_t expert_cache_slots;
    uint64_t expert_cache_hits;
    uint64_t expert_cache_misses;
    uint64_t expert_cache_evictions;
    uint64_t expert_cache_admissions;
    uint64_t expert_cache_rejections;
    uint64_t expert_cache_prompt_bypasses;
    uint64_t prefix_cache_hits;
    uint64_t prefix_cache_misses;
    uint64_t prefix_cache_reused_tokens;
    uint64_t mtp_tensor_bytes;
    uint64_t mtp_draft_tokens;
    uint64_t mtp_accepted_tokens;
    uint64_t mtp_rejected_tokens;
    uint64_t mtp_draft_nanoseconds;
    uint64_t mtp_verify_nanoseconds;
    uint64_t mtp_rollback_nanoseconds;
    uint64_t decode_calls;
    uint64_t decode_nanoseconds;
    uint64_t route_wait_nanoseconds;
    uint64_t expert_page_nanoseconds;
    uint64_t tail_wait_nanoseconds;
    uint64_t position;
    int32_t device;
    int32_t moe_device;
    int32_t cuda_ready;
    int32_t decode_ready;
    uint64_t route_expert_sum; /* sum of experts routed across all decode layers */
    uint64_t expert_compute_nanoseconds; /* CPU-side expert matmul (qwen_cpu_moe) time */
    /* Prefix-reuse diagnostics: quantify how much prompt is reprefilled per turn
       and where the new prompt diverges from what is already cached. On a hybrid
       DeltaNet model the recurrent state cannot be rewound, so reuse only happens
       at exact-prefix boundaries (live state or a snapshot); these fields reveal
       whether misses are early (prefix churn) or only at the tail. */
    uint64_t prefix_cache_reprefilled_tokens; /* cumulative prompt tokens actually prefilled */
    uint64_t prefix_cache_last_prompt_tokens;  /* prompt length of the most recent generate */
    uint64_t prefix_cache_last_reused_tokens;  /* tokens reused (prompt_start) last generate */
    uint64_t prefix_cache_last_lcp_live;       /* longest common prefix vs live processed_tokens */
    uint64_t prefix_cache_last_lcp_snapshot;   /* longest common prefix vs the best snapshot */
    uint64_t prompt_cache_entries;      /* host prompt cache: conversations held */
    uint64_t prompt_cache_used_bytes;   /* host prompt cache: RAM in use */
    uint64_t prefill_cache_seeded_experts; /* experts bulk-loaded from prompt route history */
    uint64_t prefill_cache_seed_nanoseconds; /* wall time spent bulk-seeding experts */
    uint64_t direct_paging; /* direct registered-host expert paging is active */
    uint64_t paging_registration_nanoseconds; /* one-time host registration cost */
    uint64_t host_available_bytes; /* available host memory observed during prepare */
    uint64_t cpu_prefetch_experts; /* prompt-hot expert bundles warmed in host page cache */
    uint64_t cpu_prefetch_bytes; /* expert bytes covered by host page warmup */
    uint64_t cpu_prefetch_nanoseconds; /* wall time spent warming host expert pages */
    uint64_t cpu_prefetch_pages; /* mapped pages inspected for host expert warmup */
    uint64_t cpu_prefetch_cold_pages; /* inspected pages nonresident before warmup */
    uint64_t cpu_prefetch_loaded_pages; /* cold pages actually faulted into host memory */
    uint64_t cpu_prefetch_auto_skips; /* auto-mode prompts skipped for low cold-page pressure */
    uint64_t cpu_prefetch_last_budget_bytes; /* most recent effective candidate-set budget */
    uint64_t prefill_calls; /* batched prompt chunks executed */
    uint64_t prefill_tokens; /* prompt tokens executed by the batched rows path */
    uint64_t prefill_nanoseconds; /* total batched rows wall time */
    uint64_t prefill_route_wait_nanoseconds; /* batched route readback synchronization */
    uint64_t prefill_expert_nanoseconds; /* batched CPU/hybrid expert phase wall time */
    uint64_t prefill_direct_quant; /* direct quantized expert path is enabled */
    uint64_t prefill_direct_quant_width; /* routed tokens sharing each packed-weight decode */
    uint64_t prefill_profile; /* detailed CUDA prefill profiling is enabled */
    uint64_t prefill_gpu_core_nanoseconds; /* DeltaNet/attention CUDA work before MoE */
    uint64_t prefill_gpu_router_nanoseconds; /* MoE norm, router projection, and top-k */
    uint64_t prefill_gpu_transfer_nanoseconds; /* selected routes, weights, and activations DtoH */
    uint64_t prefill_gpu_split_layers; /* layers that contributed to the three gpu_* figures
                                          above; ZERO means the split was not measured, not
                                          that the work was free. The two-half pipelined
                                          driver cannot record the event pairs (each half
                                          would overwrite the other's markers), so it leaves
                                          them at zero -- set FLYWEIGHT_PREFILL_PIPELINE=0 to
                                          get the split back. */
    uint64_t prefill_ple_nanoseconds; /* per-layer-token-embedding (n-gram engram) staging:
                                         host-side hash, row decode from the mmap, and upload.
                                         Measured in both drivers, unlike the gpu_* split. */
    uint64_t next_layer_prefetch_predictions; /* predicted expert IDs issued */
    uint64_t next_layer_prefetch_hits; /* predictions present in the next real route */
    uint64_t next_layer_prefetch_bytes; /* expert tensor bytes covered by page hints */
    uint64_t next_layer_prefetch_trained_pairs; /* cross-layer route pairs observed */
    uint64_t nvfp4_tensor_core_moe_calls; /* routed decode layers completed by native FP4 GEMM */
    uint64_t nvfp4_tensor_core_moe_fallbacks; /* attempted routed FP4 layers using CUDA fallback */
    int64_t nvfp4_tensor_core_moe_last_status; /* zero on success, otherwise the most recent fallback status */
    uint64_t host_ffn_layers; /* dense blocks whose feed-forward runs on the CPU from the mapping */
    uint64_t host_ffn_bytes; /* weight bytes kept off the GPU by that spill */
    uint64_t dense_host_nanoseconds; /* wall time spent in the host-side dense SwiGLU */
    uint64_t expert_cache_deferred_admissions; /* misses recorded while residency is frozen */
    uint64_t expert_residency_epochs; /* immutable request/engine epochs started */
    uint64_t expert_residency_frozen; /* current immutable-residency state */
    uint64_t prefill_cache_seed_bytes; /* expert bytes uploaded by post-prefill placement */
    uint64_t prefill_cache_seed_selected_experts; /* resident or uploaded experts selected */
    uint64_t prefill_cache_seed_hits; /* later decode routes served by the pinned seed */
    uint64_t prefill_cache_seed_avoided_misses; /* frozen CPU fallbacks avoided by seed hits */
    uint64_t prefill_cache_seed_auto_skips; /* auto decisions retaining the prior map */
    uint64_t prefill_cache_seed_budget_stops; /* auto phases stopped at byte/time bound */
    uint64_t sampling_gpu_topk_calls; /* sampled tokens reduced to top-k on device */
    uint64_t sampling_gpu_topk_bytes; /* candidate ID/logit bytes downloaded */
    uint64_t sampling_full_download_bytes; /* fallback full-vocabulary bytes downloaded */
    uint64_t sampling_nanoseconds; /* second projection, top-k, transfer, and draw */
    uint64_t route_recurrence_observations; /* decode routes with a prior token on that layer */
    uint64_t route_recurrence_prev_hits; /* ...also routed by the immediately previous token */
    uint64_t route_recurrence_window_hits; /* ...routed by any of the last 4 tokens */
    uint64_t route_recurrence_layer_samples; /* (token, layer) pairs contributing above */
    uint64_t route_recurrence_window_experts; /* distinct experts in the window, summed over samples */
    uint64_t route_recurrence_resident; /* routed experts already in the GPU cache */
    uint64_t route_recurrence_miss_in_window; /* misses the recency window already knew about */
    uint64_t route_recurrence_miss_cold; /* misses outside the recency window */
    int32_t resolved_cache_type_k; /* cache_type_k after `auto` resolution */
    int32_t resolved_cache_type_v; /* cache_type_v after `auto` resolution */
    uint64_t grammar_constrained_steps; /* decode steps inside an open tool call */
    uint64_t grammar_rejected_candidates; /* candidates the grammar removed */
    uint64_t grammar_empty_candidate_sets; /* steps where nothing was allowed */
    uint64_t multi_decode_batches; /* batched multi-sequence decode calls */
    uint64_t multi_decode_tokens; /* tokens decoded through those batches */
    uint64_t prefill_streamed_bytes; /* expert bytes staged to the GPU during prefill */
    /* KV occupancy against the reservation (plans/paged-kv-cache.md, phase 0).
       Every slot reserves state_bytes for the full context at prepare, whether a
       conversation fills it or not; the peak figures are what the session actually
       touched -- what a paged pool would have had to hold -- sampled once per
       request boundary. kv_occupancy_samples of zero means no request has
       completed yet, NOT that occupancy was zero. */
    uint64_t kv_slots;               /* sequence slots allocated */
    uint64_t kv_reserved_bytes;      /* kv_slots * state_bytes */
    uint64_t kv_peak_live_bytes;     /* live slot-state bytes at the peak sample */
    uint64_t kv_peak_tokens;         /* slot positions summed at that same sample */
    uint64_t kv_peak_tokens_max;     /* largest single-slot position seen */
    uint64_t kv_occupancy_samples;   /* request boundaries sampled */
    /* Cross-slot prefix donation: prompts that shared a live conversation's
       opening without continuing it, and got a slot seeded from it instead of
       taking that slot over (and reprefilling it on the owner's next turn). */
    uint64_t prefix_donations;
    uint64_t prefix_donated_tokens;
    /* Expert-cache admission yield: occupants evicted without a single route
       reading them -- uploads that bought nothing. Invisible in the hit rate,
       where a wasted upload and a never-attempted one look the same. Measured
       at 29-38% of admissions on Qwen3.6-35B-A3B; refusing them was measured
       and is slower (see expert_admission_allowed), so this is a watch on the
       upload share, not a defect count. */
    uint64_t expert_cache_unused_admissions;
    /* Where the last prompt parted ways with the routed slot's cached history,
       captured at admission BEFORE reuse truncates that history: the slot it
       landed on, how many tokens the slot held, and up to 32 token ids from
       each side of the divergence so a server can log the rewrite as text. */
    uint64_t prefix_cache_last_slot;
    uint64_t prefix_cache_last_cached_tokens;
    uint32_t prefix_cache_last_old_tokens[32];
    uint64_t prefix_cache_last_old_count;
    uint32_t prefix_cache_last_new_tokens[32];
    uint64_t prefix_cache_last_new_count;
    /* K2-Horizon MoVA: attention blocks whose value projection is a routed
       mixture read from the mapping on the host, and the wall time those round
       trips cost. Sits alongside dense_host_nanoseconds -- same trade, made for
       the value experts rather than for a spilled feed-forward. */
    uint64_t mova_layers;
    uint64_t mova_host_nanoseconds;
    /* The value-expert cache: its size, and the hit/miss/admission counters
       that mirror expert_cache_* for the feed-forward experts. */
    uint64_t mova_cache_bytes;
    uint64_t mova_cache_hits;
    uint64_t mova_cache_misses;
    uint64_t mova_cache_admissions;
    uint64_t mova_cache_evictions;
    uint64_t mova_prefetch_predictions;
    uint64_t mova_prefetch_hits;
    uint64_t mova_prefetch_bytes;
    /* Expert layers paging straight from registered host memory. direct_paging
       says it was requested; this says the registration landed. */
    uint64_t paging_registered_layers;
} FlyweightV2QwenRuntimeInfo;

/* Cooperative multi-request engine: tasks are submitted from any thread; ONE
   thread drives all CUDA work by calling flyweight_v2_qwen_engine_step in a loop.
   Each step runs one bounded unit (a prefill chunk or one decode token) per
   runnable task in round-robin order, so a short request interleaves with a
   long prefill instead of queueing behind it. */
typedef struct FlyweightV2QwenTaskEvent {
    uint64_t task_id;
    uint32_t token;
    uint32_t kind; /* 0 = token, 1 = finished, 2 = error, 3 = prefill progress */
} FlyweightV2QwenTaskEvent;

typedef int (*FlyweightV2TokenCallback)(uint32_t token, void* user_data);

/* One quantization a safetensors checkpoint could be loaded as. `arena_bytes`
   is what the load would produce, computed from the descriptors rather than
   estimated, and `cache_bytes` is non-zero when that arena is already packed on
   disk -- the difference between opening in a second and repacking the whole
   checkpoint. */
typedef struct FlyweightV2HfQuantOption {
    char name[8];
    uint64_t arena_bytes;
    uint64_t cache_bytes;
    char cache_path[512];
    /* Empty when the option can be loaded. Otherwise why not, and the sizes
       above are zero: the routed-expert kernels decode fewer types than the
       dense path does, so the smallest two are unavailable on an MoE
       checkpoint. */
    char unavailable[128];
} FlyweightV2HfQuantOption;

/* Describe what `directory` could be loaded as, without loading it: shard
   headers are parsed, no weight byte is read. Fails on anything that is not a
   readable HF checkpoint this runtime understands, which a caller offering a
   choice should treat as "do not offer one". */
FLYWEIGHT_V2_API int flyweight_v2_hf_quant_options(const char* directory,
    FlyweightV2HfQuantOption* out, uint32_t capacity, uint32_t* count);

FLYWEIGHT_V2_API int flyweight_v2_model_open(const char* path, FlyweightV2Model** out);
// As above, with qwen4exp's n-gram table (per_layer_token_embd.weight) read
// from `ple_path` -- a table-only GGUF, or the shard of another quant that
// holds it -- instead of from the model's own files. Null or empty `ple_path`
// is flyweight_v2_model_open.
FLYWEIGHT_V2_API int flyweight_v2_model_open_ple(const char* path, const char* ple_path, FlyweightV2Model** out);

/* Vision: a llama.cpp-style `mmproj-*.gguf` (projector `qwen3vl_merger`)
   attached beside a Qwen checkpoint. Images reach the language model as
   rows of `row_width` floats per merged token: `projection_dim` values,
   then one more `projection_dim` block per deepstack layer. */
typedef struct FlyweightV2VisionInfo {
    uint32_t attached;
    uint32_t patch_size;
    uint32_t spatial_merge_size;
    uint32_t embedding_length;
    uint32_t projection_dim;
    uint32_t block_count;
    uint32_t deepstack_layers;
    uint64_t row_width;
    float image_mean[3];
    float image_std[3];
} FlyweightV2VisionInfo;

/* What an image of `width` x `height` pixels resizes to: sides rounded to
   the merged patch with the aspect ratio kept and the token count held
   within [min_tokens, max_tokens]; grid_w/grid_h count merged tokens. */
typedef struct FlyweightV2VisionResize {
    uint32_t width, height;
    uint32_t grid_w, grid_h;
    uint32_t tokens;
} FlyweightV2VisionResize;

FLYWEIGHT_V2_API int flyweight_v2_model_attach_vision(FlyweightV2Model* model, const char* path);

/* Diffusion image generation (Z-Image-Turbo): a Qwen3 text encoder, the
   single-stream DiT and the KL autoencoder, each opened as a model from its
   diffusers directory. The tower borrows the three models, which must
   outlive it. Sizes are pixels; latents are [16][height/8][width/8] f32;
   images come back as interleaved RGB bytes, height*width*3. */
typedef struct FlyweightV2Diffusion FlyweightV2Diffusion;
/* Where the encoder's and DiT's weights live: on the device, pinned in host
   memory and streamed a layer at a time (a few hundred MiB of device memory
   instead of the whole model, at some seconds per image), or decided from
   the card: host when the weights would take more than half of it. */
#define FLYWEIGHT_V2_DIFFUSION_WEIGHTS_DEVICE 0u
#define FLYWEIGHT_V2_DIFFUSION_WEIGHTS_HOST 1u
#define FLYWEIGHT_V2_DIFFUSION_WEIGHTS_AUTO 2u
/* OR-ed into `weights`: f32 activations in every GEMM, f32 attention and
   convolutions instead of the Q8 / bf16 tensor-core paths. Slower, closer. */
#define FLYWEIGHT_V2_DIFFUSION_EXACT 8u
/* OR-ed into `weights`: bf16 activations into a tensor-core GEMM that
   dequantizes the Q8_0 weights in place, bf16 attention and convolutions.
   Ignored when EXACT is set. */
#define FLYWEIGHT_V2_DIFFUSION_BALANCED 16u
/* OR-ed into `weights`: allocate the workspace for max_width x max_height at
   create. Without it max_width/max_height are a cap: the workspace starts
   sized for 1024x1024 (or the cap, if smaller) and grows on demand when a
   request needs more, failing that request -- not the tower -- when the card
   cannot give it. A max_width or max_height of 0 means the model's own
   largest side (1024 for Z-Image, 2048 for Qwen-Image-2.1). */
#define FLYWEIGHT_V2_DIFFUSION_RESERVE 32u
typedef struct FlyweightV2DiffusionInfo {
    uint32_t host_weights;
    uint32_t exact;
    uint32_t balanced;
    uint32_t max_width, max_height;
    uint64_t device_bytes;   /* resident weights + workspace + staging */
    uint64_t host_bytes;     /* pinned host memory, zero when resident */
    /* Geometry the caller cannot guess, because it follows from which image
       model the tower opened. `latent_stride` is pixels per latent row (8 for
       Z-Image, 16 for Qwen-Image-2.1), `size_multiple` what a side must divide
       by, `output_channels` 3 for RGB or 4 for RGBA, and `default_shift` the
       sampler shift to pass when the caller has no opinion -- zero meaning the
       model's own resolution-dependent schedule. */
    uint32_t latent_stride, size_multiple, output_channels, default_steps;
    uint32_t latent_channels;
    float default_shift;
} FlyweightV2DiffusionInfo;
/* Called after the text encoder (step 0) and after every denoising step; a
   non-zero return cancels the generation. */
typedef int (*FlyweightV2DiffusionProgress)(void* user_data, uint32_t step, uint32_t steps);
FLYWEIGHT_V2_API int flyweight_v2_diffusion_create(FlyweightV2Model* encoder, FlyweightV2Model* transformer,
                                                   FlyweightV2Model* vae, int32_t device, uint32_t max_width,
                                                   uint32_t max_height, uint32_t max_prompt_tokens,
                                                   uint32_t weights, FlyweightV2Diffusion** out);
FLYWEIGHT_V2_API void flyweight_v2_diffusion_destroy(FlyweightV2Diffusion* tower);
FLYWEIGHT_V2_API int flyweight_v2_diffusion_info(const FlyweightV2Diffusion* tower, FlyweightV2DiffusionInfo* out);
/* hidden_states[-2] of the encoder for `count` tokens: count * hidden f32. */
FLYWEIGHT_V2_API int flyweight_v2_diffusion_encode_text(FlyweightV2Diffusion* tower, const uint32_t* tokens,
                                                        uint64_t count, float* output, uint64_t capacity);
/* One transformer forward at normalized time `time` (0 = pure noise ... 1). */
FLYWEIGHT_V2_API int flyweight_v2_diffusion_transformer_step(FlyweightV2Diffusion* tower, const float* latents,
                                                             uint32_t latent_h, uint32_t latent_w,
                                                             const float* caption, uint64_t caption_tokens,
                                                             float time, float* velocity);
FLYWEIGHT_V2_API int flyweight_v2_diffusion_decode_latents(FlyweightV2Diffusion* tower, const float* latents,
                                                           uint32_t latent_h, uint32_t latent_w, uint8_t* rgb);
/* The whole pipeline. `initial_latents` may be null (drawn from `seed`).
   `caption_drop` is how many leading encoder rows the transformer does not
   see: Qwen-Image-2.1 conditions on a prompt whose system-role prefix is
   encoded but then dropped, so those tokens still shape the rows that follow.
   Zero for a model that conditions on everything it encoded. */
FLYWEIGHT_V2_API int flyweight_v2_diffusion_generate(FlyweightV2Diffusion* tower, const uint32_t* tokens,
                                                     uint64_t count, uint32_t caption_drop,
                                                     uint32_t width, uint32_t height,
                                                     uint32_t steps, float shift, uint64_t seed,
                                                     const float* initial_latents,
                                                     FlyweightV2DiffusionProgress progress, void* user_data,
                                                     uint8_t* rgb);
/* A condition image for Qwen-Image-2.1's editing path: RGBA bytes at a size
   the caller already resized to (both sides multiples of 32), and where in
   `tokens` its run of <|image_pad|> tokens starts. The run must hold
   (width / 32) * (height / 32) tokens, one per merged vision token; the
   transformer then sees four latent rows per token. */
typedef struct FlyweightV2DiffusionImage {
    const uint8_t* rgba;
    uint32_t width, height;
    uint64_t token_offset;
} FlyweightV2DiffusionImage;
/* `generate` with condition images: the prompt carries the images' tokens,
   the vision tower encodes them into the text encoder, and their VAE latents
   are prepended to the target's in the transformer. The target size follows
   `width`/`height` as in `generate`. Qwen-Image-2.1 only. */
FLYWEIGHT_V2_API int flyweight_v2_diffusion_edit(FlyweightV2Diffusion* tower, const uint32_t* tokens,
                                                 uint64_t count, uint32_t caption_drop,
                                                 const FlyweightV2DiffusionImage* images, uint32_t image_count,
                                                 uint32_t width, uint32_t height,
                                                 uint32_t steps, float shift, uint64_t seed,
                                                 const float* initial_latents,
                                                 FlyweightV2DiffusionProgress progress, void* user_data,
                                                 uint8_t* rgb);
/* The pieces of `edit`, for parity checks: the text encoder over a prompt
   whose image tokens carry the images (count * hidden f32 out), and the
   autoencoder's encode of one image to normalized latents
   (latent_channels * (height / 16) * (width / 16) f32 out). */
FLYWEIGHT_V2_API int flyweight_v2_diffusion_encode_prompt(FlyweightV2Diffusion* tower, const uint32_t* tokens,
                                                          uint64_t count, const FlyweightV2DiffusionImage* images,
                                                          uint32_t image_count, float* output, uint64_t capacity);
/* The vision tower over one image: `planes` blocks of tokens * hidden f32,
   the projected tokens first, then one block per deepstack layer. */
FLYWEIGHT_V2_API int flyweight_v2_diffusion_encode_vision(FlyweightV2Diffusion* tower, const uint8_t* rgba,
                                                          uint32_t width, uint32_t height,
                                                          float* output, uint64_t capacity, uint32_t* planes);
FLYWEIGHT_V2_API int flyweight_v2_diffusion_encode_image(FlyweightV2Diffusion* tower, const uint8_t* rgba,
                                                         uint32_t width, uint32_t height,
                                                         float* output, uint64_t capacity);
FLYWEIGHT_V2_API int flyweight_v2_vision_info(const FlyweightV2Model* model, FlyweightV2VisionInfo* out);
FLYWEIGHT_V2_API int flyweight_v2_vision_resize(const FlyweightV2Model* model, uint32_t width, uint32_t height, uint32_t min_tokens, uint32_t max_tokens, FlyweightV2VisionResize* out);
/* Replace only the embedded Qwen MTP block with tensors from a compatible
   MTP-only GGUF. The sidecar mapping is owned by `model` after attachment. */
FLYWEIGHT_V2_API int flyweight_v2_model_attach_mtp(FlyweightV2Model* model, const char* path);
FLYWEIGHT_V2_API void flyweight_v2_model_close(FlyweightV2Model* model);
FLYWEIGHT_V2_API int flyweight_v2_model_info(const FlyweightV2Model* model, FlyweightV2ModelInfo* out);
FLYWEIGHT_V2_API int flyweight_v2_model_config(const FlyweightV2Model* model, FlyweightV2ModelConfig* out);
/* Multiply a model tensor by a vector, decoding its stored weight type.
   GGUF reports a matrix as [inputs, outputs]. */
FLYWEIGHT_V2_API int flyweight_v2_matvec(const FlyweightV2Model* model, const char* name,
    const float* input, int32_t input_size, float* output, int32_t output_size);
/* Grouped matvec: input cut into `groups` chunks, each against its own slice
   of the tensor's output rows. */
FLYWEIGHT_V2_API int flyweight_v2_grouped_matvec(const FlyweightV2Model* model, const char* name,
    const float* input, int32_t inputs, float* output, int32_t rank, int32_t groups);
/* Collapse the streams for the output head: a [hc, hc*n_embd] mixer and a
   single scale, producing pre-weights and the collapsed vector. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_head(const float* streams, const float* fn,
    const float* scale, const float* base, int32_t n_embd, int32_t hc,
    float rms_epsilon, float hc_epsilon, float* pre, float* output);
typedef struct FlyweightV2Deepseek4Info {
    uint32_t layers;
    uint32_t window_layers, csa_layers, hca_layers;
    uint32_t context_limit;
    uint32_t positions;
    uint64_t state_bytes;
    uint32_t resolved_tensors;
    /* Where a token's time goes, so paging work can be aimed by measurement.
       `routed_expert_bytes` counts the weight bytes the selected experts span,
       which is what a page-in would have to fetch. */
    uint64_t forward_calls, forward_nanoseconds;
    uint64_t routed_expert_nanoseconds, shared_expert_nanoseconds;
    uint64_t attention_nanoseconds, head_nanoseconds, attention_core_nanoseconds;
    uint64_t routed_expert_bytes;
    /* Compressed blocks the indexer kept and considered; zero while a sequence
       is short enough that it selects everything. */
    uint64_t indexer_selections, indexer_candidates;
    uint64_t expert_prefetch_bytes;
    uint64_t gpu_weight_bytes, gpu_matvec_calls, gpu_batches;
    uint64_t hyper_nanoseconds, matvec_nanoseconds;
    uint64_t prefill_calls, prefill_tokens, prefill_nanoseconds;
    uint64_t expert_cache_bytes, expert_cache_slots;
    uint64_t expert_cache_hits, expert_cache_misses, expert_cache_evictions;
    /* Resolved MLA cache codec: 0 f32, 1 f16, 2 bf16, 3 q8_0. One latent is
       both key and value, so the two match. gpu_cache_bytes is the requested
       expert-cache budget; the bytes actually reserved are expert_cache_bytes. */
    int32_t cache_type_k, cache_type_v;
    uint64_t gpu_cache_bytes;
    /* Cached MXFP4 experts completed by the FP4 tensor-core GEMM, and the
       times that GEMM was declined and the float unpack kernel ran instead. */
    uint64_t mxfp4_tensor_core_calls, mxfp4_tensor_core_fallbacks;
} FlyweightV2Deepseek4Info;

/* One sequence's DeepSeek-V4 state. Raw latents are bounded by the sliding
   window and the compressor keeps only the blocks a future block can read, so
   the footprint is far below the context length would suggest. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_runtime_create(FlyweightV2Model* model,
    uint32_t context_limit, FlyweightV2Deepseek4Runtime** out);
/* Set the MLA cache codec and the expert-cache budget. Call before the first
   token. cache_type is 0 f32, 1 f16, 2 bf16, 3 q8_0, 6 auto. turbo3/turbo4 are
   refused: they are the Qwen GPU KV codecs. gpu_cache_bytes 0 keeps the
   FLYWEIGHT_DS4_EXPERT_CACHE_MIB opt-in. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_runtime_configure(
    FlyweightV2Deepseek4Runtime* runtime, int32_t cache_type_k, int32_t cache_type_v,
    uint64_t gpu_cache_bytes);
FLYWEIGHT_V2_API void flyweight_v2_deepseek4_runtime_free(FlyweightV2Deepseek4Runtime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_runtime_reset(FlyweightV2Deepseek4Runtime* runtime);
/* Run one token through the stack, advancing the sequence. `logits` may be
   NULL for prompt tokens whose distribution is not wanted. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_forward(FlyweightV2Deepseek4Runtime* runtime,
    uint32_t token, float* logits);
/* Select target-layer inputs to retain during forward. Captures are the exact
   mean of the hyper-connection streams used by DFlash/DSpark encoders. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_capture_layers(FlyweightV2Deepseek4Runtime* runtime,
    const uint32_t* layers, uint32_t count);
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_captured(const FlyweightV2Deepseek4Runtime* runtime,
    float* output, uint64_t elements);
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_lm_head(FlyweightV2Deepseek4Runtime* runtime,
    const float* hidden, uint32_t rows, float* logits, uint64_t elements);
/* Feed a contiguous prompt chunk without producing intermediate logits. This
   keeps the cross-language scheduler out of the per-token loop and is the ABI
   used by progressively wider native prefill implementations. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_prefill(FlyweightV2Deepseek4Runtime* runtime,
    const uint32_t* tokens, uint32_t count);
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_forward_batch(FlyweightV2Deepseek4Runtime* runtime,
    const uint32_t* tokens, uint32_t count, float* logits, uint64_t elements);
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_forward_batch_capture(FlyweightV2Deepseek4Runtime* runtime,
    const uint32_t* tokens, uint32_t count, float* logits, uint64_t logits_elements,
    float* captures, uint64_t capture_elements);
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_snapshot(const FlyweightV2Deepseek4Runtime* runtime,
    FlyweightV2Deepseek4Snapshot** out);
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_restore(FlyweightV2Deepseek4Runtime* runtime,
    const FlyweightV2Deepseek4Snapshot* snapshot);
FLYWEIGHT_V2_API void flyweight_v2_deepseek4_snapshot_free(FlyweightV2Deepseek4Snapshot* snapshot);
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_runtime_info(const FlyweightV2Deepseek4Runtime* runtime,
    FlyweightV2Deepseek4Info* out);
/* Round-trip a float through half precision, as the caches store it. */
FLYWEIGHT_V2_API float flyweight_v2_deepseek4_half_round_trip(float value);
/* Gather the state rows one compressed block pools, ready for compression.
   Outputs are [rows][head_dim] with rows 2*ratio when overlapped, else ratio. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_gather_block(const float* values, const float* scores,
    int32_t width, int32_t head_dim, int32_t ratio, int32_t block, int32_t overlapped,
    float* out_values, float* out_scores, int32_t* rows);
/* Attention mask for one query position: raw window entries then compressed
   block entries. Writes `raw_positions + blocks` bytes. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_visible_keys(int32_t position, int32_t raw_positions,
    int32_t blocks, int32_t ratio, int32_t window, uint8_t* mask, int32_t* visible);
/* Pool `positions` rows of `width` into one compressed latent, softmaxing the
   scores per channel. */
/* The lightning indexer's score for each compressed block, and the selection
   built from it. Exposed so the ranking can be checked without a prompt long
   enough to make the runtime run it. */
/* Upload the dense half of the model to the device and run its matvecs there.
   The expert cache uses --gpu-cache-mib when set, otherwise
   FLYWEIGHT_DS4_EXPERT_CACHE_MIB. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_runtime_gpu(FlyweightV2Deepseek4Runtime* runtime,
    int32_t device);
/* Borrow immutable device weights and the serialized scheduler workspace from
   another runtime. The owner must outlive the borrower. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_runtime_gpu_share(
    FlyweightV2Deepseek4Runtime* runtime, const FlyweightV2Deepseek4Runtime* owner);
/* Make the calling thread's CUDA context current. Needed once per thread that
   drives a runtime whose weights were uploaded from another. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_runtime_gpu_attach(
    FlyweightV2Deepseek4Runtime* runtime);
/* Put one checkpoint tensor through the GPU and through the CPU with the same
   input, so the device kernels can be checked against the runtime's own before
   anything is placed on the device. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_gpu_matvec_check(FlyweightV2Model* model,
    const char* name, const float* input, int32_t inputs, int32_t outputs,
    float* out_gpu, float* out_cpu, int32_t device, int32_t iterations,
    double* seconds);
/* One stored lightning-indexer key, dequantized. The cache is built from the
   first token but nothing reads it until a sequence is long enough for the
   indexer to run, so this is how the compressor behind it gets checked. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_indexer_key(const FlyweightV2Deepseek4Runtime* runtime,
    uint32_t layer, uint32_t block, float* out, int32_t outputs);
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_indexer_scores(const float* queries,
    const float* keys, const float* weights, int32_t heads, int32_t dim,
    int32_t entries, float* out);
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_top_k(const float* scores, int32_t entries,
    int32_t keep, uint8_t* out);
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_compress(const float* values, const float* scores,
    int32_t positions, int32_t width, float* output);
/* Matvec against one expert of a stacked [inputs, outputs, experts] tensor. */
FLYWEIGHT_V2_API int flyweight_v2_expert_matvec(const FlyweightV2Model* model, const char* name,
    int32_t expert, const float* input, int32_t inputs, float* output, int32_t outputs);
/* Expert routing for one token. `bias` may be NULL. `select` false means the
   caller already filled `chosen` from a hash table and only wants weights. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_router(const float* logits, const float* bias,
    int32_t experts, int32_t used, float weight_scale, float sum_floor,
    int32_t select, int32_t* chosen, float* weights);
/* SwiGLU with both halves clamped to +/- limit. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_swiglu(const float* gate, const float* up,
    int32_t size, float limit, float* output);
/* Rotary embedding over the trailing `rope_dim` of each of `count` rows of
   `stride`. Adjacent-pair layout. `inverse` undoes the rotation. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_rope(float* values, int32_t stride, int32_t rope_dim,
    int32_t count, int32_t position, float freq_base, float freq_scale, int32_t inverse,
    float ext_factor, float attn_factor, float beta_fast, float beta_slow,
    int32_t original_context);
/* Attention over the shared KV latent, with one sink logit per head. `sinks`
   and `mask` may be NULL. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_attention(const float* queries, const float* latents,
    const float* sinks, const uint8_t* mask, int32_t heads, int32_t head_dim,
    int32_t positions, float scale, float* output);
/* RMS normalization over `count` rows of `size`, with an optional gain. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_rms_norm(const float* input, const float* weight,
    int32_t size, int32_t count, float epsilon, float* output);
/* One DeepSeek-V4 hyper-connection step. `mixes`, `collapsed` and `combined`
   are optional; `combined` needs `block`. Sizes: streams/combined hc*n_embd,
   fn (2+hc)*hc rows of hc*n_embd, scale 3, base 2*hc+hc*hc, pre/post hc,
   comb hc*hc, collapsed/block n_embd. */
FLYWEIGHT_V2_API int flyweight_v2_deepseek4_hyper_connection(
    const float* streams, const float* fn, const float* scale, const float* base,
    int32_t n_embd, int32_t hc, int32_t sinkhorn_iterations,
    float rms_epsilon, float hc_epsilon, const float* block,
    float* mixes, float* pre, float* post, float* comb,
    float* collapsed, float* combined);
/* Whether the runtime can decode a GGML weight type on any backend. */
FLYWEIGHT_V2_API int flyweight_v2_quant_supported(uint32_t type);
/* Per-layer attention kinds for `deepseek4`. Returns the entry count when `out`
   is NULL or `capacity` is zero, else the number of entries written. */
FLYWEIGHT_V2_API int flyweight_v2_model_compress_ratios(const FlyweightV2Model* model, uint32_t* out, int32_t capacity);
FLYWEIGHT_V2_API int flyweight_v2_model_target_layers(const FlyweightV2Model* model, uint32_t* out, int32_t capacity);
/* DFlash feature fusion: fc(concat(target layer inputs)) followed by the
   sidecar encoder RMS norm. */
FLYWEIGHT_V2_API int flyweight_v2_dspark_encode(const FlyweightV2Model* model,
    const float* features, uint64_t elements, float* output, uint64_t output_elements);
FLYWEIGHT_V2_API int flyweight_v2_dspark_runtime_create(FlyweightV2Model* model,
    uint32_t context_limit, FlyweightV2DsparkRuntime** out);
FLYWEIGHT_V2_API void flyweight_v2_dspark_runtime_free(FlyweightV2DsparkRuntime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_dspark_runtime_reset(FlyweightV2DsparkRuntime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_dspark_inject(FlyweightV2DsparkRuntime* runtime,
    const float* fused, uint64_t elements);
FLYWEIGHT_V2_API int flyweight_v2_dspark_cached(const FlyweightV2DsparkRuntime* runtime,
    uint32_t layer, uint32_t position, float* output, uint64_t elements);
/* Apply the chained DSpark Markov bias and confidence projection to one draft
   block. `base_logits` and `hidden` are row-major. */
FLYWEIGHT_V2_API int flyweight_v2_dspark_heads(const FlyweightV2Model* model,
    const float* base_logits, const float* hidden, uint32_t rows,
    uint32_t anchor_token, float* logits, float* confidence, uint32_t* tokens);
FLYWEIGHT_V2_API int flyweight_v2_dspark_attention(const FlyweightV2DsparkRuntime* runtime,
    uint32_t layer, const float* queries, const float* noise_kv, uint32_t rows,
    float* output, uint64_t elements);
FLYWEIGHT_V2_API int flyweight_v2_dspark_attention_stage(FlyweightV2DsparkRuntime* runtime,
    uint32_t layer, const float* streams, uint32_t rows, float* output, uint64_t elements);
FLYWEIGHT_V2_API int flyweight_v2_dspark_ffn_stage(FlyweightV2DsparkRuntime* runtime,
    uint32_t layer, const float* streams, uint32_t rows, float* output, uint64_t elements);
FLYWEIGHT_V2_API int flyweight_v2_dspark_decode_hidden(FlyweightV2DsparkRuntime* runtime,
    const float* embeddings, uint32_t rows, float* hidden, float* normalized,
    uint64_t elements);
/* Copies tokenizer.chat_template from GGUF metadata. `length` receives the
   UTF-8 byte count without the trailing NUL. A null/zero-capacity output can
   query the required size; an absent key reports length zero. */
FLYWEIGHT_V2_API int flyweight_v2_model_chat_template(const FlyweightV2Model* model, char* output, uint64_t capacity, uint64_t* length);
/* Returns the layer's trained attention window. 0 means global attention. */
FLYWEIGHT_V2_API int flyweight_v2_model_attention_window(const FlyweightV2Model* model, uint32_t layer, uint32_t* out);
FLYWEIGHT_V2_API int flyweight_v2_tensor_info(const FlyweightV2Model* model, uint64_t index, FlyweightV2TensorInfo* out);
FLYWEIGHT_V2_API int flyweight_v2_tensor_find(const FlyweightV2Model* model, const char* name, FlyweightV2TensorInfo* out);
/* BailingMoE3 (Ling 3.0) host execution.

   A straightforward f32 forward pass on the CPU: correct, unoptimized, and the
   thing the eventual kernels are checked against. Requires a model whose
   tensors are f32 (open an HF checkpoint with FLYWEIGHT_HF_QUANT=F32); the
   quantized path runs through the main runtime once its kernels land.

   `flyweight_v2_bailing_eval` consumes `count` tokens starting at the runtime's
   current position and writes `vocabulary_size` logits for the LAST one. Call
   it repeatedly to decode; call reset to start a new sequence. */
FLYWEIGHT_V2_API int flyweight_v2_bailing_create(const FlyweightV2Model* model, uint32_t capacity, FlyweightV2BailingRuntime** out);
FLYWEIGHT_V2_API void flyweight_v2_bailing_destroy(FlyweightV2BailingRuntime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_bailing_reset(FlyweightV2BailingRuntime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_bailing_eval(FlyweightV2BailingRuntime* runtime, const uint32_t* tokens, uint32_t count, float* logits);
/* Whether creation actually got the device. Creation asks for the GPU whenever
   there is one and falls back to the host silently, so nothing but the runtime
   knows which path it is on. Writes 1 for the device and 0 for the host. */
FLYWEIGHT_V2_API int flyweight_v2_bailing_uses_gpu(FlyweightV2BailingRuntime* runtime, int* out);

/* Speculative decode via the checkpoint's nextn draft block, host path.
   `mtp_available` says whether the checkpoint carries one. A round drafts up
   to `wanted` (at most 8) tokens from `next_token` -- which must NOT have
   been evaluated yet -- verifies them in one batched target pass, commits
   the agreed prefix and writes the target's tokens (at least one) to
   `out_tokens`. Feed the LAST emitted token back as the next round's
   `next_token`. Requires a preceding host-path eval to seed the draft's
   conditioning hidden. `mtp_stats` reports lifetime draft/accept/reject
   counters. */
FLYWEIGHT_V2_API int flyweight_v2_bailing_mtp_available(FlyweightV2BailingRuntime* runtime, int* out);
FLYWEIGHT_V2_API int flyweight_v2_bailing_mtp_round(FlyweightV2BailingRuntime* runtime, uint32_t slot_index, uint32_t next_token, uint32_t wanted, uint32_t* out_tokens, uint32_t* out_count);
FLYWEIGHT_V2_API int flyweight_v2_bailing_mtp_stats(FlyweightV2BailingRuntime* runtime, uint64_t* drafted, uint64_t* accepted, uint64_t* rejected);
/* Watch a prompt as it is evaluated, and optionally stop it.

   `callback(user, processed, total)` runs on entry, at internal tile
   boundaries (roughly every 128 tokens) and on completion of a multi-token
   `flyweight_v2_bailing_eval`, with `total` equal to that call's `count`.
   Returning non-zero abandons the evaluation, which then fails like any other
   error; the runtime is left usable but with a partially advanced sequence, so
   reset before using it again. A NULL callback clears the watcher.

   Single-token evaluations are not reported: there is nothing to watch, and a
   callback per decoded token is pure overhead. */
FLYWEIGHT_V2_API int flyweight_v2_bailing_set_progress(FlyweightV2BailingRuntime* runtime, int (*callback)(void* user, uint32_t processed, uint32_t total), void* user);
/* Snapshot and restore the LIVE sequence, so a prefix can be reused instead of
   re-evaluated. Sized by the tokens the runtime holds rather than by its
   capacity, and machine-local (native endianness and float layout) like the HF
   weight cache: a snapshot is validated on load and rejected, never
   reinterpreted.

   Two calls. Pass buffer = NULL and capacity = 0 to learn the size, then a
   buffer of at least that size; `length` receives the size in both cases. */
FLYWEIGHT_V2_API int flyweight_v2_bailing_cache_save(FlyweightV2BailingRuntime* runtime, void* buffer, uint64_t capacity, uint64_t* length);
FLYWEIGHT_V2_API int flyweight_v2_bailing_cache_load(FlyweightV2BailingRuntime* runtime, const void* buffer, uint64_t length);
/* Independent sequence slots.

   A runtime created with `slots > 1` holds that many complete sequences: each
   has its own position, its own per-layer caches on the host, and its own
   MLA/KDA state on the device. Everything else -- the weights, the scratch,
   the compiled kernels -- is shared, because slots run INTERLEAVED rather than
   batched: exactly one forward pass is in flight at a time and the caller
   round-robins a token per slot. What that buys is that a long prompt on one
   sequence no longer blocks a decode on another; it is not a throughput
   feature.

   Every call above is the slot-0 alias of the corresponding call here, and
   `flyweight_v2_bailing_create` means `slots = 1`. A slot index at or past the
   count is an error, never a read past the end.

   Sizing is checked up front: creation fails with the per-slot cost and the
   shortfall rather than running out of device memory part way through. On
   Ling-3.0-tiny at a 65k capacity a slot is roughly 918 MiB, so asking for
   several is a decision, not a detail. */
FLYWEIGHT_V2_API int flyweight_v2_bailing_create_slots(const FlyweightV2Model* model, uint32_t capacity, uint32_t slots, FlyweightV2BailingRuntime** out);
FLYWEIGHT_V2_API int flyweight_v2_bailing_slot_count(FlyweightV2BailingRuntime* runtime, uint32_t* out);
FLYWEIGHT_V2_API int flyweight_v2_bailing_eval_slot(FlyweightV2BailingRuntime* runtime, uint32_t slot, const uint32_t* tokens, uint32_t count, float* logits);
FLYWEIGHT_V2_API int flyweight_v2_bailing_reset_slot(FlyweightV2BailingRuntime* runtime, uint32_t slot);
FLYWEIGHT_V2_API int flyweight_v2_bailing_cache_save_slot(FlyweightV2BailingRuntime* runtime, uint32_t slot, void* buffer, uint64_t capacity, uint64_t* length);
FLYWEIGHT_V2_API int flyweight_v2_bailing_cache_load_slot(FlyweightV2BailingRuntime* runtime, uint32_t slot, const void* buffer, uint64_t length);

/* Execution for Raon-1 (raon1) checkpoints.
   Supports Raon-mHC (4 parallel streams), hybrid recurrent RDA / NoPE MLA attention,
   and SiTU-GLU dense & sparse MoE blocks. */
FLYWEIGHT_V2_API int flyweight_v2_raon_create(const FlyweightV2Model* model, uint32_t capacity, FlyweightV2RaonRuntime** out);
FLYWEIGHT_V2_API void flyweight_v2_raon_destroy(FlyweightV2RaonRuntime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_raon_reset(FlyweightV2RaonRuntime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_raon_eval(FlyweightV2RaonRuntime* runtime, const uint32_t* tokens, uint32_t count, float* logits);
FLYWEIGHT_V2_API int flyweight_v2_raon_set_progress(FlyweightV2RaonRuntime* runtime, int (*callback)(void* user, uint32_t processed, uint32_t total), void* user);
FLYWEIGHT_V2_API int flyweight_v2_raon_cache_save(FlyweightV2RaonRuntime* runtime, void* buffer, uint64_t capacity, uint64_t* length);
FLYWEIGHT_V2_API int flyweight_v2_raon_cache_load(FlyweightV2RaonRuntime* runtime, const void* buffer, uint64_t length);
FLYWEIGHT_V2_API int flyweight_v2_raon_create_slots(const FlyweightV2Model* model, uint32_t capacity, uint32_t slots, FlyweightV2RaonRuntime** out);
FLYWEIGHT_V2_API int flyweight_v2_raon_slot_count(FlyweightV2RaonRuntime* runtime, uint32_t* out);
FLYWEIGHT_V2_API int flyweight_v2_raon_eval_slot(FlyweightV2RaonRuntime* runtime, uint32_t slot, const uint32_t* tokens, uint32_t count, float* logits);
FLYWEIGHT_V2_API int flyweight_v2_raon_reset_slot(FlyweightV2RaonRuntime* runtime, uint32_t slot);
FLYWEIGHT_V2_API int flyweight_v2_raon_cache_save_slot(FlyweightV2RaonRuntime* runtime, uint32_t slot, void* buffer, uint64_t capacity, uint64_t* length);
FLYWEIGHT_V2_API int flyweight_v2_raon_cache_load_slot(FlyweightV2RaonRuntime* runtime, uint32_t slot, const void* buffer, uint64_t length);
FLYWEIGHT_V2_API int flyweight_v2_raon_uses_gpu(const FlyweightV2RaonRuntime* runtime, int* out);
FLYWEIGHT_V2_API int flyweight_v2_raon_plan(FlyweightV2RaonRuntime* runtime, FlyweightV2PlacementPlan* out);
FLYWEIGHT_V2_API int flyweight_v2_raon_create_with_options(const FlyweightV2Model* model, uint32_t capacity, uint32_t slots, int32_t expert_mode, int32_t gpu_layers, const char* gpu_layer_selection, FlyweightV2RaonRuntime** out);
FLYWEIGHT_V2_API int flyweight_v2_raon_layer_on_gpu(const FlyweightV2RaonRuntime* runtime, uint32_t layer);
/* As _create_with_options, plus the MLA cache type: 0 f32, 1 f16, 2 bf16
   (the placement codes; one type, the latent is both key and value). */
FLYWEIGHT_V2_API int flyweight_v2_raon_create_ex(const FlyweightV2Model* model, uint32_t capacity, uint32_t slots, int32_t expert_mode, int32_t gpu_layers, const char* gpu_layer_selection, int32_t cache_type, FlyweightV2RaonRuntime** out);

FLYWEIGHT_V2_API int flyweight_v2_qwen_validate(const FlyweightV2Model* model);
FLYWEIGHT_V2_API int flyweight_v2_qwen_tensor_role(const FlyweightV2Model* model, const char* role, FlyweightV2TensorInfo* out);
FLYWEIGHT_V2_API int flyweight_v2_qwen_layer_tensor(const FlyweightV2Model* model, uint32_t layer, const char* role, FlyweightV2TensorInfo* out);
FLYWEIGHT_V2_API int flyweight_v2_qwen_embedding(const FlyweightV2Model* model, uint32_t token, float* output, uint64_t elements);
FLYWEIGHT_V2_API int flyweight_v2_qwen_lm_head(const FlyweightV2Model* model, const float* hidden, float* logits, uint64_t vocabulary, uint64_t elements);
FLYWEIGHT_V2_API int flyweight_v2_qwen_token_text(const FlyweightV2Model* model, uint32_t token, char* output, uint64_t capacity);
FLYWEIGHT_V2_API int flyweight_v2_token_id(const FlyweightV2Model* model, const char* text, uint32_t* token);
FLYWEIGHT_V2_API int flyweight_v2_tokenize(const FlyweightV2Model* model, const char* text, uint32_t* tokens, uint64_t capacity, uint64_t* count);
/* The same for `length` bytes of text that is data: control tokens spelled out
 * in it stay ordinary text. Fails for a tokenizer that does not support it. */
FLYWEIGHT_V2_API int flyweight_v2_tokenize_data(const FlyweightV2Model* model, const char* text, uint64_t length, uint32_t* tokens, uint64_t capacity, uint64_t* count);
/* Pre-tokenizer piece boundaries as byte offsets, with a trailing end offset,
   so `count` is one more than the number of pieces. A NULL `offsets` asks for
   the count alone. */
FLYWEIGHT_V2_API int flyweight_v2_pretokenize(const FlyweightV2Model* model, const char* text, uint64_t* offsets, uint64_t capacity, uint64_t* count);
FLYWEIGHT_V2_API int flyweight_v2_tensor_read(const FlyweightV2Model* model, uint64_t index, void* dst, uint64_t bytes);
FLYWEIGHT_V2_API int flyweight_v2_tensor_read_slice(const FlyweightV2Model* model, uint64_t index, uint64_t offset, void* dst, uint64_t bytes);
FLYWEIGHT_V2_API int flyweight_v2_tensor_view(const FlyweightV2Model* model, uint64_t index, uint64_t offset, uint64_t bytes, const void** out);
FLYWEIGHT_V2_API int flyweight_v2_qwen_runtime_create(FlyweightV2Model* model, const FlyweightV2QwenRuntimeOptions* options, FlyweightV2QwenRuntime** out);
FLYWEIGHT_V2_API void flyweight_v2_qwen_runtime_destroy(FlyweightV2QwenRuntime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_qwen_runtime_info(const FlyweightV2QwenRuntime* runtime, FlyweightV2QwenRuntimeInfo* out);
FLYWEIGHT_V2_API int flyweight_v2_qwen_runtime_layer_on_gpu(const FlyweightV2QwenRuntime* runtime, uint32_t layer);
FLYWEIGHT_V2_API int flyweight_v2_qwen_runtime_plan(const FlyweightV2QwenRuntime* runtime, FlyweightV2PlacementPlan* out);
FLYWEIGHT_V2_API int flyweight_v2_qwen_runtime_reset(FlyweightV2QwenRuntime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_qwen_runtime_cancel(FlyweightV2QwenRuntime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_qwen_runtime_prepare(FlyweightV2QwenRuntime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_qwen_runtime_synchronize(FlyweightV2QwenRuntime* runtime);
FLYWEIGHT_V2_API int flyweight_v2_qwen_runtime_decode(FlyweightV2QwenRuntime* runtime, uint32_t input_token, uint32_t* output_token);
/* Run the attached vision tower over one image: `pixels` is HWC f32,
   normalized with the tower's mean/std, sides multiples of
   patch_size * spatial_merge_size (see flyweight_v2_vision_resize). Writes
   tokens * row_width floats to `output`; `capacity` is in floats. Needs a
   prepared runtime. */
FLYWEIGHT_V2_API int flyweight_v2_qwen_vision_encode(FlyweightV2QwenRuntime* runtime, const float* pixels, uint32_t width, uint32_t height, float* output, uint64_t capacity);
FLYWEIGHT_V2_API int flyweight_v2_qwen_runtime_generate(FlyweightV2QwenRuntime* runtime, const uint32_t* prompt_tokens, uint64_t prompt_count, uint64_t max_tokens, FlyweightV2TokenCallback callback, void* user_data);
/* What the model gives each word of a text it is made to read, for quality
   tests. tokens[0, first) is the prompt, read as a request's prompt is; every
   later token is fed through the reply path, `window` at a time (1: the
   one-token step; up to drafts + 1: the pass that checks drafts). Row r is the
   distribution of tokens[first + r]: its log-probability in target_logprobs,
   the likeliest token in `best`, and in `picked` the token the engine itself
   chose, which must be a best one. With `given` nonzero, `ids` holds `top`
   tokens a row whose log-probabilities are wanted (ids outside the vocabulary
   are skipped); otherwise it receives the `top` likeliest, best first. */
FLYWEIGHT_V2_API int flyweight_v2_qwen_runtime_score(FlyweightV2QwenRuntime* runtime, const uint32_t* tokens, uint64_t count, uint64_t first, uint32_t window, uint32_t top, int given, uint32_t* ids, float* logprobs, float* target_logprobs, uint32_t* best, uint32_t* picked);
/* Writes one attention layer's live KV window as f32 for the TurboQuant
   quality harness: int32 count, int32 head_dim, then the keys and the values. */
FLYWEIGHT_V2_API int flyweight_v2_qwen_runtime_dump_kv(FlyweightV2QwenRuntime* runtime, uint32_t layer_index, const char* path);
/* The host prompt cache on disk, so a session survives a restart. `save`
   first spills every slot's conversation into the host cache, then writes
   each entry as one file under `directory` (unchanged ones only have their
   recency refreshed) and deletes the files the cache no longer holds.
   `load` reads entries back into the host cache, newest first within its
   budget. `fingerprint` describes the configuration: it is stored in every
   file and a file whose fingerprint differs is skipped, as is one whose state
   layout does not match this runtime. Both are no-ops without a prepared
   runtime and a host cache budget; neither may run beside a generation. */
FLYWEIGHT_V2_API int flyweight_v2_qwen_prompt_cache_save(FlyweightV2QwenRuntime* runtime, const char* directory, const char* fingerprint, uint64_t* written);
FLYWEIGHT_V2_API int flyweight_v2_qwen_prompt_cache_load(FlyweightV2QwenRuntime* runtime, const char* directory, const char* fingerprint, uint64_t* loaded, uint64_t* bytes);
/* Importance-matrix capture, armed by FLYWEIGHT_IMATRIX=1 at prepare. `count`
   is how many weight tensors have seen activations. `entry` reads one of
   them: the tensor name, its channel width (input channels, times experts
   for a stacked tensor), the activation rows accumulated, and -- when `sums`
   is non-null and `sums_capacity` covers the width -- the per-channel sums
   of squared activations, device and host accumulators merged. */
FLYWEIGHT_V2_API int flyweight_v2_qwen_imatrix_count(FlyweightV2QwenRuntime* runtime, uint64_t* count);
FLYWEIGHT_V2_API int flyweight_v2_qwen_imatrix_entry(FlyweightV2QwenRuntime* runtime, uint64_t slot, char* name, uint64_t name_capacity, float* sums, uint64_t sums_capacity, uint64_t* width, uint64_t* rows_seen);
FLYWEIGHT_V2_API int flyweight_v2_qwen_task_submit(FlyweightV2QwenRuntime* runtime, const uint32_t* prompt_tokens, uint64_t prompt_count, uint64_t max_tokens, const uint32_t* stop_tokens, uint64_t stop_count, uint64_t* task_id);
FLYWEIGHT_V2_API int flyweight_v2_qwen_task_submit_sampling(FlyweightV2QwenRuntime* runtime, const uint32_t* prompt_tokens, uint64_t prompt_count, uint64_t max_tokens, const uint32_t* stop_tokens, uint64_t stop_count, float temperature, uint32_t top_k, float top_p, uint64_t seed, uint32_t has_seed, uint64_t* task_id);
/* As above, plus the repetition penalties. `repetition_penalty` scales a
   recently generated token's logit toward zero (1 = off, [1, 2]);
   `presence_penalty` and `frequency_penalty` subtract from it once per token
   seen and once per occurrence ([0, 2]). `penalty_window` is how many of the
   most recent generated tokens are considered -- the prompt is never
   penalized. Without these a low-bit checkpoint can lock onto a line and
   repeat it until the token budget runs out. */
FLYWEIGHT_V2_API int flyweight_v2_qwen_task_submit_penalties(FlyweightV2QwenRuntime* runtime, const uint32_t* prompt_tokens, uint64_t prompt_count, uint64_t max_tokens, const uint32_t* stop_tokens, uint64_t stop_count, float temperature, uint32_t top_k, float top_p, float repetition_penalty, float presence_penalty, float frequency_penalty, uint32_t penalty_window, uint64_t seed, uint32_t has_seed, uint64_t* task_id);
/* As above, plus `min_p` -- llama.cpp's min-p cut: after top_p, drop every
   candidate whose probability is below min_p times the best candidate's
   (0 disables, [0, 1]) -- and a tool specification -- `[{"name": ..., "parameters":
   [{"name": ..., "required": true}]}]` -- that constrains the sampler while a
   tool call is open, so a required parameter cannot be skipped. Null or empty
   leaves the sampler unconstrained. */
FLYWEIGHT_V2_API int flyweight_v2_qwen_task_submit_grammar(FlyweightV2QwenRuntime* runtime, const uint32_t* prompt_tokens, uint64_t prompt_count, uint64_t max_tokens, const uint32_t* stop_tokens, uint64_t stop_count, float temperature, uint32_t top_k, float top_p, float min_p, float repetition_penalty, float presence_penalty, float frequency_penalty, uint32_t penalty_window, uint64_t seed, uint32_t has_seed, const char* tool_specification, uint64_t* task_id);
/* As flyweight_v2_qwen_task_submit_grammar, with images. Each image's
   pixels are HWC f32 normalized with the tower's mean/std and sized per
   flyweight_v2_vision_resize; `token_offset` is the prompt index of its
   first token, and the prompt must hold `tokens` placeholder ids from there
   (their embeddings are replaced by the tower's rows). `hash` identifies the
   content for prefix reuse: two prompts whose token ids agree but whose
   images differ must not share cached KV. Pixels are copied at submit. */
typedef struct FlyweightV2QwenImage {
    const float* pixels;
    uint32_t width, height;
    uint64_t token_offset;
    uint64_t hash;
} FlyweightV2QwenImage;
FLYWEIGHT_V2_API int flyweight_v2_qwen_task_submit_vision(FlyweightV2QwenRuntime* runtime, const uint32_t* prompt_tokens, uint64_t prompt_count, uint64_t max_tokens, const uint32_t* stop_tokens, uint64_t stop_count, float temperature, uint32_t top_k, float top_p, float min_p, float repetition_penalty, float presence_penalty, float frequency_penalty, uint32_t penalty_window, uint64_t seed, uint32_t has_seed, const char* tool_specification, const FlyweightV2QwenImage* images, uint64_t image_count, uint64_t* task_id);
/* The vision entry point plus `anchor`: where the prompt's shared opening
   (system prompt and tool declarations) ends, or 0 when unknown. Prefix reuse
   on a recurrent model can only restart from a checkpoint, so the first one
   goes there and a later prompt repeating that opening reuses all of it.
   `images` may be null with `image_count` 0. */
FLYWEIGHT_V2_API int flyweight_v2_qwen_task_submit_anchored(FlyweightV2QwenRuntime* runtime, const uint32_t* prompt_tokens, uint64_t prompt_count, uint64_t max_tokens, const uint32_t* stop_tokens, uint64_t stop_count, float temperature, uint32_t top_k, float top_p, float min_p, float repetition_penalty, float presence_penalty, float frequency_penalty, uint32_t penalty_window, uint64_t seed, uint32_t has_seed, const char* tool_specification, const FlyweightV2QwenImage* images, uint64_t image_count, uint64_t anchor, uint64_t* task_id);
FLYWEIGHT_V2_API int flyweight_v2_qwen_engine_step(FlyweightV2QwenRuntime* runtime, FlyweightV2QwenTaskEvent* events, uint64_t capacity, uint64_t* count);
/* Work the engine can do while it has nothing to run: spill unowned slots to
   the host prompt cache, which admission would otherwise do in front of the
   next prompt. Call from the engine thread when a step produced no work. */
FLYWEIGHT_V2_API int flyweight_v2_qwen_engine_idle_maintenance(FlyweightV2QwenRuntime* runtime);
/* How often this run's replies used each expert, layer by layer (`count` is
   layers * experts, or 0 before the first reply); a null `uses` only queries
   it. Loading such counts after prepare fills the GPU expert cache with the
   most used ones, so the first reply starts with them; `placed` is how many
   moved in. Call both from the engine thread, or before it starts. */
FLYWEIGHT_V2_API int flyweight_v2_qwen_expert_profile_read(FlyweightV2QwenRuntime* runtime, float* uses, uint64_t capacity, uint64_t* count);
FLYWEIGHT_V2_API int flyweight_v2_qwen_expert_profile_load(FlyweightV2QwenRuntime* runtime, const float* uses, uint64_t count, uint64_t* placed);
FLYWEIGHT_V2_API int flyweight_v2_qwen_task_cancel(FlyweightV2QwenRuntime* runtime, uint64_t task_id);
/* Why a task reported kind 2 (error): the native exception text, retained
   until read. `length` receives the byte count without the NUL; a null or
   zero-capacity `output` only queries it. Length zero means no message is
   held for that id. */
FLYWEIGHT_V2_API int flyweight_v2_qwen_task_error(FlyweightV2QwenRuntime* runtime, uint64_t task_id, char* output, uint64_t capacity, uint64_t* length);

FLYWEIGHT_V2_API const char* flyweight_v2_last_error(void);
FLYWEIGHT_V2_API uint32_t flyweight_v2_version(void);
FLYWEIGHT_V2_API uint64_t flyweight_v2_runtime_options_size(void);
FLYWEIGHT_V2_API uint64_t flyweight_v2_runtime_info_size(void);
FLYWEIGHT_V2_API uint64_t flyweight_v2_placement_plan_size(void);
FLYWEIGHT_V2_API int flyweight_v2_gpu_probe(int32_t device, FlyweightV2GpuInfo* out);
/* One token from `vocabulary` logits: greedy when temperature <= 0, otherwise
   top_k (0 = all), top_p and min_p (0 = off) over softmax(logits / temperature),
   drawn with `uniform` in [0, 1). The sampler the Python runtimes use when numpy
   is not installed. */
FLYWEIGHT_V2_API int flyweight_v2_sample_logits(const float* logits, uint32_t vocabulary,
                                                float temperature, uint32_t top_k, float top_p,
                                                float min_p, double uniform, uint32_t* token);
FLYWEIGHT_V2_API int flyweight_v2_memory_plan(uint64_t budget, uint64_t static_weights, uint64_t kv_state, uint64_t workspace, uint64_t active_experts, uint64_t staging, FlyweightV2MemoryPlan* out);
FLYWEIGHT_V2_API int flyweight_v2_gpu_available(void);
FLYWEIGHT_V2_API int flyweight_v2_gpu_init(int32_t device);
FLYWEIGHT_V2_API int flyweight_v2_gpu_compile(const char* source, const char* const* options, int32_t option_count, int32_t device, char* log_buffer, int32_t log_capacity);
FLYWEIGHT_V2_API int flyweight_v2_gpu_rms_norm(uint64_t input, uint64_t weights, uint64_t output, int32_t size, float epsilon, int32_t one_centered);
FLYWEIGHT_V2_API int flyweight_v2_gpu_q4_matvec(uint64_t packed, uint64_t scales, uint64_t input, uint64_t output, uint64_t stream, int32_t rows, int32_t columns);
FLYWEIGHT_V2_API int flyweight_v2_gpu_dense_projection(uint64_t input, uint64_t norm_weights, uint64_t normalized, uint64_t packed, uint64_t scales, uint64_t projection, int32_t rows, int32_t columns, float epsilon, int32_t one_centered);
FLYWEIGHT_V2_API int flyweight_v2_gpu_dense_residual(uint64_t input, uint64_t norm_weights, uint64_t normalized, uint64_t packed, uint64_t scales, uint64_t output, int32_t rows, int32_t columns, float epsilon, int32_t one_centered);
FLYWEIGHT_V2_API int flyweight_v2_gpu_attention(uint64_t query, uint64_t keys, uint64_t values, uint64_t output, int32_t heads, int32_t kv_heads, int32_t head_dim, int32_t tokens, float scale);
FLYWEIGHT_V2_API int flyweight_v2_gpu_decoder_attention_step(uint64_t input, uint64_t norm_weights, uint64_t normalized, uint64_t qkv_packed, uint64_t qkv_scales, uint64_t qkv, uint64_t cache_keys, uint64_t cache_values, uint64_t attention_output, uint64_t out_packed, uint64_t out_scales, uint64_t output, int32_t hidden_size, int32_t heads, int32_t kv_heads, int32_t head_dim, int32_t position, int32_t capacity, float epsilon, int32_t one_centered);
FLYWEIGHT_V2_API int flyweight_v2_kv_cache_create(uint64_t cache_keys, uint64_t cache_values, int32_t capacity, int32_t kv_heads, int32_t head_dim, FlyweightV2KvCache** out);
FLYWEIGHT_V2_API void flyweight_v2_kv_cache_destroy(FlyweightV2KvCache* cache);
FLYWEIGHT_V2_API int flyweight_v2_kv_cache_reset(FlyweightV2KvCache* cache);
FLYWEIGHT_V2_API int flyweight_v2_kv_cache_position(const FlyweightV2KvCache* cache, int32_t* out);
FLYWEIGHT_V2_API int flyweight_v2_gpu_decoder_attention_cached(FlyweightV2KvCache* cache, uint64_t input, uint64_t norm_weights, uint64_t normalized, uint64_t qkv_packed, uint64_t qkv_scales, uint64_t qkv, uint64_t attention_output, uint64_t out_packed, uint64_t out_scales, uint64_t output, int32_t hidden_size, int32_t heads, float epsilon, int32_t one_centered);

#ifdef __cplusplus
}
#endif
