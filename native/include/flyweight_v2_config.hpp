#pragma once
#include <cstdint>
#include <string>
#include <vector>
namespace flyweight::v2 {
// Mistral 5 ("NemoChonk"). Everything the architecture does not share with the
// transformer keys above lives here, so no other family can read a half-filled
// field by accident. `layer_pattern` is the checkpoint's own string -- one
// character per sublayer, `M` a gated delta product, `*` a sparse attention,
// `E` a mixture of experts, `-` a dense feed-forward -- and is the only thing
// that says what a block contains.
// The vision tower (params.json "vision_encoder"): Pixtral's design.
struct Mistral5Vision {
    bool present=false;
    std::uint32_t width=0, intermediate=0, layers=0, heads=0, channels=3;
    std::uint32_t patch=0, max_image=0, merge=0;
    float rope_theta=10000.0f;
    std::uint32_t image_token=0, break_token=0, end_token=0;
    bool gelu_tanh=true;
};

struct Mistral5Config {
    std::string layer_pattern;
    Mistral5Vision vision;
    std::uint32_t residual_lanes=0;             // wide_residual.count
    float max_forget=0.0f;                      // wide_residual.max_forget
    std::uint32_t gdp_heads=0, gdp_key_dim=0, gdp_value_dim=0;
    std::uint32_t gdp_conv_kernel=0, gdp_householder=0;
    float gdp_decay_lower_bound=0.0f;           // 0 = unbounded
    std::uint32_t latent_size=0;                // routed experts' width
    float expert_scale=1.0f;
    float relu_clamp=0.0f;                      // 0 = plain squared ReLU
    std::uint32_t indexer_heads=0, indexer_dim=0, indexer_top_k=0;
    float indexer_epsilon=1e-6f;                // its layer norms; no GGUF key
    std::uint32_t mtp_layers=0;
    // The tokenizer reserves its first ids for control tokens; the merge rank
    // of every other token is its id less this.
    std::uint32_t special_tokens=0;
    // How a GGUF from another converter differs from Mistral's own values;
    // see flyweight_v2_mistral5_gguf.hpp.
    bool gains_applied=false;   // lane gains in place of their logits
    bool rates_applied=false;   // -exp(a_log) in place of a_log
    bool update_major=false;    // recurrent k/v/beta rows ordered by update
};

// Nemotron-Labs Dory 2.0 (flyweight_v2_dory2.hpp). `num_loops` and the ssm_* /
// conv_kernel geometry of its delta products are ModelConfig's own.
struct Dory2Config {
    std::string layer_pattern;                  // M delta product, * attention, - feed-forward
    std::string kv_cache_mode="per_loop";       // recurrent_kv_cache_mode
    std::uint32_t input_layers=0, recurrent_layers=0, output_layers=0;
    std::uint32_t max_loops=0, condition_size=0, adapter_rank=0;
    std::uint32_t householder_count=0;          // updates per token
    bool input_mixing=false;
};

struct ModelConfig {
    std::string architecture;
    std::uint32_t hidden_size=0, layer_count=0, attention_heads=0,
        attention_kv_heads=0, context_length=0, intermediate_size=0,
        expert_count=0, expert_used_count=0, vocabulary_size=0,
        rotary_dimension=0, full_attention_interval=0, sliding_window=0;
    // True entries identify sliding-window layers.  An empty pattern with a
    // non-zero sliding_window means every attention layer is sliding.
    std::vector<std::uint8_t> sliding_window_pattern;
    std::vector<std::uint32_t> attention_kv_heads_by_layer;
    // Laguna varies the query-head count between its full-attention and
    // sliding-window layers, so the head count arrives as an array there.
    std::vector<std::uint32_t> attention_heads_by_layer;
    std::uint32_t dense_intermediate_size=0, expert_intermediate_size=0;
    std::uint32_t per_layer_embedding_size=0, shared_kv_layers=0;
    std::uint32_t key_length=0, value_length=0;
    // The per-head width the architecture declares, which is NOT always
    // hidden_size / heads: BailingMoE3 is 1536/16 = 96 by that formula but
    // declares head_dim 128, and its KDA projections are heads*head_dim wide.
    std::uint32_t attention_head_dim=0;
    // Width of the short causal convolution in front of a linear-attention
    // layer. Zero means the architecture's own default.
    std::uint32_t conv_kernel=0;
    // Gated-delta geometry. Needed at load time on the HF path, where the
    // value-head order has to be rewritten; the GGUF path reads these off the
    // tensor shapes instead.
    std::uint32_t linear_value_heads=0, linear_key_heads=0, linear_head_dim=0;
    std::uint32_t key_length_swa=0, value_length_swa=0;
    // MLA per-head widths as a GGUF carries them. llama.cpp's bailingmoe3
    // conversion writes `attention.key_length` as the MQA cache-row width
    // (kv_lora + rope) and the true per-head q/k width under `_mla` keys;
    // the runtime geometry wants the per-head widths in key_length /
    // value_length, so these are folded over them post-parse.
    std::uint32_t key_length_mla=0, value_length_mla=0;
    std::uint32_t rotary_dimension_swa=0;
    float rope_freq_base_swa=0.0f, final_logit_softcap=0.0f;
    float rms_norm_epsilon=0.0f, rope_freq_base=0.0f;
    // `.attention.layer_norm_epsilon`: Nemotron H's fallback when the RMS key
    // is absent, as llama.cpp reads it.
    float layer_norm_epsilon=0.0f;
    // Interleaved M-RoPE (`rope.dimension_sections`, Qwen3-VL / Qwen3.5):
    // rotary pairs per temporal, height, width and extra component. All zero
    // means plain RoPE, where a text token's single position rotates every
    // pair -- which is also what the sections degenerate to when the three
    // positions coincide.
    std::uint32_t rope_sections[4]={0,0,0,0};
    bool has_rope_sections() const {
        return rope_sections[0]||rope_sections[1]||rope_sections[2]||rope_sections[3];
    }
    // Muse Glimmer scales the logits by a trained constant before the softcap.
    // Zero means the checkpoint carries no scale and the head output stands.
    float logit_scale=0.0f;
    // A sliding-window pattern written as a scalar period rather than a
    // per-layer array: the layer is sliding unless it closes the cycle.
    std::uint32_t sliding_window_period=0;
    // Leading blocks that carry a dense feed-forward instead of a router.
    std::uint32_t leading_dense_block_count=0;
    std::uint32_t expert_shared_intermediate_size=0;
    // GGUF llama_expert_gating_func_type: 1 = softmax, 2 = sigmoid.
    std::uint32_t expert_gating_func=0;
    // `noaux_tc` group-limited routing: experts are split into
    // `expert_group_count` groups and only the best `expert_group_used` of them
    // supply candidates. Zero means routing is not group limited.
    std::uint32_t expert_group_count=0, expert_group_used=0;
    std::uint32_t norm_groups=0;
    std::uint32_t value_expert_count=0, value_expert_used_count=0;
    bool expert_weights_norm=false;
    float expert_weights_scale=1.0f;
    // YaRN rope extension. A zero factor means the layer runs plain RoPE.
    std::uint32_t rope_original_context_length=0;
    float rope_scaling_factor=0.0f, yarn_attn_factor=1.0f;
    float yarn_beta_fast=32.0f, yarn_beta_slow=1.0f;
    bool rope_scaling_yarn=false;
    // DeepSeek-V4 (`deepseek4`). Multi-head latent attention carries a low-rank
    // query path and a compressed KV latent instead of per-head K/V.
    std::uint32_t q_lora_rank=0, kv_lora_rank=0;
    // The output projection is low-rank and grouped rather than a single matrix.
    std::uint32_t output_lora_rank=0, output_group_count=0;
    // Lightning indexer: the top-k selector that drives compressed sparse
    // attention, with its own head count, key width and selection budget.
    std::uint32_t indexer_head_count=0, indexer_key_length=0, indexer_top_k=0;
    // Per-layer attention kind. 0 = sliding window, 4 = compressed sparse
    // attention over 4:1 compressed tokens, 128 = heavily compressed attention.
    std::vector<std::uint32_t> compress_ratios;
    float compress_rope_freq_base=0.0f;
    // Hyper-connections replace the plain residual with `hyper_connection_count`
    // parallel streams mixed by a Sinkhorn-normalized router.
    std::uint32_t hyper_connection_count=0, sinkhorn_iterations=0;
    float sinkhorn_epsilon=0.0f;
    std::uint32_t expert_shared_count=0, hash_layer_count=0;
    // Nemotron H Mamba-2 geometry. The dt heads (`ssm_time_step_rank`) are
    // the scan's heads, each ssm_inner_size/heads channels wide; ssm_in
    // projects to 2*inner + 2*groups*state + heads values (z | x B C | dt) and
    // the causal conv runs over the inner + 2*groups*state x|B|C channels.
    std::uint32_t ssm_state_size=0, ssm_group_count=0;
    std::uint32_t ssm_inner_size=0, ssm_time_step_rank=0;
    // Width of the latent space the routed experts live in (Bolt compresses
    // every routed expert's input and output through shared ffn_latent_down /
    // ffn_latent_up projections). Zero on archs without the latent pair.
    std::uint32_t moe_latent_size=0;
    // Nemotron H Bolt sizes its routed experts per block: their FF width and
    // top-k are per-layer arrays (the expert count is the router's width),
    // while the scalar config fields keep the maxima.
    std::vector<std::uint32_t> expert_ff_by_layer, expert_used_by_layer;
    // qwen4exp gated residual: the same hyper_connection_count streams as
    // deepseek4 above, but mixed by a low-rank silu/sigmoid gate instead of a
    // Sinkhorn router. Zero low_rank means the architecture has no gated
    // residual.
    std::uint32_t hyper_connection_low_rank=0;
    // qwen4exp PLE: hashed n-gram embeddings added into the residual streams
    // at these layers (0-based block ids as the GGUF writes them). The u64
    // hash constants arrive verbatim from the conversion -- they are derived
    // from a training-time seed and cannot be recomputed here.
    std::vector<std::uint32_t> ple_layers;
    std::uint32_t ple_ngram_size=0, ple_heads_per_ngram=0, ple_conv_kernel=0;
    std::uint32_t ple_eos_token_id=0xffffffffu;
    std::vector<std::uint64_t> ple_multipliers, ple_head_offsets,
        ple_head_vocab_sizes;
    std::vector<std::uint32_t> target_layers;
    std::uint32_t draft_block_size=0;
    // Per-layer SwiGLU clamp bounds, routed experts and shared expert.
    std::vector<float> swiglu_clamp_exp, swiglu_clamp_shexp;
    // Diffusion components loaded from a diffusers directory (Z-Image's
    // `ZImageTransformer2DModel`, the FLUX `AutoencoderKL`). Zero on every
    // language model. The DiT reuses hidden_size / layer_count / heads /
    // intermediate_size / rms_norm_epsilon / rope_freq_base for its blocks and
    // rope_sections for the per-axis rotary widths (axes_dims); what has no
    // language-model analogue is spelled out here.
    std::uint32_t refiner_layer_count=0;      // n_refiner_layers
    std::uint32_t patch_size=0, in_channels=0; // latent patch side, latent channels
    std::uint32_t caption_dim=0;              // cap_feat_dim: the text encoder's width
    float time_scale=0.0f;                    // t_scale
    std::uint32_t rope_axis_lengths[3]={0,0,0}; // axes_lens
    // AutoencoderKL decoder geometry.
    std::uint32_t latent_channels=0, vae_layers_per_block=0, vae_norm_groups=0;
    std::uint32_t vae_block_channels[4]={0,0,0,0};
    bool vae_mid_attention=false;
    float latent_scale=0.0f, latent_shift=0.0f; // scaling_factor, shift_factor
    // Qwen-Image-2.1's autoencoder instead: five levels off one
    // `decoder_base_dim`, per-channel latent statistics rather than a scalar
    // scale/shift, and a temporal-upsample flag per level. The temporal path
    // itself is inert on a single frame, but the flag still decides the
    // duplicating shortcut's channel fan-out, so it has to survive the load.
    std::uint32_t vae_level_count=0, vae_decoder_base_dim=0, vae_encoder_base_dim=0, vae_spatial_scale=0;
    std::uint32_t vae_level_channels[5]={0,0,0,0,0};
    std::uint8_t vae_temporal_upsample[5]={0,0,0,0,0};
    std::vector<float> latents_mean, latents_std;
    // Qwen-Image-2.1 DiT: text and condition-image tokens modulate from t = 0
    // rather than the sampled timestep.
    bool causal_condition=false;
    // GGUF tokenizer terminator ids; max means the key was absent.
    std::uint32_t eos_token_id=0xffffffffu;
    std::uint32_t eot_token_id=0xffffffffu;
    std::uint32_t bos_token_id=0xffffffffu;
    std::uint32_t mask_token_id=0xffffffffu;
    // Raon-1 (raon1) hyperparameters
    float mhc_magnitude=2.0f;
    float situ_beta=4.0f;
    float situ_linear_beta=25.0f;
    float kda_gate_lower_bound=-5.0f;
    float latent_norm_rms_epsilon=1e-6f;
    // Inkling 2 (inkling2): a looped MoE transformer. `layer_count` is the
    // number of layer applications (48 on Inkling-2-Mini); the physical layers
    // stored in the file are `loop_core_end` plus the tail after it. The core
    // [loop_core_start, loop_core_end) runs `num_loops` times, the first pass
    // from the file's weights and later passes through the shared loop
    // controllers. There is no RoPE: positions enter through a relative bias
    // table (`relative_*`) and a log-scaled tau on the full-attention layers.
    std::uint32_t num_loops=1, loop_core_start=0, loop_core_end=0, loop_gate_rank=0;
    std::uint32_t attn_res_block_size=0;
    std::uint32_t relative_length=0, relative_extent=0, log_scale_floor=0;
    float qk_clip=0.0f, relative_clip=0.0f, log_scale_alpha=0.0f;
    // The embedding/output rows are padded past the tokenizer's vocabulary.
    std::uint32_t vocab_size_unpadded=0;
    Mistral5Config mistral5;
    Dory2Config dory2;
};
}
