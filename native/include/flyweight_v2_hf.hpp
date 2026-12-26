#pragma once

// HF checkpoint loading: `config.json` + sharded safetensors -> the same
// descriptors the GGUF path produces.
//
// Two things here are not mechanical.
//
// 1. Expert stacking. GGUF packs a layer's routed experts into one 3-D tensor
//    (`ffn_gate_exps.weight`) and the expert cache indexes into that block by
//    offset. HF stores one tensor per expert per projection -- and on this
//    checkpoint a single layer's 128 experts are spread across *8 different
//    shard mappings*. So a stacked descriptor cannot be one base pointer plus
//    an offset, which is all `Tensor::source` can express. Hence `Part`: a
//    descriptor may name an ordered list of disjoint source ranges whose
//    concatenation is the tensor. Single-part descriptors are the common case
//    and stay exactly as cheap as before.
//
// 2. Name translation. Everything downstream looks tensors up by the GGUF
//    `blk.N.*` convention, so the HF names are rewritten at load rather than
//    teaching every consumer a second vocabulary.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>
#include "flyweight_v2_vision.hpp"

#include "flyweight_v2_config.hpp"
#include "flyweight_v2_json.hpp"
#include "flyweight_v2_provider.hpp"
#include "flyweight_v2_safetensors.hpp"

namespace flyweight::v2::hf {

// One contiguous run of bytes inside one mapping.
struct Part {
    const std::uint8_t* source = nullptr;
    std::uint64_t offset = 0;
    std::uint64_t size = 0;
};

// A descriptor plus where its bytes live. `parts` is authoritative; a
// single-element list is an ordinary tensor.
// An elementwise fixup the GGUF conversion bakes in and the widened f32 values
// therefore have to carry too. Applied by hf::quantize after widening.
enum class Adjust : std::uint32_t {
    none = 0,
    // Qwen3.5 stores its RMS-norm weights as (w - 1): the block norms and the
    // final norm are used as (1 + w), while the gated-delta output norm is not.
    add_one = 1,
    // A_log is the log of the decay magnitude; the kernel wants -A.
    negative_exponential = 2,
};

struct HfTensor : TensorDescriptor {
    std::vector<Part> parts;
    Adjust adjust = Adjust::none;
    // A reorder that falls *inside* each row rather than on whole rows, for a
    // tensor that consumes a permuted dimension instead of producing one. Each
    // row is `column_order.size()` blocks of `column_block_elements`, and
    // destination block i reads source block column_order[i]. Empty is identity.
    //
    // Multi-part descriptors cannot express this -- it would need one part per
    // row per block -- so hf::quantize gathers it explicitly.
    std::vector<std::uint32_t> column_order;
    std::uint64_t column_block_elements = 0;

    bool contiguous() const { return parts.size() == 1; }
    // Copies the tensor out regardless of how many mappings it spans. This is
    // the only correct way to read a stacked expert block; consumers that
    // alias straight into a mapping must check `contiguous()` first.
    int read(void* destination, std::uint64_t bytes) const {
        if (!destination || bytes < size) return -1;
        auto* out = static_cast<std::uint8_t*>(destination);
        for (const auto& part : parts) {
            if (!part.source) return -1;
            std::memcpy(out, part.source + part.offset, part.size);
            out += part.size;
        }
        return 0;
    }

    // A pointer to [begin, begin+bytes) when that range lies inside a single
    // part, and null when it straddles two. Quantization walks a tensor in
    // tiles, and the overwhelming majority of tiles are interior to one part
    // even on a stacked expert block -- so this is what lets the common tile
    // read the mapping directly instead of copying first.
    const std::uint8_t* window(std::uint64_t begin, std::uint64_t bytes) const {
        if (bytes > size || begin > size - bytes) return nullptr;
        std::uint64_t at = 0;
        for (const auto& part : parts) {
            if (begin < at + part.size) {
                if (begin + bytes > at + part.size) return nullptr;
                return part.source ? part.source + part.offset + (begin - at) : nullptr;
            }
            at += part.size;
        }
        return nullptr;
    }

    // Copies an arbitrary byte range, crossing parts as needed.
    bool read_range(std::uint64_t begin, std::uint64_t bytes, void* destination) const {
        if (!destination || bytes > size || begin > size - bytes) return false;
        auto* out = static_cast<std::uint8_t*>(destination);
        std::uint64_t at = 0;
        for (const auto& part : parts) {
            if (!bytes) break;
            const std::uint64_t end = at + part.size;
            if (begin < end) {
                if (!part.source) return false;
                const std::uint64_t from = begin - at;
                const std::uint64_t take = std::min(bytes, part.size - from);
                std::memcpy(out, part.source + part.offset + from, take);
                out += take;
                begin += take;
                bytes -= take;
            }
            at = end;
        }
        return bytes == 0;
    }
};

// ---------------------------------------------------------------------------
// config.json -> ModelConfig
// ---------------------------------------------------------------------------

// `bailing_hybrid` / BailingMoeV3 (Ling 3.0). The upstream llama.cpp PR calls
// this `bailingmoe3`; prometheusAIR's GGUFs call it `bailing-hybrid`. Accept
// either spelling on input, emit the upstream one.
inline bool is_bailing_hybrid(const std::string& model_type,
                              const std::string& architecture) {
    return model_type == "bailing_hybrid" || model_type == "bailingmoe3" ||
           model_type == "bailing-hybrid" || architecture == "BailingMoeV3ForCausalLM";
}

// Qwen3.5 (`Qwen3_5ForConditionalGeneration`). The checkpoint is the
// vision-language one: `text_config` holds the decoder this runtime implements
// and `vision_config` a tower it does not, so the visual tensors are dropped
// rather than mapped. The GGUFs of this family call the text model `qwen35`.
inline bool is_qwen3_5(const std::string& model_type,
                       const std::string& architecture) {
    return model_type == "qwen3_5" || model_type == "qwen3_5_text" ||
           model_type == "qwen35" ||
           architecture == "Qwen3_5ForConditionalGeneration" ||
           architecture == "Qwen3_5ForCausalLM";
}

// Plain Qwen3 (`Qwen3ForCausalLM`): dense, every layer full attention with
// q/k norms, no query gate. Loaded here as the text encoder of Z-Image, whose
// conditioning is one of this model's hidden states; the Qwen decode runtime
// does not run it (see flyweight_v2_qwen_runtime_create).
inline bool is_qwen3(const std::string& model_type,
                     const std::string& architecture) {
    return model_type == "qwen3" || architecture == "Qwen3ForCausalLM";
}

inline ModelConfig config_from_qwen3(const json::Value& config) {
    ModelConfig out;
    out.architecture = "qwen3";
    out.hidden_size = static_cast<std::uint32_t>(config["hidden_size"].as_uint());
    out.layer_count =
        static_cast<std::uint32_t>(config["num_hidden_layers"].as_uint());
    out.attention_heads =
        static_cast<std::uint32_t>(config["num_attention_heads"].as_uint());
    out.attention_kv_heads =
        static_cast<std::uint32_t>(config["num_key_value_heads"].as_uint());
    out.context_length =
        static_cast<std::uint32_t>(config["max_position_embeddings"].as_uint());
    out.vocabulary_size = static_cast<std::uint32_t>(config["vocab_size"].as_uint());
    out.intermediate_size =
        static_cast<std::uint32_t>(config["intermediate_size"].as_uint());
    out.dense_intermediate_size = out.intermediate_size;
    out.rms_norm_epsilon =
        static_cast<float>(config["rms_norm_eps"].as_double(1e-6));
    out.attention_head_dim = static_cast<std::uint32_t>(config["head_dim"].as_uint(
        out.attention_heads ? out.hidden_size / out.attention_heads : 0));
    out.key_length = out.attention_head_dim;
    out.value_length = out.attention_head_dim;
    out.rotary_dimension = out.attention_head_dim;
    out.rope_freq_base = static_cast<float>(config["rope_theta"].as_double(1.0e6));
    if (config.contains("eos_token_id"))
        out.eos_token_id =
            static_cast<std::uint32_t>(config["eos_token_id"].as_uint());
    if (config.contains("bos_token_id"))
        out.bos_token_id =
            static_cast<std::uint32_t>(config["bos_token_id"].as_uint());
    return out;
}

// Qwen3-VL (`Qwen3VLForConditionalGeneration`), loaded here as Qwen-Image-2.1's
// text encoder. The decoder is a plain Qwen3 stack under `text_config`, spelled
// with Qwen3.5's `model.language_model.` prefix; the vision tower beside it is
// dropped. Text-to-image conditioning carries no image tokens, so the
// checkpoint's interleaved mrope degenerates to plain rope and the sections are
// not read.
inline bool is_qwen3_vl(const std::string& model_type,
                        const std::string& architecture) {
    return model_type == "qwen3_vl" || model_type == "qwen3_vl_text" ||
           architecture == "Qwen3VLForConditionalGeneration" ||
           architecture == "Qwen3VLForCausalLM";
}

inline ModelConfig config_from_qwen3_vl(const json::Value& config) {
    const auto& text = config.contains("text_config") ? config["text_config"] : config;
    ModelConfig out = config_from_qwen3(text);
    out.architecture = "qwen3vl";
    // Interleaved M-RoPE sections, for the image tokens Qwen-Image-2.1's
    // editing path puts into the prompt; a text-only prompt never reads them.
    if (text.contains("rope_scaling") && text["rope_scaling"].contains("mrope_section")) {
        const auto& sections = text["rope_scaling"]["mrope_section"];
        for (std::size_t axis = 0; axis < 3 && axis < sections.size(); ++axis)
            out.rope_sections[axis] = static_cast<std::uint32_t>(sections[axis].as_uint());
    }
    return out;
}

// The vision tower's geometry, in the shape the mmproj path fills from
// `clip.*` keys so the same host helpers (smart resize, patchify, position
// resampling) and the same tensor names serve both.
inline VisionConfig vision_config_from_qwen3_vl(const json::Value& config) {
    VisionConfig out;
    if (!config.contains("vision_config")) return out;
    const auto& vision = config["vision_config"];
    out.present = true;
    out.projector_type = "qwen3vl_merger";
    out.patch_size = static_cast<std::uint32_t>(vision["patch_size"].as_uint(16));
    out.embedding_length = static_cast<std::uint32_t>(vision["hidden_size"].as_uint());
    out.feed_forward_length = static_cast<std::uint32_t>(vision["intermediate_size"].as_uint());
    out.block_count = static_cast<std::uint32_t>(vision["depth"].as_uint());
    out.head_count = static_cast<std::uint32_t>(vision["num_heads"].as_uint());
    out.spatial_merge_size = static_cast<std::uint32_t>(vision["spatial_merge_size"].as_uint(2));
    out.projection_dim = static_cast<std::uint32_t>(vision["out_hidden_size"].as_uint());
    // num_position_embeddings is the learned grid's cell count, side^2.
    const auto cells = vision["num_position_embeddings"].as_uint(0);
    const auto side = static_cast<std::uint32_t>(std::lround(std::sqrt(static_cast<double>(cells))));
    out.image_size = side * out.patch_size;
    out.use_gelu = vision["hidden_act"].as_string() != "quick_gelu";
    const auto& deepstack = vision["deepstack_visual_indexes"];
    for (std::size_t i = 0; i < deepstack.size(); ++i)
        out.deepstack_layers.push_back(static_cast<std::uint32_t>(deepstack[i].as_uint()));
    return out;
}

// Diffusers components carry `_class_name` instead of `model_type`, and no
// tokenizer. Four are recognised: Z-Image's single-stream DiT and the FLUX
// 16-channel KL autoencoder it renders through, and Qwen-Image-2.1's DiT and
// its 64-channel RGBA autoencoder.
inline bool is_zimage_transformer(const json::Value& config) {
    return config["_class_name"].as_string() == "ZImageTransformer2DModel";
}

inline bool is_autoencoder_kl(const json::Value& config) {
    return config["_class_name"].as_string() == "AutoencoderKL";
}

inline bool is_qwenimage21_transformer(const json::Value& config) {
    return config["_class_name"].as_string() == "QwenImage21Transformer2DModel";
}

inline bool is_qwenimage21_autoencoder(const json::Value& config) {
    return config["_class_name"].as_string() == "AutoencoderKLQwenImage21";
}

// True for the diffusion components, which have no vocabulary and whose open
// must not look for tokenizer.json.
inline bool is_diffusion_architecture(const std::string& architecture) {
    return architecture == "zimage-dit" || architecture == "autoencoder-kl" ||
           architecture == "qwenimage21-dit" || architecture == "qwenimage21-vae";
}

inline ModelConfig config_from_zimage_transformer(const json::Value& config) {
    ModelConfig out;
    out.architecture = "zimage-dit";
    out.hidden_size = static_cast<std::uint32_t>(config["dim"].as_uint());
    out.layer_count = static_cast<std::uint32_t>(config["n_layers"].as_uint());
    out.refiner_layer_count =
        static_cast<std::uint32_t>(config["n_refiner_layers"].as_uint());
    out.attention_heads = static_cast<std::uint32_t>(config["n_heads"].as_uint());
    out.attention_kv_heads =
        static_cast<std::uint32_t>(config["n_kv_heads"].as_uint(out.attention_heads));
    if (!out.hidden_size || !out.attention_heads || !out.layer_count)
        throw std::runtime_error("ZImageTransformer2DModel config is incomplete");
    out.attention_head_dim = out.hidden_size / out.attention_heads;
    out.key_length = out.value_length = out.attention_head_dim;
    // FeedForward(dim, int(dim / 3 * 8)) in the reference.
    out.intermediate_size =
        static_cast<std::uint32_t>(out.hidden_size / 3 * 8);
    out.dense_intermediate_size = out.intermediate_size;
    out.rms_norm_epsilon = static_cast<float>(config["norm_eps"].as_double(1e-5));
    out.rope_freq_base = static_cast<float>(config["rope_theta"].as_double(256.0));
    out.time_scale = static_cast<float>(config["t_scale"].as_double(1000.0));
    out.caption_dim = static_cast<std::uint32_t>(config["cap_feat_dim"].as_uint());
    out.in_channels = static_cast<std::uint32_t>(config["in_channels"].as_uint(16));
    out.patch_size =
        static_cast<std::uint32_t>(config["all_patch_size"][0].as_uint(2));
    const auto& dims = config["axes_dims"];
    const auto& lens = config["axes_lens"];
    if (dims.size() != 3 || lens.size() != 3)
        throw std::runtime_error("ZImageTransformer2DModel rope must have three axes");
    std::uint32_t total = 0;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        out.rope_sections[axis] = static_cast<std::uint32_t>(dims[axis].as_uint());
        out.rope_axis_lengths[axis] = static_cast<std::uint32_t>(lens[axis].as_uint());
        total += out.rope_sections[axis];
    }
    if (total != out.attention_head_dim)
        throw std::runtime_error("ZImageTransformer2DModel axes_dims do not sum to head_dim");
    if (!config["qk_norm"].as_bool(true))
        throw std::runtime_error("ZImageTransformer2DModel without qk_norm is not supported");
    // The three attention projections are stacked into one [3*dim][dim]
    // matrix at load (see translate_zimage); build_tensors counts the pieces
    // as experts, so this is the stack depth, not a router.
    out.expert_count = 3;
    return out;
}

inline ModelConfig config_from_autoencoder_kl(const json::Value& config) {
    ModelConfig out;
    out.architecture = "autoencoder-kl";
    out.latent_channels =
        static_cast<std::uint32_t>(config["latent_channels"].as_uint(16));
    out.in_channels = static_cast<std::uint32_t>(config["out_channels"].as_uint(3));
    out.vae_layers_per_block =
        static_cast<std::uint32_t>(config["layers_per_block"].as_uint(2));
    out.vae_norm_groups =
        static_cast<std::uint32_t>(config["norm_num_groups"].as_uint(32));
    out.vae_mid_attention = config["mid_block_add_attention"].as_bool(true);
    out.latent_scale = static_cast<float>(config["scaling_factor"].as_double(1.0));
    out.latent_shift = static_cast<float>(config["shift_factor"].as_double(0.0));
    const auto& channels = config["block_out_channels"];
    if (channels.size() != 4)
        throw std::runtime_error("AutoencoderKL must have four resolution levels");
    for (std::size_t level = 0; level < 4; ++level)
        out.vae_block_channels[level] =
            static_cast<std::uint32_t>(channels[level].as_uint());
    if (config["use_post_quant_conv"].as_bool(false))
        throw std::runtime_error("AutoencoderKL with post_quant_conv is not supported");
    for (std::size_t level = 0; level < 4; ++level)
        if (config["up_block_types"][level].as_string() != "UpDecoderBlock2D")
            throw std::runtime_error("AutoencoderKL decoder block type is not UpDecoderBlock2D");
    return out;
}

inline ModelConfig config_from_qwenimage21_transformer(const json::Value& config) {
    ModelConfig out;
    out.architecture = "qwenimage21-dit";
    out.layer_count = static_cast<std::uint32_t>(config["num_layers"].as_uint(32));
    out.attention_heads =
        static_cast<std::uint32_t>(config["num_attention_heads"].as_uint(32));
    out.attention_kv_heads = out.attention_heads;
    out.attention_head_dim =
        static_cast<std::uint32_t>(config["attention_head_dim"].as_uint(128));
    out.hidden_size = out.attention_heads * out.attention_head_dim;
    out.key_length = out.value_length = out.attention_head_dim;
    if (!out.hidden_size || !out.layer_count)
        throw std::runtime_error("QwenImage21Transformer2DModel config is incomplete");
    out.intermediate_size =
        out.hidden_size * static_cast<std::uint32_t>(config["mlp_ratio"].as_uint(3));
    out.dense_intermediate_size = out.intermediate_size;
    out.rms_norm_epsilon = static_cast<float>(config["eps"].as_double(1e-6));
    // QwenImage21Rope hard-codes theta; the timestep embedding's time_factor
    // is likewise fixed at 1000 in QwenImage21TemporalTimesteps.
    out.rope_freq_base = 10000.0f;
    out.time_scale = 1000.0f;
    out.caption_dim = static_cast<std::uint32_t>(config["context_in_dim"].as_uint(4096));
    out.in_channels = static_cast<std::uint32_t>(config["in_channels"].as_uint(64));
    out.patch_size = static_cast<std::uint32_t>(config["patch_size"].as_uint(1));
    if (out.patch_size != 1)
        throw std::runtime_error("QwenImage21Transformer2DModel with patch_size != 1 "
                                 "is not supported");
    if (config.contains("out_channels") &&
        static_cast<std::uint32_t>(config["out_channels"].as_uint(out.in_channels)) !=
            out.in_channels)
        throw std::runtime_error("QwenImage21Transformer2DModel with out_channels != "
                                 "in_channels is not supported");
    out.causal_condition = config["causal_condition"].as_bool(true);
    const auto& dims = config["axes_dims_rope"];
    if (dims.size() != 3)
        throw std::runtime_error("QwenImage21Transformer2DModel rope must have three axes");
    std::uint32_t total = 0;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        out.rope_sections[axis] = static_cast<std::uint32_t>(dims[axis].as_uint());
        total += out.rope_sections[axis];
    }
    if (total != out.attention_head_dim)
        throw std::runtime_error("QwenImage21Transformer2DModel axes_dims_rope do not "
                                 "sum to attention_head_dim");
    // to_q/to_k/to_v are stacked into one matrix at load, as Z-Image's are.
    out.expert_count = 3;
    return out;
}

inline ModelConfig config_from_qwenimage21_autoencoder(const json::Value& config) {
    ModelConfig out;
    out.architecture = "qwenimage21-vae";
    out.latent_channels = static_cast<std::uint32_t>(config["z_dim"].as_uint(64));
    out.in_channels = static_cast<std::uint32_t>(config["out_channels"].as_uint(4));
    out.vae_layers_per_block =
        static_cast<std::uint32_t>(config["num_res_blocks"].as_uint(2));
    out.vae_spatial_scale =
        static_cast<std::uint32_t>(config["scale_factor_spatial"].as_uint(16));
    out.vae_mid_attention = true;
    if (!config["is_residual"].as_bool(false))
        throw std::runtime_error("AutoencoderKLQwenImage21 without residual up blocks "
                                 "is not supported");
    if (config.contains("patch_size") && config["patch_size"].as_uint(0))
        throw std::runtime_error("AutoencoderKLQwenImage21 with a patch size is not supported");
    if (config["attn_scales"].size() != 0)
        throw std::runtime_error("AutoencoderKLQwenImage21 with attention scales is not supported");
    const std::uint32_t base = static_cast<std::uint32_t>(
        config["decoder_base_dim"].as_uint(config["base_dim"].as_uint(96)));
    out.vae_decoder_base_dim = base;
    // The encoder half is narrower: base_dim (96) against decoder_base_dim (144).
    out.vae_encoder_base_dim = static_cast<std::uint32_t>(config["base_dim"].as_uint(base));
    const auto& multipliers = config["dim_mult"];
    out.vae_level_count = static_cast<std::uint32_t>(multipliers.size());
    if (!out.vae_level_count || out.vae_level_count > 5)
        throw std::runtime_error("AutoencoderKLQwenImage21 must have one to five levels");
    for (std::size_t level = 0; level < out.vae_level_count; ++level)
        out.vae_level_channels[level] =
            base * static_cast<std::uint32_t>(multipliers[level].as_uint());
    // temperal_upsample is temperal_downsample reversed, and indexes the up
    // blocks that actually upsample (every level but the last).
    const auto& downsample = config["temperal_downsample"];
    for (std::size_t level = 0; level + 1 < out.vae_level_count; ++level) {
        const std::size_t source = downsample.size() - 1 - level;
        out.vae_temporal_upsample[level] =
            source < downsample.size() && downsample[source].as_bool(false) ? 1u : 0u;
    }
    const auto& mean = config["latents_mean"];
    const auto& deviation = config["latents_std"];
    if (mean.size() != out.latent_channels || deviation.size() != out.latent_channels)
        throw std::runtime_error("AutoencoderKLQwenImage21 latent statistics do not cover "
                                 "z_dim channels");
    out.latents_mean.reserve(out.latent_channels);
    out.latents_std.reserve(out.latent_channels);
    for (std::uint32_t channel = 0; channel < out.latent_channels; ++channel) {
        out.latents_mean.push_back(static_cast<float>(mean[channel].as_double(0.0)));
        out.latents_std.push_back(static_cast<float>(deviation[channel].as_double(1.0)));
    }
    return out;
}

// Everything the decoder needs comes out of `text_config`; the SSM widths do
// not, because the layer plan reads those off the tensor shapes instead (see
// qwen_forward_rows, which derives channels, value_heads and the conv kernel
// from attn_qkv, ssm_a and ssm_conv1d).
//
// The weights need four fixups on the way in, all of them verified against
// transformers' own modeling_qwen3_5.py rather than inferred from a GGUF:
//
//   * the block, q/k, nextn and final RMS norms are stored as (w - 1) and used
//     as (1 + w); the gated-delta output norm is not (modeling:733 vs :181)
//   * ssm_a is -exp(A_log) (modeling:499)
//   * everything indexed by value head is restacked by
//         perm[i] = (i % key_heads) * (value_heads / key_heads) + i / key_heads
//     because HF groups the value heads under their key head and repeats the
//     query with repeat_interleave (:501), while the kernels here take the key
//     head as `head % key_heads`
//   * the fused qkv is [q, k, v], so only the v section past
//     2 * key_heads * head_dim is restacked -- as are ssm_conv1d's matching
//     channels, attn_gate's head blocks, ssm_alpha/ssm_beta's rows, and
//     ssm_out's input columns
//
// attn_q on the full-attention layers needs no fixup: attn_output_gate packs
// the gate into q_proj, and HF's .view(-1, head_dim * 2).chunk(2, -1) (:668) is
// exactly the [q | gate] per head that qwen_attention_query reads. o_proj there
// takes attention heads rather than value heads, so it stays unpermuted too.
inline ModelConfig config_from_qwen3_5(const json::Value& config) {
    const auto& text =
        config.contains("text_config") ? config["text_config"] : config;
    ModelConfig out;
    out.architecture = "qwen35";
    out.hidden_size = static_cast<std::uint32_t>(text["hidden_size"].as_uint());
    out.layer_count =
        static_cast<std::uint32_t>(text["num_hidden_layers"].as_uint());
    out.attention_heads =
        static_cast<std::uint32_t>(text["num_attention_heads"].as_uint());
    out.attention_kv_heads =
        static_cast<std::uint32_t>(text["num_key_value_heads"].as_uint());
    out.context_length =
        static_cast<std::uint32_t>(text["max_position_embeddings"].as_uint());
    out.vocabulary_size = static_cast<std::uint32_t>(text["vocab_size"].as_uint());
    out.intermediate_size =
        static_cast<std::uint32_t>(text["intermediate_size"].as_uint());
    out.dense_intermediate_size = out.intermediate_size;
    out.rms_norm_epsilon =
        static_cast<float>(text["rms_norm_eps"].as_double(1e-6));
    out.attention_head_dim =
        static_cast<std::uint32_t>(text["head_dim"].as_uint());
    out.key_length = out.attention_head_dim;
    out.value_length = out.attention_head_dim;
    // Two spellings for one field: Qwen3.5 calls it linear_conv_kernel_dim,
    // BailingMoE3 calls it short_conv_kernel_size. Reading only the first
    // left every Ling checkpoint on the fallback -- which is 4, and so
    // happens to be right today, which is exactly why it would go unnoticed
    // on the checkpoint where it is not.
    out.conv_kernel = static_cast<std::uint32_t>(
        text["linear_conv_kernel_dim"].as_uint(
            text["short_conv_kernel_size"].as_uint(4)));
    out.linear_value_heads =
        static_cast<std::uint32_t>(text["linear_num_value_heads"].as_uint());
    out.linear_key_heads =
        static_cast<std::uint32_t>(text["linear_num_key_heads"].as_uint());
    out.linear_head_dim =
        static_cast<std::uint32_t>(text["linear_value_head_dim"].as_uint());

    // rope_theta and the partial factor live under `rope_parameters` on this
    // family rather than at the top level.
    const auto& rope = text.contains("rope_parameters")
        ? text["rope_parameters"] : text;
    out.rope_freq_base = static_cast<float>(rope["rope_theta"].as_double(1.0e7));
    const auto partial = rope["partial_rotary_factor"].as_double(1.0);
    out.rotary_dimension = static_cast<std::uint32_t>(
        static_cast<double>(out.attention_head_dim) * partial);

    // One full-attention layer closes each group of `full_attention_interval`;
    // the rest are gated-delta. True marks the linear layers, matching the
    // convention the bailing path above uses.
    out.full_attention_interval =
        static_cast<std::uint32_t>(text["full_attention_interval"].as_uint(4));
    if (out.full_attention_interval) {
        out.sliding_window_pattern.assign(out.layer_count, 0);
        for (std::uint32_t layer = 0; layer < out.layer_count; ++layer)
            out.sliding_window_pattern[layer] =
                ((layer + 1) % out.full_attention_interval == 0) ? 0 : 1;
    }

    // config.json's eos is <|endoftext|>; the turn actually ends on <|im_end|>,
    // which only generation_config.json names (and lists first). The caller
    // overrides this when that file is present -- see hf_generation_eos.
    if (text.contains("eos_token_id"))
        out.eos_token_id =
            static_cast<std::uint32_t>(text["eos_token_id"].as_uint());
    if (text.contains("bos_token_id"))
        out.bos_token_id =
            static_cast<std::uint32_t>(text["bos_token_id"].as_uint());
    return out;
}

// First entry of generation_config.json's eos_token_id, which is the real
// end-of-turn token where config.json carries end-of-document. Returns false
// when the file says nothing useful, leaving the config value alone.
inline bool hf_generation_eos(const json::Value& generation, std::uint32_t& out) {
    if (!generation.contains("eos_token_id")) return false;
    const auto& eos = generation["eos_token_id"];
    if (eos.kind == json::Kind::Array) {
        if (eos.size() == 0) return false;
        out = static_cast<std::uint32_t>(eos[0].as_uint());
        return true;
    }
    out = static_cast<std::uint32_t>(eos.as_uint());
    return true;
}

inline ModelConfig config_from_json(const json::Value& config) {
    const auto model_type = config["model_type"].as_string();
    const auto architecture = config["architectures"][0].as_string();

    if (is_zimage_transformer(config)) return config_from_zimage_transformer(config);
    if (is_autoencoder_kl(config)) return config_from_autoencoder_kl(config);
    if (is_qwenimage21_transformer(config))
        return config_from_qwenimage21_transformer(config);
    if (is_qwenimage21_autoencoder(config))
        return config_from_qwenimage21_autoencoder(config);
    if (is_qwen3_5(model_type, architecture))
        return config_from_qwen3_5(config);
    // Before is_qwen3: Qwen3-VL's text_config says model_type "qwen3_vl_text",
    // but its decoder needs the vision tower dropped, which translate_qwen3
    // does not do.
    if (is_qwen3_vl(model_type, architecture))
        return config_from_qwen3_vl(config);
    if (is_qwen3(model_type, architecture))
        return config_from_qwen3(config);

    ModelConfig out;
    if (!is_bailing_hybrid(model_type, architecture))
        throw std::runtime_error(
            "unsupported HF architecture \"" +
            (model_type.empty() ? architecture : model_type) + "\"");
    out.architecture = "bailingmoe3";

    out.hidden_size = static_cast<std::uint32_t>(config["hidden_size"].as_uint());
    out.layer_count = static_cast<std::uint32_t>(config["num_hidden_layers"].as_uint());
    out.attention_heads = static_cast<std::uint32_t>(config["num_attention_heads"].as_uint());
    out.attention_kv_heads = static_cast<std::uint32_t>(config["num_key_value_heads"].as_uint());
    out.context_length = static_cast<std::uint32_t>(config["max_position_embeddings"].as_uint());
    out.vocabulary_size = static_cast<std::uint32_t>(config["vocab_size"].as_uint());
    out.rms_norm_epsilon = static_cast<float>(config["rms_norm_eps"].as_double(1e-6));
    out.rope_freq_base = static_cast<float>(config["rope_theta"].as_double());

    // Dense FFN width (layer 0) vs routed expert width. `intermediate_size` is
    // the dense one; the MoE layers use `moe_intermediate_size`.
    out.intermediate_size = static_cast<std::uint32_t>(config["intermediate_size"].as_uint());
    out.dense_intermediate_size = out.intermediate_size;
    out.expert_intermediate_size =
        static_cast<std::uint32_t>(config["moe_intermediate_size"].as_uint());
    out.expert_count = static_cast<std::uint32_t>(config["num_experts"].as_uint());
    out.expert_used_count =
        static_cast<std::uint32_t>(config["num_experts_per_tok"].as_uint());
    out.expert_shared_count =
        static_cast<std::uint32_t>(config["num_shared_experts"].as_uint());
    // The shared expert's width is per-expert; the module is built at
    // shared_intermediate * num_shared (modeling_bailing_moe_v3.py:420-423).
    out.expert_shared_intermediate_size = static_cast<std::uint32_t>(
        config["moe_shared_expert_intermediate_size"].as_uint() *
        (out.expert_shared_count ? out.expert_shared_count : 1));
    out.leading_dense_block_count =
        static_cast<std::uint32_t>(config["first_k_dense_replace"].as_uint());

    // Router: sigmoid scoring (`score_function`/`scoring_func`), normalized
    // over the selected experts, then scaled. Gating func 2 = sigmoid, matching
    // the GGUF llama_expert_gating_func_type encoding.
    const auto score = config["score_function"].as_string(
        config["scoring_func"].as_string("sigmoid"));
    out.expert_gating_func = score == "softmax" ? 1u : 2u;
    out.expert_weights_norm = config["norm_topk_prob"].as_bool(true);
    // Group-limited top-k. `topk_method` is "noaux_tc" on this family; the two
    // counts are what make the router select over groups rather than a flat
    // expert list, so they are not optional decoration.
    out.expert_group_count = static_cast<std::uint32_t>(config["n_group"].as_uint());
    out.expert_group_used = static_cast<std::uint32_t>(config["topk_group"].as_uint());
    out.expert_weights_scale =
        static_cast<float>(config["routed_scaling_factor"].as_double(1.0));

    // MLA. qk_head_dim = qk_nope + qk_rope, and the attention scale is over
    // that total, not over head_dim (modeling:636).
    out.q_lora_rank = static_cast<std::uint32_t>(config["q_lora_rank"].as_uint());
    out.kv_lora_rank = static_cast<std::uint32_t>(config["kv_lora_rank"].as_uint());
    out.key_length = static_cast<std::uint32_t>(config["qk_head_dim"].as_uint());
    out.value_length = static_cast<std::uint32_t>(config["v_head_dim"].as_uint());
    out.rotary_dimension =
        static_cast<std::uint32_t>(config["qk_rope_head_dim"].as_uint());
    out.attention_head_dim =
        static_cast<std::uint32_t>(config["head_dim"].as_uint());

    // The 3:1 cadence. A layer is full attention when it closes a group, or
    // when it sits past the last whole group -- the second clause is dead at
    // 24 layers / group 4 but fires on layer counts that are not a multiple
    // (modeling:1004-1009), so it is carried rather than assumed away.
    const auto group = static_cast<std::uint32_t>(config["layer_group_size"].as_uint(1));
    out.full_attention_interval = group;
    if (group) {
        const std::uint32_t whole = out.layer_count / group * group;
        out.sliding_window_pattern.assign(out.layer_count, 0);
        for (std::uint32_t layer = 0; layer < out.layer_count; ++layer) {
            const bool full = ((layer + 1) % group == 0) || layer >= whole;
            // True marks the *linear* (KDA) layers here: the pattern names the
            // non-full layers, as it does for the sliding-window architectures.
            out.sliding_window_pattern[layer] = full ? 0 : 1;
        }
    }

    // Per-layer SwiGLU clamp. Null on Ling-3.0-tiny but present on the flash
    // checkpoints -- llama.cpp shipped a metadata repair script for GGUFs that
    // omitted it, so the absence here is not evidence it can be dropped.
    const auto& clamp = config["expert_swiglu_limit_list"];
    if (clamp.kind == json::Kind::Array)
        for (std::size_t i = 0; i < clamp.size(); ++i)
            out.swiglu_clamp_exp.push_back(static_cast<float>(clamp[i].as_double()));
    const auto& shared_clamp = config["share_expert_swiglu_limit_list"];
    if (shared_clamp.kind == json::Kind::Array)
        for (std::size_t i = 0; i < shared_clamp.size(); ++i)
            out.swiglu_clamp_shexp.push_back(
                static_cast<float>(shared_clamp[i].as_double()));

    if (config.contains("eos_token_id"))
        out.eos_token_id = static_cast<std::uint32_t>(config["eos_token_id"].as_uint());
    if (config.contains("bos_token_id"))
        out.bos_token_id = static_cast<std::uint32_t>(config["bos_token_id"].as_uint());

    return out;
}

// ---------------------------------------------------------------------------
// name translation
// ---------------------------------------------------------------------------

// Non-layer tensors.
inline const std::map<std::string, std::string>& global_names() {
    static const std::map<std::string, std::string> table = {
        {"model.word_embeddings.weight", "token_embd.weight"},
        {"model.norm.weight", "output_norm.weight"},
        {"lm_head.weight", "output.weight"},
    };
    return table;
}

// Per-layer suffix translation, shared across both layer kinds. KDA tensors
// take the `ssm_*` names the Qwen3-Next gated-delta path already uses here, so
// the two linear-attention implementations share vocabulary; the MLA names
// follow llama.cpp's DeepSeek-2 convention.
//
// NOTE: if these GGUFs are ever to interoperate with llama.cpp's `bailingmoe3`,
// the KDA suffixes must be reconciled with whatever PR #26608 lands on. They
// are an internal convention until then.
inline const std::map<std::string, std::string>& layer_names() {
    static const std::map<std::string, std::string> table = {
        {"input_layernorm.weight", "attn_norm.weight"},
        {"post_attention_layernorm.weight", "ffn_norm.weight"},

        // MLA (full-attention layers)
        {"attention.q_a_proj.weight", "attn_q_a.weight"},
        {"attention.q_a_layernorm.weight", "attn_q_a_norm.weight"},
        {"attention.q_b_proj.weight", "attn_q_b.weight"},
        {"attention.kv_a_proj_with_mqa.weight", "attn_kv_a_mqa.weight"},
        {"attention.kv_a_layernorm.weight", "attn_kv_a_norm.weight"},
        {"attention.kv_b_proj.weight", "attn_kv_b.weight"},
        {"attention.dense.weight", "attn_output.weight"},

        // KDA (linear-attention layers). `attention.q_proj.weight` is NOT here:
        // it is ambiguous by layer kind and translate() resolves it, the same
        // way it resolves g_proj.
        {"attention.k_proj.weight", "ssm_k.weight"},
        {"attention.v_proj.weight", "ssm_v.weight"},
        {"attention.q_conv1d.weight", "ssm_q_conv1d.weight"},
        {"attention.k_conv1d.weight", "ssm_k_conv1d.weight"},
        {"attention.v_conv1d.weight", "ssm_v_conv1d.weight"},
        {"attention.f_proj.weight", "ssm_f.weight"},
        {"attention.b_proj.weight", "ssm_b.weight"},
        {"attention.A_log", "ssm_a"},
        {"attention.dt_bias", "ssm_dt.bias"},
        {"attention.o_norm.weight", "ssm_norm.weight"},
        {"attention.o_proj.weight", "ssm_out.weight"},

        // Feed-forward: dense (layer 0), router, shared expert.
        {"mlp.gate_proj.weight", "ffn_gate.weight"},
        {"mlp.up_proj.weight", "ffn_up.weight"},
        {"mlp.down_proj.weight", "ffn_down.weight"},
        {"mlp.gate.weight", "ffn_gate_inp.weight"},
        {"mlp.gate.expert_bias", "exp_probs_b.bias"},
        {"mlp.shared_experts.gate_proj.weight", "ffn_gate_shexp.weight"},
        {"mlp.shared_experts.up_proj.weight", "ffn_up_shexp.weight"},
        {"mlp.shared_experts.down_proj.weight", "ffn_down_shexp.weight"},
    };
    return table;
}

// The three routed-expert projections, in HF spelling -> GGUF stacked name.
inline const std::map<std::string, std::string>& expert_names() {
    static const std::map<std::string, std::string> table = {
        {"gate_proj.weight", "ffn_gate_exps.weight"},
        {"up_proj.weight", "ffn_up_exps.weight"},
        {"down_proj.weight", "ffn_down_exps.weight"},
    };
    return table;
}

// `attention.g_proj.weight` exists on both layer kinds and means different
// things: the head-wise attention output gate on MLA layers (hidden -> heads),
// the KDA output gate on linear layers (hidden -> heads*head_dim). They must
// not collide, so the caller disambiguates by layer kind.
inline std::string gate_name(bool full_attention) {
    return full_attention ? "attn_gate.weight" : "ssm_g.weight";
}

// Qwen3.5 name tables. Layer tensors sit under
// `model.language_model.layers.N.`, the MTP block under `mtp.`, and the vision
// tower under `model.visual.`.
//
// torch stores a Linear as [out, in] row-major, which is byte-identical to
// GGUF's ne = [in, out]; nothing here needs transposing. The one exception is
// linear_attn.conv1d.weight, [channels, 1, kernel] against the GGUF's
// [kernel, channels] -- same bytes, one singleton dimension to drop.
inline const std::map<std::string, std::string>& qwen3_5_global_names() {
    static const std::map<std::string, std::string> table = {
        {"model.language_model.embed_tokens.weight", "token_embd.weight"},
        {"model.language_model.norm.weight", "output_norm.weight"},
        {"lm_head.weight", "output.weight"},
    };
    return table;
}

inline const std::map<std::string, std::string>& qwen3_5_layer_names() {
    static const std::map<std::string, std::string> table = {
        {"input_layernorm.weight", "attn_norm.weight"},
        {"post_attention_layernorm.weight", "post_attention_norm.weight"},

        // Full-attention layers.
        {"self_attn.q_proj.weight", "attn_q.weight"},
        {"self_attn.k_proj.weight", "attn_k.weight"},
        {"self_attn.v_proj.weight", "attn_v.weight"},
        {"self_attn.o_proj.weight", "attn_output.weight"},
        {"self_attn.q_norm.weight", "attn_q_norm.weight"},
        {"self_attn.k_norm.weight", "attn_k_norm.weight"},

        // Gated-delta layers. in_proj_a/in_proj_b are the per-head alpha and
        // beta projections (hidden -> value_heads); in_proj_z is the output
        // gate, which the GGUF calls attn_gate on these layers.
        {"linear_attn.in_proj_qkv.weight", "attn_qkv.weight"},
        {"linear_attn.in_proj_z.weight", "attn_gate.weight"},
        {"linear_attn.in_proj_a.weight", "ssm_alpha.weight"},
        {"linear_attn.in_proj_b.weight", "ssm_beta.weight"},
        {"linear_attn.out_proj.weight", "ssm_out.weight"},
        {"linear_attn.conv1d.weight", "ssm_conv1d.weight"},
        {"linear_attn.norm.weight", "ssm_norm.weight"},
        {"linear_attn.dt_bias", "ssm_dt.bias"},
        {"linear_attn.A_log", "ssm_a"},

        {"mlp.gate_proj.weight", "ffn_gate.weight"},
        {"mlp.up_proj.weight", "ffn_up.weight"},
        {"mlp.down_proj.weight", "ffn_down.weight"},
    };
    return table;
}

// The MTP block's own tensors, which land on the block past the decoder stack.
inline const std::map<std::string, std::string>& qwen3_5_mtp_names() {
    static const std::map<std::string, std::string> table = {
        {"fc.weight", "nextn.eh_proj.weight"},
        {"pre_fc_norm_embedding.weight", "nextn.enorm.weight"},
        {"pre_fc_norm_hidden.weight", "nextn.hnorm.weight"},
        {"norm.weight", "nextn.shared_head_norm.weight"},
    };
    return table;
}

struct ParsedName {
    bool matched = false;
    // Recognised and deliberately dropped, as against unrecognised: the
    // vision tower is 333 tensors this runtime has no kernels for, and
    // silently ignoring an unmapped name would hide a real gap.
    bool skip = false;
    std::string gguf;       // translated name
    std::uint32_t layer = 0;
    bool is_expert = false;
    std::uint32_t expert = 0;
};

// Peels `<prefix><digits>.` off `name`, yielding the index and the remainder.
inline bool split_indexed(const std::string& name, const std::string& prefix,
                          std::uint32_t& index, std::string& rest) {
    if (name.rfind(prefix, 0) != 0) return false;
    std::size_t cursor = prefix.size();
    if (cursor >= name.size() ||
        !std::isdigit(static_cast<unsigned char>(name[cursor])))
        return false;
    index = 0;
    while (cursor < name.size() &&
           std::isdigit(static_cast<unsigned char>(name[cursor])))
        index = index * 10 + static_cast<std::uint32_t>(name[cursor++] - '0');
    if (cursor >= name.size() || name[cursor] != '.') return false;
    rest = name.substr(cursor + 1);
    return true;
}

// Qwen3.5. The MTP block is emitted as the block just past the decoder stack,
// which is where the runtime looks for it -- a block is recognised as MTP by
// carrying `.nextn.` tensors, so its transformer half takes ordinary attention
// and feed-forward names on that same index.
inline ParsedName translate_qwen3_5(const std::string& name,
                                    const ModelConfig& config) {
    ParsedName parsed;

    // The vision tower and its merger: recognised, not mapped.
    if (name.rfind("model.visual.", 0) == 0) {
        parsed.matched = true;
        parsed.skip = true;
        return parsed;
    }

    const auto& globals = qwen3_5_global_names();
    if (const auto found = globals.find(name); found != globals.end()) {
        parsed.matched = true;
        parsed.gguf = found->second;
        return parsed;
    }

    const std::uint32_t mtp_block = config.layer_count;
    std::uint32_t index = 0;
    std::string rest;

    // mtp.<name> and mtp.layers.<N>.<rest> both land on mtp_block.
    static const std::string kMtp = "mtp.";
    if (name.rfind(kMtp, 0) == 0) {
        const auto tail = name.substr(kMtp.size());
        const auto& mtp = qwen3_5_mtp_names();
        if (const auto found = mtp.find(tail); found != mtp.end()) {
            parsed.matched = true;
            parsed.layer = mtp_block;
            parsed.gguf = "blk." + std::to_string(mtp_block) + "." + found->second;
            return parsed;
        }
        if (split_indexed(tail, "layers.", index, rest)) {
            const auto& layers = qwen3_5_layer_names();
            if (const auto found = layers.find(rest); found != layers.end()) {
                parsed.matched = true;
                parsed.layer = mtp_block;
                parsed.gguf =
                    "blk." + std::to_string(mtp_block) + "." + found->second;
                return parsed;
            }
        }
        return parsed;
    }

    if (!split_indexed(name, "model.language_model.layers.", index, rest))
        return parsed;
    const auto& layers = qwen3_5_layer_names();
    const auto found = layers.find(rest);
    if (found == layers.end()) return parsed;
    parsed.matched = true;
    parsed.layer = index;
    parsed.gguf = "blk." + std::to_string(index) + "." + found->second;
    return parsed;
}

// Qwen3-VL spells its decoder exactly as Qwen3.5 does (no MTP block for that
// path to look for), and its vision tower is kept rather than dropped, under
// the names the mmproj GGUFs give the same tensors -- so the diffusion tower's
// image path reads one vocabulary.
inline ParsedName translate_qwen3_vl(const std::string& name, const ModelConfig& config) {
    static const std::string kVisual = "model.visual.";
    if (name.rfind(kVisual, 0) != 0) return translate_qwen3_5(name, config);
    ParsedName parsed;
    const std::string tail = name.substr(kVisual.size());
    static const std::map<std::string, std::string> globals = {
        {"patch_embed.proj.weight", "v.patch_embd.weight"},
        {"patch_embed.proj.bias", "v.patch_embd.bias"},
        {"pos_embed.weight", "v.position_embd.weight"},
        {"merger.norm.weight", "v.post_ln.weight"},
        {"merger.norm.bias", "v.post_ln.bias"},
        {"merger.linear_fc1.weight", "mm.0.weight"},
        {"merger.linear_fc1.bias", "mm.0.bias"},
        {"merger.linear_fc2.weight", "mm.2.weight"},
        {"merger.linear_fc2.bias", "mm.2.bias"},
    };
    if (const auto found = globals.find(tail); found != globals.end()) {
        parsed.matched = true;
        parsed.gguf = found->second;
        return parsed;
    }
    static const std::map<std::string, std::string> blocks = {
        {"norm1.weight", "ln1.weight"}, {"norm1.bias", "ln1.bias"},
        {"norm2.weight", "ln2.weight"}, {"norm2.bias", "ln2.bias"},
        {"attn.qkv.weight", "attn_qkv.weight"}, {"attn.qkv.bias", "attn_qkv.bias"},
        {"attn.proj.weight", "attn_out.weight"}, {"attn.proj.bias", "attn_out.bias"},
        {"mlp.linear_fc1.weight", "ffn_up.weight"}, {"mlp.linear_fc1.bias", "ffn_up.bias"},
        {"mlp.linear_fc2.weight", "ffn_down.weight"}, {"mlp.linear_fc2.bias", "ffn_down.bias"},
    };
    static const std::map<std::string, std::string> mergers = {
        {"norm.weight", "norm.weight"}, {"norm.bias", "norm.bias"},
        {"linear_fc1.weight", "fc1.weight"}, {"linear_fc1.bias", "fc1.bias"},
        {"linear_fc2.weight", "fc2.weight"}, {"linear_fc2.bias", "fc2.bias"},
    };
    std::uint32_t index = 0;
    std::string rest;
    if (split_indexed(tail, "blocks.", index, rest)) {
        if (const auto found = blocks.find(rest); found != blocks.end()) {
            parsed.matched = true;
            parsed.gguf = "v.blk." + std::to_string(index) + "." + found->second;
        }
        return parsed;
    }
    if (split_indexed(tail, "deepstack_merger_list.", index, rest)) {
        // Kept by list index; the vision config's deepstack_visual_indexes says
        // which ViT block the k-th merger reads, and the tower resolves that.
        if (const auto found = mergers.find(rest); found != mergers.end()) {
            parsed.matched = true;
            parsed.gguf = "v.deepstack_list." + std::to_string(index) + "." + found->second;
        }
        return parsed;
    }
    return parsed;
}

// Plain Qwen3: the same block tensors as a Qwen3.5 full-attention layer under
// `model.layers.` rather than `model.language_model.layers.`, no MTP block, and
// the embedding may double as the head (tie_word_embeddings).
inline ParsedName translate_qwen3(const std::string& name) {
    ParsedName parsed;
    static const std::map<std::string, std::string> globals = {
        {"model.embed_tokens.weight", "token_embd.weight"},
        {"model.norm.weight", "output_norm.weight"},
        {"lm_head.weight", "output.weight"},
    };
    if (const auto found = globals.find(name); found != globals.end()) {
        parsed.matched = true;
        parsed.gguf = found->second;
        return parsed;
    }
    std::uint32_t index = 0;
    std::string rest;
    if (!split_indexed(name, "model.layers.", index, rest)) return parsed;
    const auto& layers = qwen3_5_layer_names();
    const auto found = layers.find(rest);
    if (found == layers.end()) return parsed;
    parsed.matched = true;
    parsed.layer = index;
    parsed.gguf = "blk." + std::to_string(index) + "." + found->second;
    return parsed;
}

// Z-Image DiT. Names pass through as diffusers spells them, with one change:
// each block's `attention.to_q/to_k/to_v` are stacked into a single
// `attention.qkv.weight` of shape [3*dim][dim] (q rows, then k, then v), so the
// projection is one GEMM and lands in the fused layout the attention kernel
// reads. The stack rides build_tensors' expert path with q/k/v as pieces 0/1/2.
inline ParsedName translate_zimage(const std::string& name) {
    ParsedName parsed;
    parsed.matched = true;
    parsed.gguf = name;
    static const char* const pieces[] = {"to_q", "to_k", "to_v"};
    for (std::uint32_t piece = 0; piece < 3; ++piece) {
        const std::string suffix = std::string(".attention.") + pieces[piece] + ".weight";
        if (name.size() > suffix.size() &&
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
            parsed.is_expert = true;
            parsed.expert = piece;
            parsed.gguf = name.substr(0, name.size() - suffix.size()) +
                          ".attention.qkv.weight";
            return parsed;
        }
    }
    return parsed;
}

// Qwen-Image-2.1's DiT. As Z-Image's, `attn.to_q/to_k/to_v` stack into one
// `attn.qkv.weight`; the rest pass through.
inline ParsedName translate_qwenimage21(const std::string& name) {
    ParsedName parsed;
    parsed.matched = true;
    parsed.gguf = name;
    static const char* const pieces[] = {"to_q", "to_k", "to_v"};
    for (std::uint32_t piece = 0; piece < 3; ++piece) {
        const std::string suffix = std::string(".attn.") + pieces[piece] + ".weight";
        if (name.size() > suffix.size() &&
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
            parsed.is_expert = true;
            parsed.expert = piece;
            parsed.gguf = name.substr(0, name.size() - suffix.size()) + ".attn.qkv.weight";
            return parsed;
        }
    }
    return parsed;
}

// AutoencoderKLQwenImage21: both halves (the encoder puts condition images
// into the latent stream), but within them only what a single frame reaches.
// `time_conv` belongs to the temporal resample, which is skipped outright at
// T = 1 (its feature cache is empty on the first chunk), so it is recognised
// and dropped rather than uploaded and never used.
inline ParsedName translate_qwenimage21_autoencoder(const std::string& name) {
    ParsedName parsed;
    parsed.matched = true;
    if (name.find(".time_conv.") != std::string::npos) {
        parsed.skip = true;
        return parsed;
    }
    parsed.gguf = name;
    return parsed;
}

// AutoencoderKL: only the decoder half is executed, so the encoder and the
// quant convs are recognised and dropped; everything else keeps its name.
inline ParsedName translate_autoencoder_kl(const std::string& name) {
    ParsedName parsed;
    parsed.matched = true;
    if (name.rfind("encoder.", 0) == 0 || name.rfind("quant_conv.", 0) == 0) {
        parsed.skip = true;
        return parsed;
    }
    parsed.gguf = name;
    return parsed;
}

// Splits `model.layers.<N>.<rest>` and translates. `full_attention` decides the
// two ambiguous g_proj cases.
inline ParsedName translate(const std::string& name,
                            const ModelConfig& config) {
    if (config.architecture == "qwen35") return translate_qwen3_5(name, config);
    if (config.architecture == "qwen3vl") return translate_qwen3_vl(name, config);
    if (config.architecture == "qwen3") return translate_qwen3(name);
    if (config.architecture == "zimage-dit") return translate_zimage(name);
    if (config.architecture == "autoencoder-kl") return translate_autoencoder_kl(name);
    if (config.architecture == "qwenimage21-dit") return translate_qwenimage21(name);
    if (config.architecture == "qwenimage21-vae")
        return translate_qwenimage21_autoencoder(name);
    const auto& linear_layer = config.sliding_window_pattern;
    ParsedName parsed;
    const auto& globals = global_names();
    if (const auto found = globals.find(name); found != globals.end()) {
        parsed.matched = true;
        parsed.gguf = found->second;
        return parsed;
    }

    static const std::string kPrefix = "model.layers.";
    if (name.rfind(kPrefix, 0) != 0) return parsed;
    std::size_t cursor = kPrefix.size();
    std::uint32_t layer = 0;
    if (cursor >= name.size() || !std::isdigit(static_cast<unsigned char>(name[cursor])))
        return parsed;
    while (cursor < name.size() && std::isdigit(static_cast<unsigned char>(name[cursor])))
        layer = layer * 10 + static_cast<std::uint32_t>(name[cursor++] - '0');
    if (cursor >= name.size() || name[cursor] != '.') return parsed;
    const std::string rest = name.substr(cursor + 1);
    parsed.layer = layer;

    const bool full = layer >= linear_layer.size() || !linear_layer[layer];

    static const std::string kExpert = "mlp.experts.";
    if (rest.rfind(kExpert, 0) == 0) {
        std::size_t at = kExpert.size();
        std::uint32_t expert = 0;
        if (at >= rest.size() || !std::isdigit(static_cast<unsigned char>(rest[at])))
            return parsed;
        while (at < rest.size() && std::isdigit(static_cast<unsigned char>(rest[at])))
            expert = expert * 10 + static_cast<std::uint32_t>(rest[at++] - '0');
        if (at >= rest.size() || rest[at] != '.') return parsed;
        const auto projection = rest.substr(at + 1);
        const auto& experts = expert_names();
        const auto found = experts.find(projection);
        if (found == experts.end()) return parsed;
        parsed.matched = true;
        parsed.is_expert = true;
        parsed.expert = expert;
        parsed.gguf = "blk." + std::to_string(layer) + "." + found->second;
        return parsed;
    }

    if (rest == "attention.g_proj.weight") {
        parsed.matched = true;
        parsed.gguf = "blk." + std::to_string(layer) + "." + gate_name(full);
        return parsed;
    }

    // The other name that means two things by layer kind. `q_proj` is the KDA
    // query on a linear layer; on a full-attention layer it only exists when
    // the checkpoint declares no `q_lora_rank` (Ling 3.0 Flash), in which case
    // it is the un-factored MLA query. Left in the flat table it would map
    // every MLA query onto `ssm_q`, and the layer plan would then report the
    // real query as missing.
    if (rest == "attention.q_proj.weight") {
        parsed.matched = true;
        parsed.gguf = "blk." + std::to_string(layer) + "." +
                      (full ? "attn_q.weight" : "ssm_q.weight");
        return parsed;
    }

    const auto& layers = layer_names();
    const auto found = layers.find(rest);
    if (found == layers.end()) return parsed;
    parsed.matched = true;
    parsed.gguf = "blk." + std::to_string(layer) + "." + found->second;
    return parsed;
}

// ---------------------------------------------------------------------------
// tokenizer.json
// ---------------------------------------------------------------------------

// What the runtime's tokenizer needs, in the same shape the GGUF metadata
// path produces it. GGUF stores vocabulary entries already byte-level encoded
// (the "Ġ" spelling), which is exactly how tokenizer.json spells them too, so
// the strings pass through untouched.
struct Tokenizer {
    std::vector<std::string> vocabulary;   // indexed by token id
    std::vector<std::string> merges;       // "left right", ordered by rank
    std::vector<std::uint32_t> token_types;  // 1 = normal, 3 = control
    std::string pre;                       // pre-tokenizer selector
};

// Maps the HF pre-tokenizer regex onto one of the transcribed pre-tokenizers.
//
// Matching on the pattern text rather than on a model name is deliberate: the
// name is a label a publisher chooses, the regex is what the tokenizer actually
// does. GPT-4o and llama3 differ by exactly one quantifier, and getting it
// wrong mis-splits every multi-digit number without ever failing.
inline std::string pretokenizer_from_regex(const std::string& pattern) {
    if (pattern.empty()) return {};
    // Qwen2 family (Qwen2 through Qwen3.5): the contraction alternation is
    // spelled with apostrophes where the GPT one uses a bracketed [sdmt]. The
    // GGUFs of this family carry "qwen35", and returning the same name is what
    // keeps the two loaders on one splitter rather than two that agree by
    // accident.
    if (pattern.find("(?i:'s|'t|'re|'ve|'m|'ll|'d)") != std::string::npos)
        return "qwen35";
    const bool gpt_family =
        pattern.find("(?i:[sdmt]|ll|ve|re)") != std::string::npos;
    if (!gpt_family) return {};
    return pattern.find("\\p{N}{1,3}") != std::string::npos ? "llama4"
                                                           : "llama-bpe";
}

// Digs the split pattern out of whatever pre_tokenizer shape the file uses:
// either a bare Split or a Sequence whose first entry is one.
inline std::string split_pattern(const json::Value& pre_tokenizer) {
    const auto direct = pre_tokenizer["pattern"]["Regex"].as_string();
    if (!direct.empty()) return direct;
    const auto& sequence = pre_tokenizer["pretokenizers"];
    for (std::size_t i = 0; i < sequence.size(); ++i) {
        const auto pattern = sequence[i]["pattern"]["Regex"].as_string();
        if (!pattern.empty()) return pattern;
    }
    return {};
}

// Pulls the chat template out of a parsed tokenizer_config.json.
//
// Only checkpoints published after the split carry chat_template.jinja; older
// ones keep the template in tokenizer_config.json, under either a bare string
// or the multi-template array shape ([{name, template}, ...]) that predates it.
// A checkpoint with neither renders through the runtime's generic fallback
// markup, which is markup no Bailing turn was trained on, so it is worth
// reading both.
inline std::string chat_template_from_tokenizer_config(
        const json::Value& document) {
    const auto& value = document["chat_template"];
    if (value.kind == json::Kind::String) return value.string;
    if (value.kind != json::Kind::Array) return {};
    std::string first;
    for (std::size_t i = 0; i < value.size(); ++i) {
        const auto text = value[i]["template"].as_string();
        if (text.empty()) continue;
        if (value[i]["name"].as_string() == "default") return text;
        if (first.empty()) first = text;
    }
    return first;
}

inline Tokenizer tokenizer_from_json(const json::Value& document,
                                     std::uint32_t vocabulary_size) {
    Tokenizer out;
    const auto& model = document["model"];
    const auto type = model["type"].as_string();
    if (type != "BPE")
        throw std::runtime_error("unsupported HF tokenizer model \"" + type +
                                 "\" (only byte-level BPE is supported)");

    // The vocabulary is a token -> id map, and the ids are not dense: added
    // tokens sit above the base vocabulary and the embedding table is usually
    // padded past both. Size to the model's own vocabulary_size so the holes
    // are explicit rather than shifting every id after them.
    const auto& vocabulary = model["vocab"];
    std::uint64_t highest = 0;
    for (const auto& [token, id] : vocabulary.object)
        highest = std::max(highest, id.as_uint());
    const auto& added = document["added_tokens"];
    for (std::size_t i = 0; i < added.size(); ++i)
        highest = std::max(highest, added[i]["id"].as_uint());

    // The ids index the tables sized here. The bound is far above any real
    // vocabulary and keeps a damaged file from sizing them.
    constexpr std::uint64_t kHighestToken = (1ull << 24) - 1;
    if (highest > kHighestToken)
        throw std::runtime_error("tokenizer.json has a token id of " +
                                 std::to_string(highest) +
                                 ", which is outside any vocabulary");
    const auto count = std::max<std::uint64_t>(vocabulary_size, highest + 1);
    out.vocabulary.assign(static_cast<std::size_t>(count), std::string());
    out.token_types.assign(static_cast<std::size_t>(count), 1u);

    for (const auto& [token, id] : vocabulary.object)
        out.vocabulary[static_cast<std::size_t>(id.as_uint())] = token;

    for (std::size_t i = 0; i < added.size(); ++i) {
        const auto& entry = added[i];
        const auto id = static_cast<std::size_t>(entry["id"].as_uint());
        out.vocabulary[id] = entry["content"].as_string();
        // Control tokens are split off ahead of BPE; ordinary added tokens are
        // not. `special` is what draws that line.
        if (entry["special"].as_bool()) out.token_types[id] = 3u;
    }

    // Merges are ordered by rank. Older files spell each as one string, newer
    // ones as a two-element array; both mean the same pair.
    const auto& merges = model["merges"];
    out.merges.reserve(merges.size());
    for (std::size_t i = 0; i < merges.size(); ++i) {
        const auto& merge = merges[i];
        if (merge.kind == json::Kind::String) {
            out.merges.push_back(merge.string);
        } else if (merge.kind == json::Kind::Array && merge.size() == 2) {
            out.merges.push_back(merge[0].as_string() + " " + merge[1].as_string());
        } else {
            throw std::runtime_error("unrecognised merge entry in tokenizer.json");
        }
    }

    out.pre = pretokenizer_from_regex(split_pattern(document["pre_tokenizer"]));
    return out;
}

// ---------------------------------------------------------------------------
// assembly
// ---------------------------------------------------------------------------

// One mapped shard: its parsed header plus the base pointer its offsets are
// relative to.
struct Shard {
    safetensors::Header header;
    const std::uint8_t* base = nullptr;
};

// Merges every shard into one descriptor list under GGUF names, stacking the
// Value-head order for the gated-delta layers.
//
// HF groups the value heads by key head -- 48 values over 16 keys is three per
// group, laid out [k0v0, k0v1, k0v2, k1v0, ...]. The kernels here instead take
// the key head as `head % key_heads` (see qwen_delta_recurrent), which wants
// [k0v0, k1v0, ..., k15v0, k0v1, ...]: the transpose of the same table. So GGUF
// index v * key_heads + kh reads HF index kh * group + v.
//
// Everything indexed by value head has to agree on this: ssm_a and ssm_dt.bias
// elementwise, ssm_alpha and ssm_beta by row, and the per-head blocks of
// attn_gate and of attn_qkv's v section. Miss one and the model still runs --
// it just attends with mismatched decay.
inline std::vector<std::uint32_t> value_head_order(const ModelConfig& config) {
    std::vector<std::uint32_t> order;
    const auto values = config.linear_value_heads;
    const auto keys = config.linear_key_heads;
    if (!values || !keys || values % keys) return order;
    const auto group = values / keys;
    order.resize(values);
    for (std::uint32_t index = 0; index < values; ++index)
        order[index] = (index % keys) * group + index / keys;
    return order;
}

// Restates a descriptor so its blocks arrive in `order`: one part per block,
// `lead_bytes` of unpermuted prefix kept in front. No copy and no transpose --
// hf::quantize already gathers a multi-part tensor, which is how a stacked
// expert block is read.
inline void permute_blocks(HfTensor& tensor, const std::uint8_t* base,
                           std::uint64_t offset,
                           const std::vector<std::uint32_t>& order,
                           std::uint64_t lead_bytes,
                           std::uint64_t block_bytes) {
    tensor.parts.clear();
    if (lead_bytes) tensor.parts.push_back({base, offset, lead_bytes});
    for (const auto block : order)
        tensor.parts.push_back(
            {base, offset + lead_bytes + block * block_bytes, block_bytes});
}

// Which fixup, if any, a translated tensor needs. Qwen3.5 stores its block and
// final RMS-norm weights as (w - 1) and its decay as log|A|; the gated-delta
// output norm is stored as-is, which is why this is a per-name decision rather
// than one rule for norms.
inline Adjust adjust_for(const std::string& gguf) {
    const auto ends_with = [&](const char* suffix) {
        const std::string tail(suffix);
        return gguf.size() >= tail.size() &&
               gguf.compare(gguf.size() - tail.size(), tail.size(), tail) == 0;
    };
    if (ends_with(".ssm_a")) return Adjust::negative_exponential;
    if (gguf == "output_norm.weight" || ends_with(".attn_norm.weight") ||
        ends_with(".post_attention_norm.weight") ||
        ends_with(".nextn.enorm.weight") || ends_with(".nextn.hnorm.weight") ||
        ends_with(".nextn.shared_head_norm.weight") ||
        ends_with(".attn_q_norm.weight") || ends_with(".attn_k_norm.weight"))
        return Adjust::add_one;
    return Adjust::none;
}

// routed experts. Shard order does not matter: experts are placed by their
// parsed index, not by the order they are encountered.
// Applies value_head_order to the tensors that carry a value-head dimension.
// The width of a block differs per tensor: a whole row for the per-head
// projections, head_dim rows for the gate, and head_dim rows past the q and k
// sections for the fused qkv.
inline void apply_value_head_order(HfTensor& tensor, const ModelConfig& config,
                                   const std::uint8_t* base,
                                   const safetensors::Entry& entry) {
    const auto order = value_head_order(config);
    if (order.empty()) return;
    const auto ends_with = [&](const char* suffix) {
        const std::string tail(suffix);
        return tensor.name.size() >= tail.size() &&
               tensor.name.compare(tensor.name.size() - tail.size(),
                                   tail.size(), tail) == 0;
    };
    const auto width = safetensors::dtype_bytes(entry.type);
    // GGUF order puts the input extent first, so a single output row is
    // shape[0] values -- and for the 1-D per-head vectors it is one value.
    const std::uint64_t row =
        tensor.shape.size() >= 2 ? tensor.shape[0] * width : width;
    const std::uint64_t head_rows = config.linear_head_dim;
    // Each branch cuts the tensor into blocks by the config's head counts, so
    // the blocks have to cover it exactly.
    const auto covers = [&](std::uint64_t lead, std::uint64_t block) {
        const std::uint64_t size = entry.size;
        if (!block || lead > size || (size - lead) % order.size() ||
            (size - lead) / order.size() != block)
            throw std::runtime_error(
                "tensor " + tensor.name +
                " does not hold the value heads config.json declares");
    };

    if (ends_with(".ssm_a") || ends_with(".ssm_dt.bias") ||
        ends_with(".ssm_alpha.weight") || ends_with(".ssm_beta.weight")) {
        covers(0, row);
        permute_blocks(tensor, base, entry.offset, order, 0, row);
        return;
    }
    if (ends_with(".attn_gate.weight")) {
        covers(0, head_rows * row);
        permute_blocks(tensor, base, entry.offset, order, 0, head_rows * row);
        return;
    }
    if (ends_with(".attn_qkv.weight")) {
        // q and k come first and are keyed by key head, so they stay put; only
        // the v section that follows them is reordered.
        const std::uint64_t lead =
            2ull * config.linear_key_heads * head_rows * row;
        covers(lead, head_rows * row);
        permute_blocks(tensor, base, entry.offset, order, lead, head_rows * row);
        return;
    }
    if (ends_with(".ssm_out.weight")) {
        // out_proj consumes the value-head dimension: dense(3, first, ...)
        // hands it the head-major delta output, so the reorder lands on its
        // input columns rather than on its rows. head_dim values per block,
        // value_heads blocks per row.
        if (tensor.shape.size() != 2 || !head_rows ||
            tensor.shape[0] % order.size() ||
            tensor.shape[0] / order.size() != head_rows)
            throw std::runtime_error(
                "tensor " + tensor.name +
                " does not hold the value heads config.json declares");
        tensor.column_order = order;
        tensor.column_block_elements = head_rows;
        return;
    }
    if (ends_with(".ssm_conv1d.weight")) {
        // The convolution is channel-wise over the fused qkv output, so its
        // channels have to move exactly as that tensor's rows did. Shape here
        // is [kernel, 1, channels], so a channel is `kernel` values wide rather
        // than a row -- getting this one wrong leaves the conv reading a
        // different head's history than the recurrence does.
        const std::uint64_t channel = tensor.shape[0] * width;
        const std::uint64_t lead =
            2ull * config.linear_key_heads * head_rows * channel;
        covers(lead, head_rows * channel);
        permute_blocks(
            tensor, base, entry.offset, order, lead, head_rows * channel);
        return;
    }
}

// torch's grouped Conv1d is [channels, 1, kernel], which reverses to
// [kernel, 1, channels] where the GGUF of the same model carries
// [kernel, channels]. The bytes are identical, but the extra extent is not
// cosmetic: the runtime sizes a layer's convolution state from the first two
// extents of this descriptor, so leaving the 1 in the middle reserves `kernel`
// floats instead of `kernel * channels` and the conv state then overwrites the
// recurrent state that follows it.
inline void drop_conv1d_singleton(HfTensor& tensor) {
    const std::string tail(".ssm_conv1d.weight");
    if (tensor.name.size() < tail.size() ||
        tensor.name.compare(tensor.name.size() - tail.size(), tail.size(), tail))
        return;
    tensor.shape.erase(
        std::remove(tensor.shape.begin(), tensor.shape.end(), std::uint64_t{1}),
        tensor.shape.end());
}

inline std::vector<HfTensor> build_tensors(const std::vector<Shard>& shards,
                                           const ModelConfig& config) {
    std::vector<HfTensor> out;
    // Stacked tensors are assembled out of order, so they are gathered by name
    // first and flushed once every shard has been walked.
    struct Stack {
        std::vector<Part> parts;                 // indexed by expert
        std::vector<std::uint64_t> element_shape;  // per-expert, GGUF order
        std::uint32_t type = 0;
        bool seen = false;
    };
    std::map<std::string, Stack> stacks;

    for (const auto& shard : shards) {
        for (const auto& entry : shard.header.entries) {
            const auto parsed = translate(entry.name, config);
            if (parsed.skip) continue;
            if (!parsed.matched)
                throw std::runtime_error("unmapped HF tensor: " + entry.name);
            // The ViT patch embedding is a 5-D conv over the temporal pair,
            // [E][3][2][p][p]; as a matrix that maps one patch's (frame,
            // channel, y, x) inputs to E it is what the tower multiplies by,
            // so fold the input axes (shapes are in GGUF order, E last).
            std::vector<std::uint64_t> shape = entry.shape;
            if (parsed.gguf == "v.patch_embd.weight" && shape.size() == 5) {
                std::uint64_t inputs = 1;
                for (std::size_t axis = 0; axis + 1 < shape.size(); ++axis) inputs *= shape[axis];
                shape = {inputs, shape.back()};
            }
            // Only now that the tensor is known to be wanted is an
            // undescribable rank an error.
            if (shape.size() > 4)
                throw std::runtime_error(
                    "safetensors rank exceeds the v2 ABI: " + entry.name);

            if (!parsed.is_expert) {
                HfTensor tensor;
                tensor.name = parsed.gguf;
                tensor.shape = shape;
                tensor.type = entry.type;
                tensor.size = entry.size;
                // Kept for consumers that still read `offset` directly; only
                // meaningful because this descriptor is single-part.
                tensor.offset = entry.offset;
                tensor.parts.push_back({shard.base, entry.offset, entry.size});
                if (config.architecture == "qwen35") {
                    tensor.adjust = adjust_for(parsed.gguf);
                    apply_value_head_order(tensor, config, shard.base, entry);
                    drop_conv1d_singleton(tensor);
                }
                out.push_back(std::move(tensor));
                continue;
            }

            if (parsed.expert >= config.expert_count)
                throw std::runtime_error("HF expert index is outside num_experts: " +
                                         entry.name);
            auto& stack = stacks[parsed.gguf];
            if (!stack.seen) {
                stack.parts.assign(config.expert_count, Part{});
                stack.element_shape = entry.shape;
                stack.type = entry.type;
                stack.seen = true;
            } else {
                // Every expert in a stack must agree, or the concatenation is
                // not a tensor.
                if (stack.type != entry.type || stack.element_shape != entry.shape)
                    throw std::runtime_error(
                        "HF experts disagree on shape or dtype: " + entry.name);
            }
            if (stack.parts[parsed.expert].source)
                throw std::runtime_error("duplicate HF expert tensor: " + entry.name);
            stack.parts[parsed.expert] = {shard.base, entry.offset, entry.size};
        }
    }

    for (auto& [name, stack] : stacks) {
        HfTensor tensor;
        tensor.name = name;
        tensor.type = stack.type;
        // GGUF stacks experts as a trailing dimension: [inputs, outputs, experts].
        tensor.shape = stack.element_shape;
        tensor.shape.push_back(config.expert_count);
        tensor.size = 0;
        for (std::uint32_t expert = 0; expert < config.expert_count; ++expert) {
            const auto& part = stack.parts[expert];
            if (!part.source)
                throw std::runtime_error("HF checkpoint is missing expert " +
                                         std::to_string(expert) + " of " + name);
            tensor.size += part.size;
        }
        tensor.parts = std::move(stack.parts);
        // A stacked tensor spans several mappings, so there is no single base
        // its offset could be relative to. Anything reading `offset` without
        // checking `contiguous()` is a bug; leave it zero so that bug is loud.
        tensor.offset = 0;
        out.push_back(std::move(tensor));
    }
    return out;
}

}  // namespace flyweight::v2::hf
