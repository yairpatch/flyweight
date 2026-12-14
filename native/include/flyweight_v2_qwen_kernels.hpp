#pragma once

namespace flyweight::v2 {
inline constexpr char qwen_cuda_source[] = R"FLYWEIGHT_CUDA(

// hipRTC gets the equivalents from flyweight_hip_prelude.hpp instead.
#if !defined(FLYWEIGHT_HIP)
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cub/block/block_radix_sort.cuh>
#endif

// FP4 E2M1 encoding, round to nearest even with saturation: what the
// fp4x2 e2m1 float2 constructor in the toolkit's fp4 header computes. Written
// out here because that header first shipped with CUDA 12.8, and a toolkit
// older than that is still a working toolkit for every other kernel in this
// corpus. Verified bit for bit against the header over a sweep of float
// values, ties, NaN, and infinities. Codes 0..7 are 0, 0.5, 1, 1.5, 2, 3, 4,
// 6; bit 3 is the sign; NaN encodes as +6; x takes the low nibble and y the
// high one.
__device__ __forceinline__ unsigned char fp4_e2m1_encode(float v) {
    const float a = fabsf(v);
    unsigned char code;
    if (a <= 0.25f) code = 0;
    else if (a < 0.75f) code = 1;
    else if (a <= 1.25f) code = 2;
    else if (a < 1.75f) code = 3;
    else if (a <= 2.5f) code = 4;
    else if (a < 3.5f) code = 5;
    else if (a <= 5.0f) code = 6;
    else code = 7;
    if (a != a) return 7;
    return (unsigned char)(code | ((__float_as_uint(v) >> 31) << 3));
}

__device__ __forceinline__ unsigned char fp4x2_e2m1_encode(float x, float y) {
    return (unsigned char)((fp4_e2m1_encode(y) << 4) | fp4_e2m1_encode(x));
}

__device__ __forceinline__ float block_reduce_sum(float value) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    // Sized for the launch rather than a fixed eight warps, so single-block
    // reductions (rms_norm over the whole hidden vector) can use a full 1024
    // threads instead of leaving 3/4 of the SM idle.
    const int warps = (int)((blockDim.x + 31) >> 5);
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    __shared__ float warp_sums[32];
    if (lane == 0) warp_sums[warp] = value;
    __syncthreads();
    value = (int)threadIdx.x < warps ? warp_sums[lane] : 0.0f;
    // Every thread has read warp_sums before anyone can enter the next call
    // and overwrite it. Without this, back-to-back reductions in one block
    // (the *_matmul_rows four-token tile, for one) let a fast warp publish
    // its next partial while warp 0 was still reading the current ones:
    // run-to-run drift in the last bits, seen as greedy-token flips on
    // qwen4exp's IQ3_S per-expert prefill path.
    __syncthreads();
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffff, value, offset);
        }
    }
    return value;
}

extern "C" __global__
void delta_conv_step(
    const float* mixed_qkv,
    const float* weights,
    float* state,
    float* output,
    const int channels,
    const int kernel_size
) {
    // Single-token variant: no cross-token recurrence, so one thread per
    // channel instead of one single-thread block per channel.
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    float* channel_state = state + channel * kernel_size;
    const float* channel_weights = weights + channel * kernel_size;
    for (int index = 0; index + 1 < kernel_size; ++index) {
        channel_state[index] = channel_state[index + 1];
    }
    channel_state[kernel_size - 1] = mixed_qkv[channel];
    float value = 0.0f;
    for (int index = 0; index < kernel_size; ++index) {
        value += channel_state[index] * channel_weights[index];
    }
    output[channel] = value / (1.0f + expf(-value));
}

extern "C" __global__
void delta_conv_sequence(
    const float* mixed_qkv,
    const float* weights,
    float* state,
    float* output,
    const int tokens,
    const int channels,
    const int kernel_size
) {
    const int channel = blockIdx.x;
    if (channel >= channels || threadIdx.x != 0) return;
    float* channel_state = state + channel * kernel_size;
    const float* channel_weights = weights + channel * kernel_size;
    for (int token = 0; token < tokens; ++token) {
        for (int index = 0; index + 1 < kernel_size; ++index) {
            channel_state[index] = channel_state[index + 1];
        }
        channel_state[kernel_size - 1] = mixed_qkv[token * channels + channel];
        float value = 0.0f;
        for (int index = 0; index < kernel_size; ++index) {
            value += channel_state[index] * channel_weights[index];
        }
        output[token * channels + channel] = value / (1.0f + expf(-value));
    }
}

extern "C" __global__
void delta_recurrent_sequence(
    const float* convolved,
    const float* gates,
    const float* beta_logits,
    const float* decay_logits,
    const float* a_log,
    const float* dt_bias,
    const float* norm_weights,
    float* state,
    float* output,
    const int tokens,
    const int key_heads,
    const int value_heads,
    const int key_dim,
    const int value_dim,
    const float epsilon
) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    if (head >= value_heads) return;
    const int key_head = head / (value_heads / key_heads);
    const int total_key_dim = key_heads * key_dim;
    const int conv_width = total_key_dim * 2 + value_heads * value_dim;
    __shared__ float query_inverse_norm;
    __shared__ float key_inverse_norm;
    __shared__ float decay_scale;
    __shared__ float beta;
    __shared__ float core_values[256];
    for (int token = 0; token < tokens; ++token) {
        const float* row = convolved + token * conv_width;
        const int key_offset = key_head * key_dim;
        if (lane == 0) {
            float query_square = 0.0f;
            float key_square = 0.0f;
            for (int index = 0; index < key_dim; ++index) {
                const float query = row[key_offset + index];
                const float key = row[total_key_dim + key_offset + index];
                query_square += query * query;
                key_square += key * key;
            }
            query_inverse_norm = rsqrtf(query_square + 1.0e-6f)
                * rsqrtf((float)key_dim);
            key_inverse_norm = rsqrtf(key_square + 1.0e-6f);
            beta = 1.0f / (1.0f + expf(-beta_logits[token * value_heads + head]));
            const float softplus_input =
                decay_logits[token * value_heads + head] + dt_bias[head];
            const float softplus = softplus_input > 20.0f
                ? softplus_input : log1pf(expf(softplus_input));
            decay_scale = expf(-expf(a_log[head]) * softplus);
        }
        __syncthreads();
        float core = 0.0f;
        if (lane < value_dim) {
            float memory = 0.0f;
            for (int index = 0; index < key_dim; ++index) {
                const float key = row[total_key_dim + key_offset + index]
                    * key_inverse_norm;
                const int state_index =
                    (head * key_dim + index) * value_dim + lane;
                state[state_index] *= decay_scale;
                memory += state[state_index] * key;
            }
            const float value = row[
                total_key_dim * 2 + head * value_dim + lane
            ];
            const float delta = (value - memory) * beta;
            for (int index = 0; index < key_dim; ++index) {
                const float key = row[total_key_dim + key_offset + index]
                    * key_inverse_norm;
                const int state_index =
                    (head * key_dim + index) * value_dim + lane;
                state[state_index] += key * delta;
            }
        }
        __syncthreads();
        if (lane < value_dim) {
            for (int index = 0; index < key_dim; ++index) {
                const float query = row[key_offset + index] * query_inverse_norm;
                core += state[(head * key_dim + index) * value_dim + lane]
                    * query;
            }
        }
        core_values[lane] = lane < value_dim ? core : 0.0f;
        __syncthreads();
        __shared__ float core_inverse_rms;
        if (lane == 0) {
            float core_square = 0.0f;
            for (int index = 0; index < value_dim; ++index) {
                core_square += core_values[index] * core_values[index];
            }
            core_inverse_rms = rsqrtf(core_square / (float)value_dim + epsilon);
        }
        __syncthreads();
        if (lane < value_dim) {
            const int gate_index =
                token * value_heads * value_dim + head * value_dim + lane;
            const float gate = gates[gate_index];
            const float silu_gate = gate / (1.0f + expf(-gate));
            output[gate_index] = core * core_inverse_rms
                * norm_weights[lane] * silu_gate;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ int pack_signed_chars(
    const int first,
    const int second,
    const int third,
    const int fourth
) {
    return (first & 255)
        | ((second & 255) << 8)
        | ((third & 255) << 16)
        | ((fourth & 255) << 24);
}

__device__ __forceinline__ int q4_q8_dot_block(
    const unsigned char* packed,
    const signed char* vector
) {
    int dot = 0;
    #pragma unroll
    for (int group = 0; group < 8; ++group) {
        const unsigned char first = packed[group * 2];
        const unsigned char second = packed[group * 2 + 1];
        const int weights = pack_signed_chars(
            (first & 15) - 8,
            (first >> 4) - 8,
            (second & 15) - 8,
            (second >> 4) - 8
        );
        const int activations = *((const int*)(vector + group * 4));
        dot = __dp4a(weights, activations, dot);
    }
    return dot;
}

extern "C" __global__
void quantize_q8_blocks(
    const float* input,
    signed char* output,
    __half* scales,
    const int elements
) {
    const int lane = threadIdx.x;
    const int index = blockIdx.x * 32 + lane;
    float value = index < elements ? input[index] : 0.0f;
    float maximum = fabsf(value);
    for (int offset = 16; offset > 0; offset >>= 1) {
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
    }
    maximum = __shfl_sync(0xffffffff, maximum, 0);
    const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
    if (lane == 0) scales[blockIdx.x] = __float2half(scale);
    if (index < elements) {
        const int quantized = max(-127, min(127, __float2int_rn(value / scale)));
        output[index] = (signed char)quantized;
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
#define FLYWEIGHT_QUANTIZE_ROWS_THREADS 256
// Same quantization as above, one row per blockIdx.y. Prefill quantizes every
// row of the batch with identical arguments apart from the base pointers, and
// at 64 rows the launches cost more than the work; scale_stride is in halves
// because the host lays the scale rows out on a float-sized stride.
// Eight warps per block, one 32-block each (FLYWEIGHT_QUANTIZE_ROWS_THREADS
// at the runtime's launches; the kernel takes the warp count from blockDim):
// one warp per block put 40k blocks on the card for a 256-row chunk of a
// 5120-wide input, and the scheduling outweighed the work. Same lanes, same
// arithmetic, so the bytes written are identical.
extern "C" __global__
void quantize_q8_blocks_rows(
    const float* input,
    signed char* output,
    __half* scales,
    const int elements,
    const int scale_stride
) {
    const int lane = threadIdx.x & 31;
    /* Warps per block from the launch, so a 32-thread launch (the tests,  */
    /* older callers) and the 256-thread one address the same groups.      */
    const int block32 = blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
    const long long row = blockIdx.y;
    const int index = block32 * 32 + lane;
    const float* row_input = input + row * elements;
    float value = index < elements ? row_input[index] : 0.0f;
    float maximum = fabsf(value);
    for (int offset = 16; offset > 0; offset >>= 1) {
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
    }
    maximum = __shfl_sync(0xffffffff, maximum, 0);
    const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
    // A 256-thread launch is eight warps, so a row narrower than 256 still
    // has warps whose block32 is past the row. scale_stride is only two
    // halves of padding; those stores land on the next row's scales and race
    // with that row's own write.
    if (lane == 0 && index < elements)
        scales[row * scale_stride + block32] = __float2half(scale);
    if (index < elements) {
        const int quantized = max(-127, min(127, __float2int_rn(value / scale)));
        output[row * elements + index] = (signed char)quantized;
    }
}

extern "C" __global__
void q4_q8_batched_matvec(
    const unsigned long long* packed_addresses,
    const unsigned long long* scale_addresses,
    const signed char* vectors,
    const __half* vector_scales,
    float* output,
    const int rows,
    const int columns,
    const int expert_count,
    const int vector_count
) {
    const int row = blockIdx.x;
    const int expert = blockIdx.y;
    if (row >= rows || expert >= expert_count) return;
    const unsigned char* packed =
        (const unsigned char*)packed_addresses[expert];
    const __half* scales = (const __half*)scale_addresses[expert];
    const int blocks_per_row = columns >> 5;
    const int vector_index = vector_count == 1 ? 0 : expert;
    float partial = 0.0f;
    for (int block = threadIdx.x; block < blocks_per_row; block += blockDim.x) {
        const int weight_block = row * blocks_per_row + block;
        const int vector_block = vector_index * blocks_per_row + block;
        const int dot = q4_q8_dot_block(
            packed + weight_block * 16,
            vectors + vector_block * 32
        );
        partial += (float)dot
            * __half2float(scales[weight_block])
            * __half2float(vector_scales[vector_block]);
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[expert * rows + row] = partial;
}

extern "C" __global__
void q4_q8_batched_weighted_matvec(
    const unsigned long long* packed_addresses,
    const unsigned long long* scale_addresses,
    const signed char* vectors,
    const __half* vector_scales,
    const float* routing_weights,
    float* output,
    const int rows,
    const int columns,
    const int expert_count
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int blocks_per_row = columns >> 5;
    float partial = 0.0f;
    for (int expert = 0; expert < expert_count; ++expert) {
        const unsigned char* packed =
            (const unsigned char*)packed_addresses[expert];
        const __half* scales = (const __half*)scale_addresses[expert];
        const int vector_offset = expert * blocks_per_row;
        float expert_partial = 0.0f;
        for (int block = threadIdx.x; block < blocks_per_row; block += blockDim.x) {
            const int weight_block = row * blocks_per_row + block;
            const int vector_block = vector_offset + block;
            const int dot = q4_q8_dot_block(
                packed + weight_block * 16,
                vectors + vector_block * 32
            );
            expert_partial += (float)dot
                * __half2float(scales[weight_block])
                * __half2float(vector_scales[vector_block]);
        }
        partial += routing_weights[expert] * expert_partial;
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

__device__ __forceinline__ float block_reduce_max(float value) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
    }
    __shared__ float warp_maxima[8];
    if (lane == 0) warp_maxima[warp] = value;
    __syncthreads();
    value = threadIdx.x < 8 ? warp_maxima[lane] : -3.402823466e+38F;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
        }
    }
    return value;
}

extern "C" __global__
void rms_norm(
    const float* input,
    const float* weights,
    float* output,
    const int elements,
    const float epsilon,
    const int one_centered
) {
    float partial = 0.0f;
    for (int index = threadIdx.x; index < elements; index += blockDim.x) {
        partial += input[index] * input[index];
    }
    partial = block_reduce_sum(partial);
    __shared__ float inverse_rms;
    if (threadIdx.x == 0) {
        inverse_rms = rsqrtf(partial / (float)elements + epsilon);
    }
    __syncthreads();
    for (int index = threadIdx.x; index < elements; index += blockDim.x) {
        const float weight = one_centered ? 1.0f + weights[index] : weights[index];
        output[index] = input[index] * inverse_rms * weight;
    }
}

// The body of route_topk, shared with route_topk_publish so the two pick the
// same routes by construction. `probabilities` is the kernel's dynamic shared
// memory (experts floats); `scalars` two shared floats; `warp_best` 32 shared
// keys.
__device__ __forceinline__ void route_topk_select(
    const float* logits,
    int* selected,
    float* routing_weights,
    const int experts,
    const int top_k,
    float* probabilities,
    float* scalars,
    unsigned long long* warp_best
) {
    float local_maximum = -3.402823466e+38F;
    for (int index = threadIdx.x; index < experts; index += blockDim.x) {
        local_maximum = fmaxf(local_maximum, logits[index]);
    }
    local_maximum = block_reduce_max(local_maximum);
    float& maximum = scalars[0];
    if (threadIdx.x == 0) maximum = local_maximum;
    __syncthreads();
    float local_sum = 0.0f;
    for (int index = threadIdx.x; index < experts; index += blockDim.x) {
        const float probability = expf(logits[index] - maximum);
        probabilities[index] = probability;
        local_sum += probability;
    }
    local_sum = block_reduce_sum(local_sum);
    float& denominator = scalars[1];
    if (threadIdx.x == 0) denominator = local_sum;
    __syncthreads();
    for (int index = threadIdx.x; index < experts; index += blockDim.x) {
        probabilities[index] /= denominator;
    }
    __syncthreads();
    // Selection is a block-wide argmax per rank. It used to be thread 0
    // scanning all experts top_k times, which at 512 experts x 10 ranks was
    // ~27 us of a single thread, once per routed layer per token. The key
    // packs the probability above the inverted index, so the maximum is the
    // largest probability and, on a tie, the lowest index -- the same pick the
    // serial strict-greater scan made, so the routes are unchanged.
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    for (int rank = 0; rank < top_k; ++rank) {
        unsigned long long best = 0ULL;
        for (int index = threadIdx.x; index < experts; index += blockDim.x) {
            const float probability = probabilities[index];
            if (probability >= 0.0f) {
                const unsigned long long key =
                    ((unsigned long long)__float_as_uint(probability) << 32)
                    | (unsigned long long)(0xffffffffu - (unsigned int)index);
                best = key > best ? key : best;
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            const unsigned long long other =
                __shfl_down_sync(0xffffffff, best, offset);
            best = other > best ? other : best;
        }
        if (lane == 0) warp_best[warp] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int other = 1; other < warps; ++other)
                best = warp_best[other] > best ? warp_best[other] : best;
            int best_index = 0;
            float best_value = -1.0f;
            if (best != 0ULL) {
                best_index = (int)(0xffffffffu - (unsigned int)(best & 0xffffffffULL));
                best_value = __uint_as_float((unsigned int)(best >> 32));
            }
            selected[rank] = best_index;
            routing_weights[rank] = best_value;
            probabilities[best_index] = -1.0f;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float selected_total = 0.0f;
        for (int rank = 0; rank < top_k; ++rank)
            selected_total += routing_weights[rank];
        for (int rank = 0; rank < top_k; ++rank) {
            routing_weights[rank] /= selected_total;
        }
    }
}

extern "C" __global__
void route_topk(
    const float* logits,
    int* selected,
    float* routing_weights,
    const int experts,
    const int top_k
) {
    extern __shared__ float probabilities[];
    __shared__ float scalars[2];
    __shared__ unsigned long long warp_best[32];
    route_topk_select(logits, selected, routing_weights, experts, top_k,
                      probabilities, scalars, warp_best);
}

// route_topk followed by route_publish in one launch: the decode router's
// top-k and the hand-off of its result (ids, and when the CPU runs experts
// the weights and the expert input) to mapped host memory. The input copy
// does not depend on the selection, so it goes first and its stores drain
// over the bus while the block selects. Same selection as route_topk.
extern "C" __global__
void route_topk_publish(
    const float* logits,
    int* selected,
    float* routing_weights,
    const float* input,
    int* host_ids,
    float* host_weights,
    float* host_input,
    const int experts,
    const int top_k,
    const int hidden
) {
    extern __shared__ float probabilities[];
    __shared__ float scalars[2];
    __shared__ unsigned long long warp_best[32];
    if (host_input)
        for (int index = threadIdx.x; index < hidden; index += blockDim.x)
            host_input[index] = input[index];
    route_topk_select(logits, selected, routing_weights, experts, top_k,
                      probabilities, scalars, warp_best);
    if (threadIdx.x == 0)
        for (int rank = 0; rank < top_k; ++rank) {
            host_ids[rank] = selected[rank];
            if (host_weights) host_weights[rank] = routing_weights[rank];
        }
}

__device__ __forceinline__ unsigned long long sampling_sort_key(
    const float value, const int token
) {
    if (isnan(value) || token < 0) return 0;
    // Host sorting treats +0 and -0 as equal, so canonicalize zero before
    // encoding the float into a monotonically ordered unsigned key.
    const unsigned int bits = __float_as_uint(value == 0.0f ? 0.0f : value);
    const unsigned int ordered = (bits & 0x80000000U)
        ? ~bits : (bits ^ 0x80000000U);
    // Descending composite order: higher logit first, then lower token ID.
    return (static_cast<unsigned long long>(ordered) << 32) |
        static_cast<unsigned int>(0x7fffffff - token);
}

__device__ __forceinline__ float sampling_key_value(
    const unsigned long long key
) {
    const unsigned int ordered = static_cast<unsigned int>(key >> 32);
    const unsigned int bits = (ordered & 0x80000000U)
        ? (ordered ^ 0x80000000U) : ~ordered;
    return __uint_as_float(bits);
}

// Sort 1,024 vocabulary logits per block and retain only that block's top-k.
extern "C" __global__
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(void sampling_block_topk_logits(
    const float* logits,
    int* output_indices,
    float* output_values,
    const int count,
    const int top_k
) {
    constexpr int items_per_thread = 4;
    using Sort = cub::BlockRadixSort<
        unsigned long long, 256, items_per_thread, int>;
    __shared__ typename Sort::TempStorage storage;
    unsigned long long keys[items_per_thread];
    int tokens[items_per_thread];
#pragma unroll
    for (int item = 0; item < items_per_thread; ++item) {
        const int token = static_cast<int>(blockIdx.x) * 1024 +
            static_cast<int>(threadIdx.x) * items_per_thread + item;
        tokens[item] = token < count ? token : -1;
        keys[item] = token < count
            ? sampling_sort_key(logits[token], token) : 0;
    }
    Sort(storage).SortDescending(keys, tokens);
#pragma unroll
    for (int item = 0; item < items_per_thread; ++item) {
        const int rank = static_cast<int>(threadIdx.x) * items_per_thread + item;
        if (rank < top_k) {
            const int output = static_cast<int>(blockIdx.x) * top_k + rank;
            output_indices[output] = tokens[item];
            output_values[output] = sampling_key_value(keys[item]);
        }
    }
}

// Merge top-k lists produced by the preceding stage. Repeated launches reduce
// the candidate set geometrically while retaining exact global top-k order.
extern "C" __global__
void sampling_block_topk_pairs(
    const int* input_indices,
    const float* input_values,
    int* output_indices,
    float* output_values,
    const int count,
    const int top_k
) {
    constexpr int items_per_thread = 4;
    using Sort = cub::BlockRadixSort<
        unsigned long long, 256, items_per_thread, int>;
    __shared__ typename Sort::TempStorage storage;
    unsigned long long keys[items_per_thread];
    int tokens[items_per_thread];
#pragma unroll
    for (int item = 0; item < items_per_thread; ++item) {
        const int input = static_cast<int>(blockIdx.x) * 1024 +
            static_cast<int>(threadIdx.x) * items_per_thread + item;
        tokens[item] = input < count ? input_indices[input] : -1;
        keys[item] = input < count
            ? sampling_sort_key(input_values[input], tokens[item]) : 0;
    }
    Sort(storage).SortDescending(keys, tokens);
#pragma unroll
    for (int item = 0; item < items_per_thread; ++item) {
        const int rank = static_cast<int>(threadIdx.x) * items_per_thread + item;
        if (rank < top_k) {
            const int output = static_cast<int>(blockIdx.x) * top_k + rank;
            output_indices[output] = tokens[item];
            output_values[output] = sampling_key_value(keys[item]);
        }
    }
}

// Pointer and scale tables for the grouped expert kernels, straight from the
// router's device output: rank r's gate/up/down rows live at
// base + selected[r] * stride. Lets a fully resident expert set (qwen4exp's
// MTP draft block) run its MoE without the routes ever visiting the host.
extern "C" __global__
void expert_tables_from_routes(
    const int* selected,
    const unsigned long long gate_base, const unsigned long long up_base,
    const unsigned long long down_base, const unsigned long long gate_stride,
    const unsigned long long up_stride, const unsigned long long down_stride,
    unsigned long long* gate_table, unsigned long long* up_table,
    unsigned long long* down_table, float* gate_scales, float* up_scales,
    const int count
) {
    const int rank = threadIdx.x;
    if (rank >= count) return;
    const unsigned long long expert = (unsigned long long)selected[rank];
    gate_table[rank] = gate_base + expert * gate_stride;
    up_table[rank] = up_base + expert * up_stride;
    down_table[rank] = down_base + expert * down_stride;
    gate_scales[rank] = 1.0f;
    up_scales[rank] = 1.0f;
}

// Softmax top-k over `rows` router rows with an optional residency prior: an
// expert whose `resident` flag is set competes with `prior` added to its
// logit (Strata's STRATA_ROUTE_PRIOR), so routing leans toward experts the
// GPU already holds. The weights are always the router's own softmax,
// renormalized over the picked set. With no mask (or prior 0) the picks are
// the plain probabilities' -- route_topk_rows' selection, ties to the lowest
// index -- made block-wide instead of by thread 0 alone. Grid `rows`, 256
// threads, 2*experts floats of dynamic shared memory.
extern "C" __global__
void route_topk_prior_rows(
    const float* logits,
    const unsigned char* resident,
    const float prior,
    int* selected,
    float* routing_weights,
    const int rows,
    const int experts,
    const int top_k
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ float route_shared[];
    float* probabilities = route_shared;
    float* scores = route_shared + experts;
    const float* row_logits = logits + (long long)row * experts;
    float local_maximum = -3.402823466e+38F;
    for (int index = threadIdx.x; index < experts; index += blockDim.x)
        local_maximum = fmaxf(local_maximum, row_logits[index]);
    local_maximum = block_reduce_max(local_maximum);
    __shared__ float maximum;
    if (threadIdx.x == 0) maximum = local_maximum;
    __syncthreads();
    float local_sum = 0.0f;
    for (int index = threadIdx.x; index < experts; index += blockDim.x) {
        const float probability = expf(row_logits[index] - maximum);
        probabilities[index] = probability;
        local_sum += probability;
    }
    local_sum = block_reduce_sum(local_sum);
    __shared__ float denominator;
    if (threadIdx.x == 0) denominator = local_sum;
    __syncthreads();
    const bool biased = resident != nullptr && prior != 0.0f;
    for (int index = threadIdx.x; index < experts; index += blockDim.x) {
        probabilities[index] /= denominator;
        scores[index] = biased
            ? row_logits[index] + (resident[index] ? prior : 0.0f)
            : probabilities[index];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    __shared__ unsigned long long warp_best[32];
    __shared__ int picked[256];
    for (int rank = 0; rank < top_k; ++rank) {
        unsigned long long best = 0ULL;
        for (int index = threadIdx.x; index < experts; index += blockDim.x) {
            const float score = scores[index];
            if (isinf(score) && score < 0.0f) continue;   // already picked
            const unsigned int bits = __float_as_uint(score);
            const unsigned int ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
            const unsigned long long key = ((unsigned long long)ordered << 32)
                | (unsigned long long)(0xffffffffu - (unsigned int)index);
            best = key > best ? key : best;
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            const unsigned long long other = __shfl_down_sync(0xffffffff, best, offset);
            best = other > best ? other : best;
        }
        if (lane == 0) warp_best[warp] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int other = 1; other < warps; ++other)
                best = warp_best[other] > best ? warp_best[other] : best;
            const int index = best != 0ULL
                ? (int)(0xffffffffu - (unsigned int)(best & 0xffffffffULL)) : 0;
            picked[rank] = index;
            scores[index] = __uint_as_float(0xff800000u);   // -inf: taken
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float selected_total = 0.0f;
        for (int rank = 0; rank < top_k; ++rank)
            selected_total += probabilities[picked[rank]];
        for (int rank = 0; rank < top_k; ++rank) {
            selected[row * top_k + rank] = picked[rank];
            routing_weights[row * top_k + rank] =
                probabilities[picked[rank]] / selected_total;
        }
    }
}

extern "C" __global__
void route_topk_rows(
    const float* logits,
    int* selected,
    float* routing_weights,
    const int rows,
    const int experts,
    const int top_k
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ float probabilities[];
    const int logits_offset = row * experts;
    const int output_offset = row * top_k;
    float local_maximum = -3.402823466e+38F;
    for (int index = threadIdx.x; index < experts; index += blockDim.x) {
        local_maximum = fmaxf(local_maximum, logits[logits_offset + index]);
    }
    local_maximum = block_reduce_max(local_maximum);
    __shared__ float maximum;
    if (threadIdx.x == 0) maximum = local_maximum;
    __syncthreads();
    float local_sum = 0.0f;
    for (int index = threadIdx.x; index < experts; index += blockDim.x) {
        const float probability = expf(logits[logits_offset + index] - maximum);
        probabilities[index] = probability;
        local_sum += probability;
    }
    local_sum = block_reduce_sum(local_sum);
    __shared__ float denominator;
    if (threadIdx.x == 0) denominator = local_sum;
    __syncthreads();
    for (int index = threadIdx.x; index < experts; index += blockDim.x) {
        probabilities[index] /= denominator;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float selected_total = 0.0f;
        for (int rank = 0; rank < top_k; ++rank) {
            int best_index = 0;
            float best_value = -1.0f;
            for (int expert = 0; expert < experts; ++expert) {
                if (probabilities[expert] > best_value) {
                    best_value = probabilities[expert];
                    best_index = expert;
                }
            }
            selected[output_offset + rank] = best_index;
            routing_weights[output_offset + rank] = best_value;
            selected_total += best_value;
            probabilities[best_index] = -1.0f;
        }
        for (int rank = 0; rank < top_k; ++rank) {
            routing_weights[output_offset + rank] /= selected_total;
        }
    }
}

extern "C" __global__
void bf16_matvec(
    const unsigned short* weights,
    const float* vector,
    float* output,
    const int rows,
    const int columns
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    float partial = 0.0f;
    // 64-bit: this also serves the LM head, where rows*columns overruns int.
    const long long start = (long long)row * (long long)columns;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const unsigned int bits = ((unsigned int)weights[start + column]) << 16;
        partial += __uint_as_float(bits) * vector[column];
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

// Eight bf16 weights against eight f32 activations, decoded from one 128-bit
// load. A bf16 is the top half of the f32 with the same bits, so the low
// element of each 32-bit word is `word << 16` and the high element is
// `word & 0xffff0000`; no conversion instruction is needed.
__device__ __forceinline__ float bf16_dot8(const uint4 packed, const float* v) {
    const float4 lo = *(const float4*)v;
    const float4 hi = *(const float4*)(v + 4);
    float sum = __uint_as_float(packed.x << 16) * lo.x;
    sum += __uint_as_float(packed.x & 0xffff0000u) * lo.y;
    sum += __uint_as_float(packed.y << 16) * lo.z;
    sum += __uint_as_float(packed.y & 0xffff0000u) * lo.w;
    sum += __uint_as_float(packed.z << 16) * hi.x;
    sum += __uint_as_float(packed.z & 0xffff0000u) * hi.y;
    sum += __uint_as_float(packed.w << 16) * hi.z;
    sum += __uint_as_float(packed.w & 0xffff0000u) * hi.w;
    return sum;
}

// True when a row of `columns` bf16 weights can be walked with 128-bit loads:
// every row start stays 16-byte aligned and the activations line up with it.
__device__ __forceinline__ bool bf16_vectorizable(
    const unsigned short* weights, const float* vector, const int columns
) {
    return (columns & 7) == 0
        && (((unsigned long long)weights) & 15ull) == 0ull
        && (((unsigned long long)vector) & 15ull) == 0ull;
}

extern "C" __global__
void bf16_matvec_warp(
    const unsigned short* weights,
    const float* vector,
    float* output,
    const int rows,
    const int columns
) {
    // One warp per row, eight rows per 256-thread block. Against the
    // block-per-row form above this drops the shared-memory reduction and its
    // two barriers, and the 128-bit loads move 512 B per warp memory
    // instruction where the scalar `unsigned short` read moved 64 B.
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    // 64-bit: this also serves the LM head, where rows*columns overruns int.
    const unsigned short* row_weights =
        weights + (long long)row * (long long)columns;
    float partial = 0.0f;
    if (bf16_vectorizable(row_weights, vector, columns)) {
        const uint4* packed = (const uint4*)row_weights;
        const int steps = columns >> 3;
        for (int step = lane; step < steps; step += 32)
            partial += bf16_dot8(packed[step], vector + step * 8);
    } else {
        for (int column = lane; column < columns; column += 32) {
            const unsigned int bits = ((unsigned int)row_weights[column]) << 16;
            partial += __uint_as_float(bits) * vector[column];
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0) output[row] = partial;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(// bf16_matvec_warp over up to eight token rows at once: each weight load
// serves every row, where the per-token rows kernel re-reads the matrix once
// per token. MTP verify on qwen4exp runs its bf16 hyper-connection
// projections (26 MB a layer) over 2-4 rows. Same per-row dot and warp
// reduction as bf16_matvec_warp. Grid (output_size+7)/8, 256 threads.
extern "C" __global__
void bf16_matvec_rows_warp(
    const unsigned short* weights,
    const float* vectors,
    float* output,
    const int rows,
    const int columns,
    const int tokens
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const unsigned short* row_weights =
        weights + (long long)row * (long long)columns;
    float partial[8] = {};
    if (bf16_vectorizable(row_weights, vectors, columns)) {
        const uint4* packed = (const uint4*)row_weights;
        const int steps = columns >> 3;
        for (int step = lane; step < steps; step += 32) {
            const uint4 value = packed[step];
            #pragma unroll
            for (int token = 0; token < 8; ++token)
                if (token < tokens)
                    partial[token] += bf16_dot8(
                        value, vectors + (long long)token * columns + step * 8);
        }
    } else {
        for (int column = lane; column < columns; column += 32) {
            const float weight =
                __uint_as_float(((unsigned int)row_weights[column]) << 16);
            #pragma unroll
            for (int token = 0; token < 8; ++token)
                if (token < tokens)
                    partial[token] += weight * vectors[(long long)token * columns + column];
        }
    }
    #pragma unroll
    for (int token = 0; token < 8; ++token) {
        if (token >= tokens) break;
        float value = partial[token];
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffff, value, offset);
        if (lane == 0) output[(long long)token * rows + row] = value;
    }
}

// A block per row for a projection with a handful of long rows: qwen4exp's
// hyper-connection inject is 4 rows of 10240, which the warp form ran as one
// block of four warps (~12 us, twice per layer). Same 128-bit loads as
// bf16_matvec_warp, spread over the whole block.
extern "C" __global__
void bf16_matvec_long_rows(
    const unsigned short* weights,
    const float* vector,
    float* output,
    const int rows,
    const int columns
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned short* row_weights =
        weights + (long long)row * (long long)columns;
    float partial = 0.0f;
    if (bf16_vectorizable(row_weights, vector, columns)) {
        const uint4* packed = (const uint4*)row_weights;
        const int steps = columns >> 3;
        for (int step = threadIdx.x; step < steps; step += blockDim.x)
            partial += bf16_dot8(packed[step], vector + step * 8);
    } else {
        for (int column = threadIdx.x; column < columns; column += blockDim.x) {
            const unsigned int bits = ((unsigned int)row_weights[column]) << 16;
            partial += __uint_as_float(bits) * vector[column];
        }
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

// Split-K twin of bf16_matvec_rows_warp for few, long output rows over 2-8
// tokens: qwen4exp's hyper-connection inject (4 x 10240) ran as one block and
// its down mix (320 x 10240) as 40, ~25 us each in MTP verify. grid (rows,
// splits); a block covers `chunk` columns (a multiple of 8) of one row and,
// with more than one split, adds into an output the host zeroed. The host
// only launches it for 16-byte aligned rows with columns % 8 == 0.
extern "C" __global__
void bf16_matvec_rows_split(
    const unsigned short* weights,
    const float* vectors,
    float* output,
    const int rows,
    const int columns,
    const int tokens,
    const int chunk
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int split = (int)blockIdx.y;
    const int begin = (split * chunk) >> 3;
    const int end = min(columns, (split + 1) * chunk) >> 3;
    const uint4* packed = (const uint4*)(weights + (long long)row * (long long)columns);
    float partial[8] = {};
    for (int step = begin + threadIdx.x; step < end; step += blockDim.x) {
        const uint4 value = packed[step];
        #pragma unroll
        for (int token = 0; token < 8; ++token)
            if (token < tokens)
                partial[token] += bf16_dot8(
                    value, vectors + (long long)token * columns + step * 8);
    }
    __shared__ float sums[8][8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int token = 0; token < 8; ++token) {
        float value = partial[token];
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffff, value, offset);
        if (lane == 0) sums[warp][token] = value;
    }
    __syncthreads();
    if ((int)threadIdx.x >= tokens) return;
    float value = 0.0f;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) value += sums[w][threadIdx.x];
    float* target = output + (long long)threadIdx.x * rows + row;
    if ((int)gridDim.y == 1) *target = value;
    else atomicAdd(target, value);
}

// Short-row twin for many rows of a few hundred columns over 2-8 tokens:
// qwen4exp's hyper-connection up mix (10240 x 320) is 40 16-byte steps a row,
// which a warp per row covers in two passes, the second a quarter full. Here
// eight lanes share a row (four rows a warp, 32 a 256-thread block). Same
// alignment contract as bf16_matvec_rows_split.
extern "C" __global__
void bf16_matvec_rows_short(
    const unsigned short* weights,
    const float* vectors,
    float* output,
    const int rows,
    const int columns,
    const int tokens
) {
    const int sub = threadIdx.x & 7;
    const int row = blockIdx.x * (int)(blockDim.x >> 3) + (int)(threadIdx.x >> 3);
    const uint4* packed = (const uint4*)(weights + (long long)min(row, rows - 1) * (long long)columns);
    const int steps = columns >> 3;
    float partial[8] = {};
    for (int step = sub; step < steps; step += 8) {
        const uint4 value = packed[step];
        #pragma unroll
        for (int token = 0; token < 8; ++token)
            if (token < tokens)
                partial[token] += bf16_dot8(
                    value, vectors + (long long)token * columns + step * 8);
    }
    #pragma unroll
    for (int token = 0; token < 8; ++token) {
        if (token >= tokens) break;
        float value = partial[token];
        for (int offset = 4; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffff, value, offset, 8);
        if (sub == 0 && row < rows) output[(long long)token * rows + row] = value;
    }
}

extern "C" __global__
void bf16_matmul(
    const unsigned short* weights,
    const float* vectors,
    float* output,
    const int rows,
    const int columns,
    const int tokens
) {
    const int row = blockIdx.x;
    const int token = blockIdx.y;
    if (row >= rows || token >= tokens) return;
    float partial = 0.0f;
    const int weight_start = row * columns;
    const int vector_start = token * columns;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const unsigned int bits = ((unsigned int)weights[weight_start + column]) << 16;
        partial += __uint_as_float(bits) * vectors[vector_start + column];
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[token * rows + row] = partial;
}

extern "C" __global__
void bf16_matmul_small(
    const unsigned short* weights,
    const float* vectors,
    float* output,
    const int rows,
    const int columns,
    const int tokens
) {
    // Small token batches (speculative verify): read each weight element
    // once and accumulate every token in registers, instead of re-streaming
    // the weight matrix per token like the (rows, tokens)-grid kernel.
    const int row = blockIdx.x;
    if (row >= rows || tokens > 8) return;
    float partial[8];
    for (int token = 0; token < 8; ++token) partial[token] = 0.0f;
    const int weight_start = row * columns;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const unsigned int bits =
            ((unsigned int)weights[weight_start + column]) << 16;
        const float weight = __uint_as_float(bits);
        for (int token = 0; token < tokens; ++token) {
            partial[token] += weight * vectors[token * columns + column];
        }
    }
    for (int token = 0; token < tokens; ++token) {
        const float total = block_reduce_sum(partial[token]);
        if (threadIdx.x == 0) output[token * rows + row] = total;
        __syncthreads();
    }
}

extern "C" __global__
void q4_matmul_small(
    const unsigned char* packed,
    const __half* scales,
    const float* vectors,
    float* output,
    const int rows,
    const int columns,
    const int tokens
) {
    const int row = blockIdx.x;
    if (row >= rows || tokens > 8) return;
    float partial[8];
    for (int token = 0; token < 8; ++token) partial[token] = 0.0f;
    const int weight_start = row * columns;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const int index = weight_start + column;
        const int block = index >> 5;
        const int within_block = index & 31;
        const unsigned char byte = packed[block * 16 + (within_block >> 1)];
        const int nibble = (within_block & 1) ? (byte >> 4) : (byte & 15);
        const float weight = (float)(nibble - 8) * __half2float(scales[block]);
        for (int token = 0; token < tokens; ++token) {
            partial[token] += weight * vectors[token * columns + column];
        }
    }
    for (int token = 0; token < tokens; ++token) {
        const float total = block_reduce_sum(partial[token]);
        if (threadIdx.x == 0) output[token * rows + row] = total;
        __syncthreads();
    }
}

extern "C" __global__
void q4_matmul(
    const unsigned char* packed,
    const __half* scales,
    const float* vectors,
    float* output,
    const int rows,
    const int columns,
    const int tokens
) {
    const int row = blockIdx.x;
    const int token = blockIdx.y;
    if (row >= rows || token >= tokens) return;
    float partial = 0.0f;
    const int weight_start = row * columns;
    const int vector_start = token * columns;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const int index = weight_start + column;
        const int block = index >> 5;
        const int within_block = index & 31;
        const unsigned char byte = packed[block * 16 + (within_block >> 1)];
        const int nibble = (within_block & 1) ? (byte >> 4) : (byte & 15);
        const float weight = (float)(nibble - 8) * __half2float(scales[block]);
        partial += weight * vectors[vector_start + column];
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[token * rows + row] = partial;
}

extern "C" __global__
void rms_norm_rows(
    const float* input,
    const float* weights,
    float* output,
    const int rows,
    const int columns,
    const float epsilon,
    const int one_centered
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int start = row * columns;
    float partial = 0.0f;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const float value = input[start + column];
        partial += value * value;
    }
    partial = block_reduce_sum(partial);
    __shared__ float inverse_rms;
    if (threadIdx.x == 0) {
        inverse_rms = rsqrtf(partial / (float)columns + epsilon);
    }
    __syncthreads();
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const float weight = one_centered ? 1.0f + weights[column] : weights[column];
        output[start + column] = input[start + column] * inverse_rms * weight;
    }
}

extern "C" __global__
void silu_mul(
    const float* gate_up,
    float* output,
    const int elements
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    const float gate = gate_up[index];
    const float exponential = gate >= 0.0f ? expf(-gate) : expf(gate);
    const float sigmoid = gate >= 0.0f
        ? 1.0f / (1.0f + exponential)
        : exponential / (1.0f + exponential);
    output[index] = gate * sigmoid * gate_up[elements + index];
}

extern "C" __global__
void scaled_add(
    float* target,
    const float* source,
    const float scale,
    const int elements
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elements) target[index] += scale * source[index];
}

// A decode layer's routing result straight into mapped host memory: the
// selected ids and, when the CPU runs experts, their weights and the expert
// input. Replaces three copy-engine transfers whose startup dominated the
// route hand-off (~50 us a layer on a WDDM laptop) with stores over the bus.
// The host reads the buffers after an event recorded behind this kernel, so
// kernel completion orders the writes; no flag word is needed. One block.
// The decode CPU-expert hand-back without a copy: the host writes the
// layer's CPU expert output into mapped memory and then stores `target` into
// the mapped `flag`. This kernel, enqueued before the host computes anything,
// waits for that store and adds the output into `out` -- what an upload
// followed by scaled_add(scale 1) did, with the same sum. One block; thread 0
// polls so the bus carries one read at a time. The comparison is wrap-safe.
extern "C" __global__
void qwen_flag_wait_add(
    const unsigned int* flag,
    const unsigned int target,
    const float* values,
    float* out,
    const int count
) {
    if (threadIdx.x == 0) {
        // A volatile load each pass: the loop has a side effect, so it cannot
        // be assumed to terminate and dropped, and every pass reads memory.
        while ((int)(*(volatile const unsigned int*)flag - target) < 0) {
        }
    }
    __syncthreads();
    __threadfence();
    // ld.global.cv: fetched again from host memory, never an L1/L2 copy of
    // an earlier layer's output at the same address.
    for (int index = threadIdx.x; index < count; index += blockDim.x)
#if defined(__CUDA_ARCH__)
        out[index] += __ldcv(values + index);
#else
        out[index] += *(volatile const float*)(values + index);
#endif
}

extern "C" __global__
void route_publish(
    const int* ids,
    const float* weights,
    const float* input,
    int* host_ids,
    float* host_weights,
    float* host_input,
    const int top_k,
    const int hidden
) {
    for (int index = threadIdx.x; index < top_k; index += blockDim.x) {
        host_ids[index] = ids[index];
        if (host_weights) host_weights[index] = weights[index];
    }
    if (host_input)
        for (int index = threadIdx.x; index < hidden; index += blockDim.x)
            host_input[index] = input[index];
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(// The decode doorbell (FLYWEIGHT_DOORBELL=1): the GPU, not the host, splits a
// layer's routes into cache hits and misses. `table` is the layer's row of
// the device residency table (the cache slot holding each expert, -1 when
// none). Hits are compacted in rank order -- the order the host split used,
// so the grouped kernels sum the same terms in the same order -- into the
// pointer tables and `hit_count` the counted Q8 grouped kernels read. The
// routing result and the per-rank decision (slot or -1) go to mapped host
// memory beside the expert input, and `host_seq` is bumped to `target` last,
// so a host thread polling it sees every byte the ring covers. The host then
// computes exactly the ranks this kernel called misses. `role_scales`, when
// set, is the layer's per-expert scales, gate at [expert] and up * down at
// [experts + expert]; each hit's pair goes to hit_gate_scales/hit_up_scales
// beside its pointers, for the scaled grouped kernels (NVFP4). One block.
extern "C" __global__
void qwen_doorbell_publish(
    const int* ids,
    const float* weights,
    const float* input,
    const int* table,
    const unsigned long long cache_base,
    const unsigned long long slot_bytes,
    const unsigned long long up_offset,
    const unsigned long long down_offset,
    unsigned long long* gate_ptrs,
    unsigned long long* up_ptrs,
    unsigned long long* down_ptrs,
    float* hit_weights,
    int* hit_count,
    int* host_ids,
    float* host_weights,
    int* host_slots,
    float* host_input,
    unsigned int* host_seq,
    const unsigned int target,
    const int top_k,
    const int hidden,
    const int experts,
    const float* role_scales,
    float* hit_gate_scales,
    float* hit_up_scales
) {
    if (threadIdx.x == 0) {
        int count = 0;
        for (int rank = 0; rank < top_k; ++rank) {
            const int expert = ids[rank];
            const int slot = expert >= 0 && expert < experts ? table[expert] : -1;
            host_ids[rank] = expert;
            host_weights[rank] = weights[rank];
            host_slots[rank] = slot;
            if (slot < 0) continue;
            const unsigned long long base =
                cache_base + (unsigned long long)slot * slot_bytes;
            gate_ptrs[count] = base;
            up_ptrs[count] = base + up_offset;
            down_ptrs[count] = base + down_offset;
            hit_weights[count] = weights[rank];
            if (role_scales) {
                hit_gate_scales[count] = role_scales[expert];
                hit_up_scales[count] = role_scales[experts + expert];
            }
            ++count;
        }
        *hit_count = count;
    }
    for (int index = threadIdx.x; index < hidden; index += blockDim.x)
        host_input[index] = input[index];
    // Every thread's stores reach host memory before the ring that covers
    // them: fence, then meet, then one thread rings.
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile unsigned int*)host_seq = target;
        __threadfence_system();
    }
}

// Writes (index, value) pairs into the device residency table. The host
// dedupes the pairs, so no two touch one entry and the order does not matter.
extern "C" __global__
void qwen_residency_apply(
    int* table,
    const int* pairs,
    const int count
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) table[pairs[2 * index]] = pairs[2 * index + 1];
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(// Importance-matrix capture: the column-wise sum of squared activations, which
// is what says how much each input channel of a weight matrix actually
// contributes. One thread per column, looping the batch, so the accumulator is
// written once per column and needs no atomics.
extern "C" __global__
void qwen_imatrix_accumulate(
    const float* input,
    float* sums,
    const int width,
    const int rows
) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= width) return;
    float total = 0.0f;
    for (int row = 0; row < rows; ++row) {
        const float value = input[(long long)row * width + column];
        total += value * value;
    }
    sums[column] += total;
}

extern "C" __global__
void qwen_concat_pair(
    const float* left,
    const float* right,
    float* output,
    const int elements
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    output[index] = left[index];
    output[elements + index] = right[index];
}

extern "C" __global__
void qwen_copy_vector(
    const float* input,
    float* output,
    const int elements
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elements) output[index] = input[index];
}

// The argmax of a logits row and its softmax probability: out[0] = index,
// out[1] = the probability's float bits. One block (up to 1024 threads) over
// the whole vocabulary -- the MTP draft head's confidence, read once per
// draft, where the vocabulary pass is small next to the head projection that
// produced it. Ties go to the lower index; NaN is never picked.
extern "C" __global__
void qwen_logits_top_prob(
    const float* logits,
    const int count,
    unsigned int* out
) {
    float best = -3.402823466e+38F;
    int best_index = 0x7fffffff;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const float v = logits[i];
        if (v > best) { best = v; best_index = i; }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffff, best, offset);
        const int other_index = __shfl_down_sync(0xffffffff, best_index, offset);
        if (other > best || (other == best && other_index < best_index)) {
            best = other; best_index = other_index;
        }
    }
    __shared__ float warp_best[32];
    __shared__ int warp_index[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (int)((blockDim.x + 31) >> 5);
    if (lane == 0) { warp_best[warp] = best; warp_index[warp] = best_index; }
    __syncthreads();
    if (warp == 0) {
        best = lane < warps ? warp_best[lane] : -3.402823466e+38F;
        best_index = lane < warps ? warp_index[lane] : 0x7fffffff;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_down_sync(0xffffffff, best, offset);
            const int other_index = __shfl_down_sync(0xffffffff, best_index, offset);
            if (other > best || (other == best && other_index < best_index)) {
                best = other; best_index = other_index;
            }
        }
        if (lane == 0) { warp_best[0] = best; warp_index[0] = best_index; }
    }
    __syncthreads();
    best = warp_best[0];
    best_index = warp_index[0];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const float v = logits[i];
        if (v == v) sum += __expf(v - best);
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) {
        out[0] = (unsigned int)(best_index == 0x7fffffff ? 0 : best_index);
        out[1] = __float_as_uint(sum > 0.0f ? 1.0f / sum : 0.0f);
    }
}

// Expert grouping for the prefill GEMM path: pack the rows routed to one
// expert into a contiguous tile so the batched matmul kernels see an
// ordinary matrix, and fold the result back weighted per route. Rows within
// one launch are distinct tokens (a router picks each expert at most once
// per token), so the scatter needs no atomics.
extern "C" __global__
void qwen_gather_rows(
    const float* source,
    const int* indices,
    float* destination,
    const int width,
    const int count
) {
    const int row = blockIdx.y;
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count || column >= width) return;
    destination[(long long)row * width + column] =
        source[(long long)indices[row] * width + column];
}

extern "C" __global__
void qwen_scatter_add_rows(
    const float* source,
    const int* indices,
    const float* weights,
    float* destination,
    const int width,
    const int count
) {
    const int row = blockIdx.y;
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count || column >= width) return;
    destination[(long long)indices[row] * width + column] +=
        weights[row] * source[(long long)row * width + column];
}

// Fold a slot-major expert result back onto its tokens, token-major.
//
// qwen_scatter_add_rows above is only safe when a launch touches each token
// once, which is true of the streaming path (one expert per launch, and a token
// routes to an expert at most once) and false of a routed MMQ tile, where
// several experts -- and so several of the same token's routes -- land in one
// launch. The corpus has no atomicAdd, so the fix is to own the output row
// instead of contending for it: one block per (token, column chunk), summing
// the token's own routes.
//
// `slot_of_route` maps route -> slot in the aligned layout, or -1 for a route
// this pass does not cover (claimed by the expert cache, pruned, or belonging
// to another tile). `slot_begin` shifts into the tile's window, so the caller
// can hold one tile of rows rather than the whole padded buffer.
extern "C" __global__
void qwen_slot_accumulate_rows(
    const float* slots,
    const int* slot_of_route,
    const float* weights,
    float* destination,
    const int width,
    const int rows,
    const int top_k,
    const int slot_begin,
    const int slot_count
) {
    const int token = blockIdx.y;
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= rows || column >= width) return;
    float total = 0.0f;
    for (int rank = 0; rank < top_k; ++rank) {
        const int route = token * top_k + rank;
        const int slot = slot_of_route[route] - slot_begin;
        if (slot < 0 || slot >= slot_count) continue;
        total += weights[route] * slots[(long long)slot * width + column];
    }
    destination[(long long)token * width + column] += total;
}

extern "C" __global__
void q4_batched_matvec(
    const unsigned long long* packed_addresses,
    const unsigned long long* scale_addresses,
    const float* vector,
    float* output,
    const int rows,
    const int columns,
    const int expert_count
) {
    const int row = blockIdx.x;
    const int expert = blockIdx.y;
    if (row >= rows || expert >= expert_count) return;
    const unsigned char* packed =
        (const unsigned char*)packed_addresses[expert];
    const __half* scales = (const __half*)scale_addresses[expert];
    float partial = 0.0f;
    const int start = row * columns;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const int index = start + column;
        const int block = index >> 5;
        const int within_block = index & 31;
        const unsigned char byte = packed[block * 16 + (within_block >> 1)];
        const int nibble = (within_block & 1) ? (byte >> 4) : (byte & 15);
        const float weight = (float)(nibble - 8) * __half2float(scales[block]);
        partial += weight * vector[column];
    }
    partial = block_reduce_sum(partial);
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(    if (threadIdx.x == 0) output[expert * rows + row] = partial;
}

extern "C" __global__
void q4_selected_batched_matvec(
    const unsigned long long* packed_addresses,
    const unsigned long long* scale_addresses,
    const int* selected_ids,
    const float* vector,
    float* output,
    const int rows,
    const int columns,
    const int selected_count
) {
    const int row = blockIdx.x;
    const int selected = blockIdx.y;
    if (row >= rows || selected >= selected_count) return;
    const int expert = selected_ids[selected];
    const unsigned char* packed =
        (const unsigned char*)packed_addresses[expert];
    const __half* scales = (const __half*)scale_addresses[expert];
    float partial = 0.0f;
    const int start = row * columns;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const int index = start + column;
        const int block = index >> 5;
        const int within_block = index & 31;
        const unsigned char byte = packed[block * 16 + (within_block >> 1)];
        const int nibble = (within_block & 1) ? (byte >> 4) : (byte & 15);
        partial += (float)(nibble - 8)
            * __half2float(scales[block]) * vector[column];
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[selected * rows + row] = partial;
}

extern "C" __global__
void silu_mul_batched(
    const float* gate_up,
    float* output,
    const int intermediate_size,
    const int elements
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    const int expert = index / intermediate_size;
    const int within_expert = index - expert * intermediate_size;
    const int gate_offset = expert * intermediate_size * 2;
    const float gate = gate_up[gate_offset + within_expert];
    const float exponential = gate >= 0.0f ? expf(-gate) : expf(gate);
    const float sigmoid = gate >= 0.0f
        ? 1.0f / (1.0f + exponential)
        : exponential / (1.0f + exponential);
    output[index] = gate * sigmoid
        * gate_up[gate_offset + intermediate_size + within_expert];
}

extern "C" __global__
void q4_silu_batched(
    const unsigned long long* packed_addresses,
    const unsigned long long* scale_addresses,
    const float* vector,
    float* output,
    const int intermediate_size,
    const int columns,
    const int expert_count
) {
    const int intermediate = blockIdx.x;
    const int expert = blockIdx.y;
    if (intermediate >= intermediate_size || expert >= expert_count) return;
    const unsigned char* packed =
        (const unsigned char*)packed_addresses[expert];
    const __half* scales = (const __half*)scale_addresses[expert];
    float gate_partial = 0.0f;
    float up_partial = 0.0f;
    const int gate_row = intermediate;
    const int up_row = intermediate_size + intermediate;
    const int gate_start = gate_row * columns;
    const int up_start = up_row * columns;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const int gate_index = gate_start + column;
        const int gate_block = gate_index >> 5;
        const int gate_within = gate_index & 31;
        const unsigned char gate_byte =
            packed[gate_block * 16 + (gate_within >> 1)];
        const int gate_nibble = (gate_within & 1)
            ? (gate_byte >> 4) : (gate_byte & 15);
        gate_partial += (float)(gate_nibble - 8)
            * __half2float(scales[gate_block]) * vector[column];

        const int up_index = up_start + column;
        const int up_block = up_index >> 5;
        const int up_within = up_index & 31;
        const unsigned char up_byte =
            packed[up_block * 16 + (up_within >> 1)];
        const int up_nibble = (up_within & 1)
            ? (up_byte >> 4) : (up_byte & 15);
        up_partial += (float)(up_nibble - 8)
            * __half2float(scales[up_block]) * vector[column];
    }
    gate_partial = block_reduce_sum(gate_partial);
    up_partial = block_reduce_sum(up_partial);
    if (threadIdx.x == 0) {
        const float exponential = gate_partial >= 0.0f
            ? expf(-gate_partial) : expf(gate_partial);
        const float sigmoid = gate_partial >= 0.0f
            ? 1.0f / (1.0f + exponential)
            : exponential / (1.0f + exponential);
        output[expert * intermediate_size + intermediate] =
            gate_partial * sigmoid * up_partial;
    }
}

extern "C" __global__
void q4_batched_weighted_matvec(
    const unsigned long long* packed_addresses,
    const unsigned long long* scale_addresses,
    const float* vectors,
    const float* routing_weights,
    float* output,
    const int rows,
    const int columns,
    const int expert_count
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    float partial = 0.0f;
    const int start = row * columns;
    for (int expert = 0; expert < expert_count; ++expert) {
        const unsigned char* packed =
            (const unsigned char*)packed_addresses[expert];
        const __half* scales = (const __half*)scale_addresses[expert];
        const float* vector = vectors + expert * columns;
        const float route = routing_weights[expert];
        for (int column = threadIdx.x; column < columns; column += blockDim.x) {
            const int index = start + column;
            const int block = index >> 5;
            const int within_block = index & 31;
            const unsigned char byte = packed[block * 16 + (within_block >> 1)];
            const int nibble = (within_block & 1) ? (byte >> 4) : (byte & 15);
            const float weight =
                (float)(nibble - 8) * __half2float(scales[block]);
            partial += route * weight * vector[column];
        }
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

extern "C" __global__
void q4_selected_weighted_matvec(
    const unsigned long long* packed_addresses,
    const unsigned long long* scale_addresses,
    const int* selected_ids,
    const float* vectors,
    const float* routing_weights,
    float* output,
    const int rows,
    const int columns,
    const int selected_count
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    float partial = 0.0f;
    const int start = row * columns;
    for (int selected = 0; selected < selected_count; ++selected) {
        const int expert = selected_ids[selected];
        const unsigned char* packed =
            (const unsigned char*)packed_addresses[expert];
        const __half* scales = (const __half*)scale_addresses[expert];
        const float* vector = vectors + selected * columns;
        const float route = routing_weights[selected];
        for (int column = threadIdx.x; column < columns; column += blockDim.x) {
            const int index = start + column;
            const int block = index >> 5;
            const int within_block = index & 31;
            const unsigned char byte = packed[block * 16 + (within_block >> 1)];
            const int nibble = (within_block & 1) ? (byte >> 4) : (byte & 15);
            const float weight = (float)(nibble - 8)
                * __half2float(scales[block]);
            partial += route * weight * vector[column];
        }
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

extern "C" __global__
void q4_matvec(
    const unsigned char* packed,
    const __half* scales,
    const float* vector,
    float* output,
    const int rows,
    const int columns
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    float partial = 0.0f;
    const int start = row * columns;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const int index = start + column;
        const int block = index >> 5;
        const int within_block = index & 31;
        const unsigned char byte = packed[block * 16 + (within_block >> 1)];
        const int nibble = (within_block & 1) ? (byte >> 4) : (byte & 15);
        const float weight = (float)(nibble - 8) * __half2float(scales[block]);
        partial += weight * vector[column];
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

extern "C" __global__
void q8_matvec_transposed(
    const unsigned char* packed,
    const float* vector,
    float* output,
    const int input_size,
    const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        // GGML dimension 0 is contiguous: each logical output row contains
        // input_size values even though GGUF reports [input, output].
        const int absolute = row * input_size + input;
        const int block = absolute >> 5;
        const int within = absolute & 31;
        const float scale = __half2float(
            *((const __half*)(packed + block * 34))
        );
        const signed char value = *((const signed char*)(packed + block * 34 + 2 + within));
        partial += ((float)value * scale) * vector[input];
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

// Direct GGML Q4_0 readers used by Gemma 4 QAT checkpoints. Each 32-value
// block is [f16 scale | 16 packed nibbles], with low nibbles for values 0..15
// and high nibbles for 16..31.
__device__ __forceinline__ float ggml_q4_0_load(const unsigned char* packed, long long absolute) {
    const unsigned char* block=packed+(absolute>>5)*18;
    const int within=(int)(absolute&31);
    const unsigned char byte=block[2+(within&15)];
    const int quant=within<16?(byte&15):(byte>>4);
    return (float)(quant-8)*__half2float(*((const __half*)block));
}

extern "C" __global__ void gemma_q4_0_matvec(
    const unsigned char* packed,const float* vector,float* output,
    const int input_size,const int output_size
) {
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,row=blockIdx.x*8+warp;
    if(row>=output_size)return;
    float sum=0.0f;
    for(int input=lane;input<input_size;input+=32)
        sum+=ggml_q4_0_load(packed,(long long)row*input_size+input)*vector[input];
    for(int offset=16;offset;offset>>=1)sum+=__shfl_down_sync(0xffffffff,sum,offset);
    if(lane==0)output[row]=sum;
}

extern "C" __global__ void gemma_q4_0_embedding(
    const unsigned char* packed,float* output,const int token,
    const int hidden,const float scale
) {
    for(int d=blockIdx.x*blockDim.x+threadIdx.x;d<hidden;d+=blockDim.x*gridDim.x)
        output[d]=ggml_q4_0_load(packed,(long long)token*hidden+d)*scale;
}

__device__ __forceinline__ float gemma_gelu(float x) {
    return 0.5f*x*(1.0f+tanhf(0.7978845608028654f*(x+0.044715f*x*x*x)));
}

extern "C" __global__ void gemma_q4_0_geglu(
    const unsigned char* gate,const unsigned char* up,const float* input,float* output,
    const int input_size,const int intermediate
) {
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,row=blockIdx.x*8+warp;
    if(row>=intermediate)return;
    float g=0.0f,u=0.0f;
    for(int i=lane;i<input_size;i+=32){
        const float x=input[i];
        g+=ggml_q4_0_load(gate,(long long)row*input_size+i)*x;
        u+=ggml_q4_0_load(up,(long long)row*input_size+i)*x;
    }
    for(int offset=16;offset;offset>>=1){g+=__shfl_down_sync(0xffffffff,g,offset);u+=__shfl_down_sync(0xffffffff,u,offset);}
    if(lane==0)output[row]=gemma_gelu(g)*u;
}

extern "C" __global__ void gemma_q4_0_grouped_geglu(
    const unsigned long long* gate_up_tables,const float* input,float* output,
    const int input_size,const int intermediate,const int expert_count
) {
    const int expert=blockIdx.y;
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,row=blockIdx.x*8+warp;
    if(expert>=expert_count||row>=intermediate)return;
    const unsigned char* gate_up=(const unsigned char*)gate_up_tables[expert];
    float g=0.0f,u=0.0f;
    for(int i=lane;i<input_size;i+=32){
        const float x=input[i];
        g+=ggml_q4_0_load(gate_up,(long long)row*input_size+i)*x;
        u+=ggml_q4_0_load(gate_up,(long long)(row+intermediate)*input_size+i)*x;
    }
    for(int offset=16;offset;offset>>=1){g+=__shfl_down_sync(0xffffffff,g,offset);u+=__shfl_down_sync(0xffffffff,u,offset);}
    if(lane==0)output[(long long)expert*intermediate+row]=gemma_gelu(g)*u;
}

extern "C" __global__ void gemma_q4_0_grouped_accumulate(
    const unsigned long long* down_tables,const float* activated,float* output,
    const float* routing_weights,const int intermediate,const int hidden,
    const int expert_count
) {
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,row=blockIdx.x*8+warp;
    if(row>=hidden)return;
    float total=0.0f;
    for(int expert=0;expert<expert_count;++expert){
        const unsigned char* down=(const unsigned char*)down_tables[expert];
        const float* vector=activated+(long long)expert*intermediate;
        float sum=0.0f;
        for(int i=lane;i<intermediate;i+=32)
            sum+=ggml_q4_0_load(down,(long long)row*intermediate+i)*vector[i];
        for(int offset=16;offset;offset>>=1)sum+=__shfl_down_sync(0xffffffff,sum,offset);
        if(lane==0)total+=routing_weights[expert]*sum;
    }
    if(lane==0)output[row]+=total;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(// Whole-layer-pinned variants: every expert of the layer is resident in the
// cache at a fixed slot (layer_base + expert * slot_bytes), so the routed
// expert indices never leave the device. `selected` and `routing_weights` are
// route_topk's outputs read in rank order, exactly as the host pointer-table
// path consumed them; the per-expert f32 scale rides at the tail of each
// bundle, and the weight product keeps the host path's multiplication order
// so pinned layers stay bit-identical to the hybrid path they replace.
extern "C" __global__ void gemma_q4_0_pinned_geglu(
    const unsigned long long layer_base,const unsigned long long slot_bytes,
    const int* selected,const float* input,float* output,
    const int input_size,const int intermediate,const int expert_count
) {
    const int rank=blockIdx.y;
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,row=blockIdx.x*8+warp;
    if(rank>=expert_count||row>=intermediate)return;
    const unsigned char* gate_up=(const unsigned char*)(
        layer_base+(unsigned long long)selected[rank]*slot_bytes);
    float g=0.0f,u=0.0f;
    for(int i=lane;i<input_size;i+=32){
        const float x=input[i];
        g+=ggml_q4_0_load(gate_up,(long long)row*input_size+i)*x;
        u+=ggml_q4_0_load(gate_up,(long long)(row+intermediate)*input_size+i)*x;
    }
    for(int offset=16;offset;offset>>=1){g+=__shfl_down_sync(0xffffffff,g,offset);u+=__shfl_down_sync(0xffffffff,u,offset);}
    if(lane==0)output[(long long)rank*intermediate+row]=gemma_gelu(g)*u;
}

extern "C" __global__ void gemma_q4_0_pinned_accumulate(
    const unsigned long long layer_base,const unsigned long long slot_bytes,
    const unsigned long long down_offset,const unsigned long long scale_offset,
    const int* selected,const float* activated,float* output,
    const float* routing_weights,const int intermediate,const int hidden,
    const int expert_count
) {
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,row=blockIdx.x*8+warp;
    if(row>=hidden)return;
    float total=0.0f;
    for(int rank=0;rank<expert_count;++rank){
        const unsigned long long base=
            layer_base+(unsigned long long)selected[rank]*slot_bytes;
        const unsigned char* down=(const unsigned char*)(base+down_offset);
        const float scale=*(const float*)(base+scale_offset);
        const float* vector=activated+(long long)rank*intermediate;
        float sum=0.0f;
        for(int i=lane;i<intermediate;i+=32)
            sum+=ggml_q4_0_load(down,(long long)row*intermediate+i)*vector[i];
        for(int offset=16;offset;offset>>=1)sum+=__shfl_down_sync(0xffffffff,sum,offset);
        if(lane==0)total+=(routing_weights[rank]*scale)*sum;
    }
    if(lane==0)output[row]+=total;
}

extern "C" __global__ void gemma_head_norm_rope(
    const float* projected,const float* weights,float* output,
    const int heads,const int head_dim,const int rotary_dim,const int position,
    const float theta,const float epsilon,const float* freq_factors
) {
    const int head=blockIdx.x;if(head>=heads)return;
    const float* src=projected+head*head_dim;float* dst=output+head*head_dim;
    float sum=0.0f;for(int d=threadIdx.x;d<head_dim;d+=blockDim.x)sum+=src[d]*src[d];
    sum=block_reduce_sum(sum);__shared__ float inv;if(threadIdx.x==0)inv=rsqrtf(sum/head_dim+epsilon);__syncthreads();
    const int half=rotary_dim/2;
    for(int d=threadIdx.x;d<head_dim;d+=blockDim.x){
        float value=src[d]*inv*weights[d];
        if(d<rotary_dim){
            const int pair=d<half?d:d-half;const int other=d<half?d+half:d-half;
            const float other_value=src[other]*inv*weights[other];
            const float factor=freq_factors?freq_factors[pair]:1.0f;
            const float angle=(float)position/(powf(theta,2.0f*pair/rotary_dim)*factor);
            value=d<half?value*cosf(angle)-other_value*sinf(angle):other_value*sinf(angle)+value*cosf(angle);
        }
        dst[d]=value;
    }
}

extern "C" __global__ void gemma_head_rms(
    const float* input,float* output,const int heads,const int head_dim,const float epsilon
) {
    const int head=blockIdx.x;if(head>=heads)return;const float*src=input+head*head_dim;float*dst=output+head*head_dim;
    float sum=0.0f;for(int d=threadIdx.x;d<head_dim;d+=blockDim.x)sum+=src[d]*src[d];
    sum=block_reduce_sum(sum);__shared__ float inv;if(threadIdx.x==0)inv=rsqrtf(sum/head_dim+epsilon);__syncthreads();
    for(int d=threadIdx.x;d<head_dim;d+=blockDim.x)dst[d]=src[d]*inv;
}

extern "C" __global__ void gemma_router_input(
    const float* input,const float* scale,float* output,const int elements,const float epsilon
) {
    float sum=0.0f;for(int i=threadIdx.x;i<elements;i+=blockDim.x)sum+=input[i]*input[i];
    sum=block_reduce_sum(sum);__shared__ float factor;if(threadIdx.x==0)factor=rsqrtf(sum/elements+epsilon)*rsqrtf((float)elements);__syncthreads();
    for(int i=threadIdx.x;i<elements;i+=blockDim.x)output[i]=input[i]*scale[i]*factor;
}

extern "C" __global__ void gemma_scale_vector(float* values,const float* scale,const int elements) {
    const float factor=scale[0];for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<elements;i+=blockDim.x*gridDim.x)values[i]*=factor;
}

// Rows-batched twins of the per-row Gemma kernels above: one launch covers a
// whole prefill chunk (grid.y or grid.x picks the row), with explicit element
// strides because the rows workspace interleaves hidden-wide and scratch-wide
// regions. Each mirrors its single-row original's arithmetic exactly, so a
// chunk stays bit-identical to the one-token path.
extern "C" __global__ void gemma_rms_rows(
    const float* inputs,const float* weights,float* outputs,
    const int columns,const int rows,
    const long long input_stride,const long long output_stride,
    const float epsilon
) {
    const int row=blockIdx.x;if(row>=rows)return;
    const float* input=inputs+row*input_stride;
    float* output=outputs+row*output_stride;
    float sum=0.0f;
    for(int i=threadIdx.x;i<columns;i+=blockDim.x)sum+=input[i]*input[i];
    sum=block_reduce_sum(sum);
    __shared__ float inverse;if(threadIdx.x==0)inverse=rsqrtf(sum/columns+epsilon);__syncthreads();
    for(int i=threadIdx.x;i<columns;i+=blockDim.x)output[i]=input[i]*inverse*weights[i];
}

extern "C" __global__ void gemma_scaled_add_rows(
    float* targets,const float* sources,const int count,const int rows,
    const long long target_stride,const long long source_stride
) {
    const int row=blockIdx.y;if(row>=rows)return;
    float* target=targets+row*target_stride;
    const float* source=sources+row*source_stride;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x)
        target[i]+=source[i];
}

extern "C" __global__ void gemma_q4_0_matvec_rows(
    const unsigned char* packed,const float* vectors,float* outputs,
    const int input_size,const int output_size,const int rows,
    const long long input_stride,const long long output_stride
) {
    const int token=blockIdx.y;if(token>=rows)return;
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,row=blockIdx.x*8+warp;
    if(row>=output_size)return;
    const float* vector=vectors+token*input_stride;
    float sum=0.0f;
    for(int input=lane;input<input_size;input+=32)
        sum+=ggml_q4_0_load(packed,(long long)row*input_size+input)*vector[input];
    for(int offset=16;offset;offset>>=1)sum+=__shfl_down_sync(0xffffffff,sum,offset);
    if(lane==0)outputs[token*output_stride+row]=sum;
}

extern "C" __global__ void gemma_q4_0_geglu_rows(
    const unsigned char* gate,const unsigned char* up,
    const float* inputs,float* outputs,
    const int input_size,const int intermediate,const int rows,
    const long long input_stride,const long long output_stride
) {
    const int token=blockIdx.y;if(token>=rows)return;
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,row=blockIdx.x*8+warp;
    if(row>=intermediate)return;
    const float* input=inputs+token*input_stride;
    float g=0.0f,u=0.0f;
    for(int i=lane;i<input_size;i+=32){
        const float x=input[i];
        g+=ggml_q4_0_load(gate,(long long)row*input_size+i)*x;
        u+=ggml_q4_0_load(up,(long long)row*input_size+i)*x;
    }
    for(int offset=16;offset;offset>>=1){g+=__shfl_down_sync(0xffffffff,g,offset);u+=__shfl_down_sync(0xffffffff,u,offset);}
    if(lane==0)outputs[token*output_stride+row]=gemma_gelu(g)*u;
}

extern "C" __global__ void gemma_head_norm_rope_rows(
    const float* projected,const float* weights,float* outputs,
    const int heads,const int head_dim,const int rotary_dim,
    const int base_position,const float theta,const float epsilon,
    const float* freq_factors,const int rows,
    const long long input_stride,const long long output_stride
) {
    const int token=blockIdx.y;if(token>=rows)return;
    const int head=blockIdx.x;if(head>=heads)return;
    const int position=base_position+token;
    const float* src=projected+token*input_stride+head*head_dim;
    float* dst=outputs+token*output_stride+head*head_dim;
    float sum=0.0f;for(int d=threadIdx.x;d<head_dim;d+=blockDim.x)sum+=src[d]*src[d];
    sum=block_reduce_sum(sum);__shared__ float inv;if(threadIdx.x==0)inv=rsqrtf(sum/head_dim+epsilon);__syncthreads();
    const int half=rotary_dim/2;
    for(int d=threadIdx.x;d<head_dim;d+=blockDim.x){
        float value=src[d]*inv*weights[d];
        if(d<rotary_dim){
            const int pair=d<half?d:d-half;const int other=d<half?d+half:d-half;
            const float other_value=src[other]*inv*weights[other];
            const float factor=freq_factors?freq_factors[pair]:1.0f;
            const float angle=(float)position/(powf(theta,2.0f*pair/rotary_dim)*factor);
            value=d<half?value*cosf(angle)-other_value*sinf(angle):other_value*sinf(angle)+value*cosf(angle);
        }
        dst[d]=value;
    }
}

extern "C" __global__ void gemma_head_rms_rows(
    const float* inputs,float* outputs,const int heads,const int head_dim,
    const float epsilon,const int rows,
    const long long input_stride,const long long output_stride
) {
    const int token=blockIdx.y;if(token>=rows)return;
    const int head=blockIdx.x;if(head>=heads)return;
    const float* src=inputs+token*input_stride+head*head_dim;
    float* dst=outputs+token*output_stride+head*head_dim;
    float sum=0.0f;for(int d=threadIdx.x;d<head_dim;d+=blockDim.x)sum+=src[d]*src[d];
    sum=block_reduce_sum(sum);__shared__ float inv;if(threadIdx.x==0)inv=rsqrtf(sum/head_dim+epsilon);__syncthreads();
    for(int d=threadIdx.x;d<head_dim;d+=blockDim.x)dst[d]=src[d]*inv;
}

extern "C" __global__ void gemma_router_input_rows(
    const float* inputs,const float* scale,float* outputs,
    const int elements,const float epsilon,const int rows,
    const long long input_stride,const long long output_stride
) {
    const int row=blockIdx.x;if(row>=rows)return;
    const float* input=inputs+row*input_stride;
    float* output=outputs+row*output_stride;
    float sum=0.0f;for(int i=threadIdx.x;i<elements;i+=blockDim.x)sum+=input[i]*input[i];
    sum=block_reduce_sum(sum);__shared__ float factor;if(threadIdx.x==0)factor=rsqrtf(sum/elements+epsilon)*rsqrtf((float)elements);__syncthreads();
    for(int i=threadIdx.x;i<elements;i+=blockDim.x)output[i]=input[i]*scale[i]*factor;
}

extern "C" __global__ void gemma_f32_matvec_rows(
    const float* matrix,const float* vectors,float* outputs,
    const int input_size,const int output_size,const int rows,
    const long long input_stride,const long long output_stride
) {
    const int token=blockIdx.y;if(token>=rows)return;
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,row=blockIdx.x*8+warp;
    if(row>=output_size)return;
    const float* vector=vectors+token*input_stride;
    const float* row_matrix=matrix+(long long)row*(long long)input_size;
    // Mirrors qwen_f32_matvec_warp's float4 fast path, including its exact
    // accumulation order, so a chunked router matvec matches the one-token
    // launch bit for bit.
    float partial=0.0f;
    if((input_size&3)==0
       &&(((unsigned long long)row_matrix)&15ull)==0ull
       &&(((unsigned long long)vector)&15ull)==0ull){
        const int steps=input_size>>2;
        for(int step=lane;step<steps;step+=32){
            const float4 w=((const float4*)row_matrix)[step];
            const float4 v=((const float4*)vector)[step];
            partial+=w.x*v.x+w.y*v.y+w.z*v.z+w.w*v.w;
        }
    }else{
        for(int column=lane;column<input_size;column+=32)
            partial+=row_matrix[column]*vector[column];
    }
    for(int offset=16;offset>0;offset>>=1)
        partial+=__shfl_down_sync(0xffffffff,partial,offset);
    if(lane==0)outputs[token*output_stride+row]=partial;
}

extern "C" __global__ void gemma_scale_vector_rows(
    float* values,const float* scale,const int elements,const int rows,
    const long long stride
) {
    const int row=blockIdx.y;if(row>=rows)return;
    float* target=values+row*stride;
    const float factor=scale[0];
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<elements;i+=blockDim.x*gridDim.x)
        target[i]*=factor;
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Batched-GEMM prefill for the Gemma dense projections. Activations quantize
// once per distinct input into a tight [row * elements] int8 layout (same
// max/127 half-scale convention as quantize_q8_blocks_rows, plus an input
// stride because the rows workspace interleaves widths), and the DP4A tile
// kernel reads each decoded weight block once for eight tokens instead of
// re-reading the whole matrix per row the way the matvec twins do.
extern "C" __global__ void gemma_quantize_q8_rows(
    const float* input,const long long input_stride,
    signed char* output,__half* scales,const int elements,const int rows
) {
    const int lane=threadIdx.x;
    const long long row=blockIdx.y;
    if(row>=rows)return;
    const int index=blockIdx.x*32+lane;
    const float* row_input=input+row*input_stride;
    float value=index<elements?row_input[index]:0.0f;
    float maximum=fabsf(value);
    for(int offset=16;offset>0;offset>>=1)
        maximum=fmaxf(maximum,__shfl_down_sync(0xffffffff,maximum,offset));
    maximum=__shfl_sync(0xffffffff,maximum,0);
    const float scale=maximum>0.0f?maximum/127.0f:1.0f;
    if(lane==0)scales[row*(elements/32)+blockIdx.x]=__float2half(scale);
    if(index<elements){
        const int quantized=max(-127,min(127,__float2int_rn(value/scale)));
        output[row*elements+index]=(signed char)quantized;
    }
}

extern "C" __global__ void gemma_q4_0_q8_mmq_rows(
    const unsigned char* packed,const signed char* vectors,
    const __half* vector_scales,float* outputs,
    const int input_size,const int output_size,const int rows,
    const long long output_stride
) {
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    const int output_base=blockIdx.x*32;
    const int token_base=blockIdx.y*8;
    if(output_base>=output_size||token_base>=rows)return;
    __shared__ int w_vals[32][8];
    __shared__ float w_scale[32];
    __shared__ int a_vals[8][8];
    __shared__ float a_scale[8];
    const int kblocks=input_size/32;
    float total=0.0f;
    for(int block=0;block<kblocks;++block){
        __syncthreads();
        {
            // 256 threads stage 32 weight rows x 8 ints: thread (r, i) decodes
            // int i of row r. Values 0..15 are the low nibbles of the 16
            // payload bytes, 16..31 the high, so ints 0..3 mask and 4..7
            // shift the same four packed words.
            const int r=threadIdx.x>>3,i=threadIdx.x&7;
            const int source_row=min(output_base+r,output_size-1);
            const unsigned char* base=packed+
                ((long long)source_row*kblocks+block)*18;
            int word;
            memcpy(&word,base+2+(i&3)*4,4);
            const int nibbles=(i<4?word:(word>>4))&0x0f0f0f0f;
            w_vals[r][i]=__vsub4(nibbles,0x08080808);
            if(i==0)w_scale[r]=__half2float(*((const __half*)base));
        }
        if(threadIdx.x<64){
            const int t=threadIdx.x>>3,i=threadIdx.x&7;
            const int source_token=min(token_base+t,rows-1);
            const signed char* values=vectors+
                (long long)source_token*input_size+block*32;
            int word;
            memcpy(&word,values+i*4,4);
            a_vals[t][i]=word;
            if(i==0)a_scale[t]=__half2float(
                vector_scales[(long long)source_token*kblocks+block]);
        }
        __syncthreads();
        int dot=0;
        #pragma unroll
        for(int i=0;i<8;++i)dot=__dp4a(w_vals[lane][i],a_vals[warp][i],dot);
        total+=w_scale[lane]*a_scale[warp]*(float)dot;
    }
    const int output_row=output_base+lane;
    const int token=token_base+warp;
    if(output_row<output_size&&token<rows)
        outputs[(long long)token*output_stride+output_row]=total;
}

// The fused chunk-attention template caps at head_dim 256 (q and acc live in
// registers), but Gemma 4's five global layers run head_dim 512 -- and they
// are exactly the layers whose per-row scores/values passes scale with the
// full context (measured 23.6 ms/token of a 24.6 ms total at 13k). Same
// online-softmax, two query rows per warp instead of four so the register
// budget stays near 100.
extern "C" __global__ void gemma_kv_prefill_wide_f16(
    const float* queries,const __half* keys,const __half* values,
    float* output,const int heads,const int kv_heads,
    const int head_dim,const int base_position,const int rows,
    const int capacity,const float scale
) {
    const int head=blockIdx.x;if(head>=heads)return;
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,warps=blockDim.x>>5;
    const int tile=(blockIdx.y*warps+warp)*2;
    if(tile>=rows)return;
    const int kv_head=head/(heads/kv_heads);
    const int dims=head_dim/32;
    const int count=min(2,rows-tile);
    float q[2][16],acc[2][16],m[2],l[2];
    for(int i=0;i<2;++i){
        m[i]=-3.402823466e+38F;l[i]=0.0f;
        for(int d=0;d<16;++d){
            acc[i][d]=0.0f;
            q[i][d]=(i<count&&d<dims)
                ?queries[(long long)(tile+i)*heads*head_dim
                         +head*head_dim+lane+32*d]
                :0.0f;
        }
    }
    const int last=base_position+tile+count-1;
    for(int position=0;position<=last;++position){
        float k[16],v[16];
        const __half* key_row=keys+((long long)kv_head*capacity+position)*head_dim;
        const __half* value_row=values+((long long)kv_head*capacity+position)*head_dim;
        for(int d=0;d<16;++d){
            k[d]=d<dims?__half2float(key_row[lane+32*d]):0.0f;
            v[d]=d<dims?__half2float(value_row[lane+32*d]):0.0f;
        }
        for(int i=0;i<count;++i){
            if(position>base_position+tile+i)continue;
            float partial=0.0f;
            for(int d=0;d<16;++d)partial+=q[i][d]*k[d];
            for(int offset=16;offset>0;offset>>=1)
                partial+=__shfl_xor_sync(0xffffffff,partial,offset);
            const float score=partial*scale;
            const float peak=fmaxf(m[i],score);
            const float rescale=expf(m[i]-peak);
            const float weight=expf(score-peak);
            l[i]=l[i]*rescale+weight;
            for(int d=0;d<16;++d)acc[i][d]=acc[i][d]*rescale+weight*v[d];
            m[i]=peak;
        }
    }
    for(int i=0;i<count;++i){
        const float inverse=1.0f/l[i];
        for(int d=0;d<dims;++d)
            output[(long long)(tile+i)*heads*head_dim+head*head_dim+lane+32*d]
                =acc[i][d]*inverse;
    }
}

extern "C" __global__ void gemma_geglu_combine_rows(
    const float* gates,const float* ups,float* outputs,
    const int intermediate,const int rows,
    const long long gate_stride,const long long up_stride,
    const long long output_stride
) {
    const int row=blockIdx.y;if(row>=rows)return;
    const float* gate=gates+row*gate_stride;
    const float* up=ups+row*up_stride;
    float* output=outputs+row*output_stride;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<intermediate;i+=blockDim.x*gridDim.x)
        output[i]=gemma_gelu(gate[i])*up[i];
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
extern "C" __global__ void gemma_q4_0_lm_argmax(
    const unsigned char* packed,const float* input,unsigned long long* winner,
    const int hidden,const int vocabulary
) {
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,token=blockIdx.x*8+warp;
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(    if(token>=vocabulary)return;float sum=0.0f;
    for(int i=lane;i<hidden;i+=32)sum+=ggml_q4_0_load(packed,(long long)token*hidden+i)*input[i];
    for(int offset=16;offset;offset>>=1)sum+=__shfl_down_sync(0xffffffff,sum,offset);
    if(lane==0){const unsigned int ordered=__float_as_uint(sum)^(sum>=0.0f?0x80000000u:0xffffffffu);const unsigned long long candidate=((unsigned long long)ordered<<32)|(0xffffffffu-(unsigned int)token);atomicMax(winner,candidate);}
}

extern "C" __global__
void q8_matvec_transposed_warp(
    const unsigned char* packed,
    const float* vector,
    float* output,
    const int input_size,
    const int output_size
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = lane; input < input_size; input += 32) {
        const int absolute = row * input_size + input;
        const int block = absolute >> 5;
        const int within = absolute & 31;
        const float scale = __half2float(
            *((const __half*)(packed + block * 34))
        );
        const signed char value = *((const signed char*)(
            packed + block * 34 + 2 + within
        ));
        partial += ((float)value * scale) * vector[input];
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0) output[row] = partial;
}

// Two decode-shaped rows share each Q8 weight load.  MTP verification almost
// always uses two candidates; launching the single-row kernel twice otherwise
// doubles the dominant dense-weight traffic without gaining GEMM occupancy.
extern "C" __global__
void q8_matvec_transposed_pair(
    const unsigned char* packed,
    const float* vectors,
    float* outputs,
    const int input_size,
    const int output_size
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= output_size) return;
    float first = 0.0f;
    float second = 0.0f;
    for (int input = lane; input < input_size; input += 32) {
        const int absolute = row * input_size + input;
        const int block = absolute >> 5;
        const int within = absolute & 31;
        const float weight = (float)(*((const signed char*)(
            packed + block * 34 + 2 + within))) * __half2float(
                *((const __half*)(packed + block * 34)));
        first += weight * vectors[input];
        second += weight * vectors[input_size + input];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        first += __shfl_down_sync(0xffffffff, first, offset);
        second += __shfl_down_sync(0xffffffff, second, offset);
    }
    if (lane == 0) {
        outputs[row] = first;
        outputs[output_size + row] = second;
    }
}

extern "C" __global__
void q8_matvec_transposed_triple(
    const unsigned char* packed,
    const float* vectors,
    float* outputs,
    const int input_size,
    const int output_size
) {
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    const int row=blockIdx.x*8+warp;
    if(row>=output_size)return;
    float first=0.0f,second=0.0f,third=0.0f;
    for(int input=lane;input<input_size;input+=32){
        const int absolute=row*input_size+input;
        const int block=absolute>>5,within=absolute&31;
        const float weight=(float)(*((const signed char*)(
            packed+block*34+2+within)))*__half2float(
                *((const __half*)(packed+block*34)));
        first+=weight*vectors[input];
        second+=weight*vectors[input_size+input];
        third+=weight*vectors[2*input_size+input];
    }
    for(int offset=16;offset;offset>>=1){
        first+=__shfl_down_sync(0xffffffff,first,offset);
        second+=__shfl_down_sync(0xffffffff,second,offset);
        third+=__shfl_down_sync(0xffffffff,third,offset);
    }
    if(lane==0){outputs[row]=first;outputs[output_size+row]=second;
        outputs[2*output_size+row]=third;}
}

extern "C" __global__
void q8_swiglu_transposed_warp(
    const unsigned char* gate_packed,
    const unsigned char* up_packed,
    const float* vector,
    float* output,
    const int input_size,
    const int output_size
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= output_size) return;
    float gate = 0.0f;
    float up = 0.0f;
    for (int input = lane; input < input_size; input += 32) {
        const int absolute = row * input_size + input;
        const int block = absolute >> 5;
        const int within = absolute & 31;
        const float value = vector[input];
        const float gate_scale = __half2float(
            *((const __half*)(gate_packed + block * 34))
        );
        const float up_scale = __half2float(
            *((const __half*)(up_packed + block * 34))
        );
        const signed char gate_quant = *((const signed char*)(
            gate_packed + block * 34 + 2 + within
        ));
        const signed char up_quant = *((const signed char*)(
            up_packed + block * 34 + 2 + within
        ));
        gate += ((float)gate_quant * gate_scale) * value;
        up += ((float)up_quant * up_scale) * value;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate += __shfl_down_sync(0xffffffff, gate, offset);
        up += __shfl_down_sync(0xffffffff, up, offset);
    }
    if (lane == 0) {
        const float exponential = gate >= 0.0f ? expf(-gate) : expf(gate);
        const float sigmoid = gate >= 0.0f
            ? 1.0f / (1.0f + exponential)
            : exponential / (1.0f + exponential);
        output[row] = gate * sigmoid * up;
    }
}

extern "C" __global__
void bf16_lm_head_argmax_warp(
    const unsigned short* weights,
    const float* vector,
    unsigned long long* winners,
    const int input_size,
    const int output_size
) {
    // Same warp-per-row / block-fold structure as q8_lm_head_argmax_warp; only
    // the weight decode differs. bf16 lm_heads previously fell through to the
    // Q8_0 kernel, which reads the table as 34-byte blocks and returns noise.
    __shared__ unsigned long long warp_best[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (lane == 0) warp_best[warp] = 0ull;
    __syncthreads();
    if (row < output_size) {
        float partial = 0.0f;
        const unsigned short* row_weights =
            weights + (long long)row * (long long)input_size;
        if (bf16_vectorizable(row_weights, vector, input_size)) {
            const uint4* packed = (const uint4*)row_weights;
            const int steps = input_size >> 3;
            for (int step = lane; step < steps; step += 32)
                partial += bf16_dot8(packed[step], vector + step * 8);
        } else {
            for (int input = lane; input < input_size; input += 32) {
                const unsigned int bits =
                    ((unsigned int)row_weights[input]) << 16;
                partial += __uint_as_float(bits) * vector[input];
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            partial += __shfl_down_sync(0xffffffff, partial, offset);
        if (lane == 0) {
            const unsigned int bits = __float_as_uint(partial);
            const unsigned int ordered = bits ^ (
                ((int)bits < 0) ? 0xffffffffu : 0x80000000u
            );
            warp_best[warp] =
                ((unsigned long long)ordered << 32)
                | (unsigned int)(0xffffffffu - (unsigned int)row);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long best = warp_best[0];
        for (int i = 1; i < 8; ++i) best = max(best, warp_best[i]);
        atomicMax(winners, best);
    }
}

extern "C" __global__
void q8_lm_head_argmax_warp(
    const unsigned char* packed,
    const float* vector,
    unsigned long long* winners,
    const int input_size,
    const int output_size
) {
    // Both call sites launch 256 threads = 8 warps, and the grid maps 8 rows
    // per block (blockIdx.x*8 + warp), so exactly one warp handles each row.
    __shared__ unsigned long long warp_best[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    // Seed every slot (including warps whose row is out of range) before the
    // barrier so the block-level fold never reads an uninitialised winner.
    if (lane == 0) warp_best[warp] = 0ull;
    __syncthreads();
    if (row < output_size) {
        float partial = 0.0f;
        for (int input = lane; input < input_size; input += 32) {
            const int absolute = row * input_size + input;
            const int block = absolute >> 5;
            const int within = absolute & 31;
            const float scale = __half2float(
                *((const __half*)(packed + block * 34))
            );
            const signed char value = *((const signed char*)(
                packed + block * 34 + 2 + within
            ));
            partial += ((float)value * scale) * vector[input];
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            partial += __shfl_down_sync(0xffffffff, partial, offset);
        if (lane == 0) {
            const unsigned int bits = __float_as_uint(partial);
            const unsigned int ordered = bits ^ (
                ((int)bits < 0) ? 0xffffffffu : 0x80000000u
            );
            warp_best[warp] =
                ((unsigned long long)ordered << 32)
                | (unsigned int)(0xffffffffu - (unsigned int)row);
        }
    }
    __syncthreads();
    // Fold this block's 8 warp winners in shared memory and issue a single
    // global atomicMax into winners[0] (the value the host reads back). This
    // cuts global-atomic pressure ~8x versus one atomic per warp, so the
    // ~152k-row lm_head contends on winners[0] only ~19k times per token.
    if (threadIdx.x == 0) {
        unsigned long long best = warp_best[0];
        for (int i = 1; i < 8; ++i) best = max(best, warp_best[i]);
        atomicMax(winners, best);
    }
}

extern "C" __global__
void q8_lm_head_argmax_reduce(
    const unsigned long long* block_winners,
    unsigned int* output,
    const int block_count
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    unsigned long long best = block_winners[0];
    for (int i = 1; i < block_count; ++i)
        best = max(best, block_winners[i]);
    *output = (unsigned int)(0xffffffffu - (unsigned int)best);
}

__device__ __forceinline__ void q5k_scale_min(
    const unsigned char* scales, int index, int* scale, int* minimum
) {
    if (index < 4) {
        *scale = scales[index] & 63;
        *minimum = scales[index + 4] & 63;
    } else {
        *scale = (scales[index + 4] & 15) | ((scales[index - 4] >> 6) << 4);
        *minimum = (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4);
    }
}

__device__ __forceinline__ float q5k_value(
    const unsigned char* packed, int absolute
) {
    const int block = absolute / 256;
    const int within = absolute & 255;
    const unsigned char* base = packed + block * 176;
    const float d = __half2float(*((const __half*)(base)));
    const float dmin = __half2float(*((const __half*)(base + 2)));
    const unsigned char* scales = base + 4;
    const int group = within / 64;
    const int offset = within & 63;
    const int sub = offset / 32;
    const int qindex = group * 32 + (offset & 31);
    const unsigned char low = base[48 + qindex];
    const unsigned char high = base[16 + (offset & 31)];
    const int bit = (high >> (2 * group + sub)) & 1;
    const int quant = ((offset < 32) ? (low & 15) : (low >> 4)) + 16 * bit;
    int scale, minimum;
    q5k_scale_min(scales, group * 2 + sub, &scale, &minimum);
    return d * (float)scale * (float)quant - dmin * (float)minimum;
}

// Row base for the Q8-activation matvecs. `stride` is bytes per 256 values.
// Super-block formats only arrive with input_size a multiple of 256, so the
// tail is zero and this is `row * (input_size/256) * stride`. A flat 32-wide
// block whose stride is eight independent groups (IQ4_NL, 144 = 8*18) may
// leave a tail, and that tail is stride/8 bytes per group.
__device__ __forceinline__ const unsigned char* q8_weight_row(
    const unsigned char* packed, int row, int input_size, int stride
) {
    const int groups = input_size >> 5;
    const int full = groups >> 3;
    const int tail = groups & 7;
    return packed + (long long)row * ((long long)full * stride
                                      + (long long)tail * (stride / 8));
}

// One block per output row: each thread walks a stride of 32-value groups and
// the block reduces. Right for the wide-but-short projections in a layer.
#define FLYWEIGHT_Q8_MATVEC(name, group_fn, stride)                              \
extern "C" __global__ void name(                                               \
    const unsigned char* packed, const signed char* vector,                    \
    const __half* vector_scales, float* output,                                \
    const int input_size, const int output_size                                \
) {                                                                            \
    const int row = blockIdx.x;                                                \
    if (row >= output_size) return;                                            \
    const int groups_per_row = input_size >> 5;                                \
    const unsigned char* row_data =                                            \
        q8_weight_row(packed, row, input_size, stride);                        \
    float partial = 0.0f;                                                      \
    for (int g = threadIdx.x; g < groups_per_row; g += blockDim.x)             \
        partial += group_fn(row_data, vector, vector_scales, g);               \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    for (int offset = 16; offset > 0; offset >>= 1)                            \
        partial += __shfl_down_sync(0xffffffffu, partial, offset);             \
    __shared__ float warp_sums[4];                                             \
    if (lane == 0) warp_sums[warp] = partial;                                  \
    __syncthreads();                                                           \
    if (warp == 0) {                                                           \
        /* Only the warps that exist wrote a slot. Reading a fixed four left  */\
        /* the tail uninitialized for any launch narrower than 128 threads,   */\
        /* which qwen_q8_matvec_block now issues -- and uninitialized shared  */\
        /* reads as whatever the last block left there, so the row came out   */\
        /* garbage rather than merely wrong. blockDim is a multiple of 32 at   */\
        /* every call site.                                                   */\
        partial = lane < (int)(blockDim.x >> 5) ? warp_sums[lane] : 0.0f;       \
        for (int offset = 16; offset > 0; offset >>= 1)                        \
            partial += __shfl_down_sync(0xffffffffu, partial, offset);         \
        if (lane == 0) output[row] = partial;                                  \
    }                                                                          \
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Prefill batches token rows against one weight matrix, and the kernel above is
// launched once per row -- which re-reads the whole matrix per row. On a dense
// model that is the entire prefill cost: N tokens do N full passes over the
// weights, which is why prefill ran no faster per token than decode.
//
// This decodes each weight group once into eight words of four int8 and dots it
// against every row in the batch, so the weight traffic is paid once per launch
// instead of once per row. Splitting decode from dot is the point: calling
// group_fn once per row would drop the traffic just the same, but for the
// codebook formats decode is a dependent table load plus sign expansion per
// eight weights -- more work than the two DP4A that consume it -- so repeating
// it per row just trades a memory bound for an ALU one.
//
// decode_fn fills words[8] and the two half-block scales; formats with a single
// scale per 32-value group pass it as both. FLYWEIGHT_Q8_ROWS caps the batch: the
// accumulators are registers and the block reduction needs a shared slot per
// warp per row. The host chunks a wider batch into this many rows at a time;
// kQ8RowBatch in native/src/v2_mtp_verifier.inc must match.
#define FLYWEIGHT_Q8_ROWS 8

#define FLYWEIGHT_Q8_MATVEC_ROWS_CAP(name, decode_fn, stride, cap)             \
extern "C" __global__ void name(                                               \
    const unsigned char* packed, const signed char* vectors,                   \
    const __half* vector_scales, float* outputs,                               \
    const int input_size, const int output_size,                               \
    const int rows, const int scale_stride                                     \
) {                                                                            \
    const int row = blockIdx.x;                                                \
    if (row >= output_size) return;                                            \
    const int groups_per_row = input_size >> 5;                                \
    const unsigned char* row_data =                                            \
        q8_weight_row(packed, row, input_size, stride);                        \
    float partial[cap];                                            \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < cap; ++r) partial[r] = 0.0f;               \
    for (int g = threadIdx.x; g < groups_per_row; g += blockDim.x) {           \
        int words[8];                                                          \
        float scale_low = 0.0f, scale_high = 0.0f;                             \
        decode_fn(row_data, g, words, &scale_low, &scale_high);                \
        /* Unrolled over the compile-time cap and predicated on the runtime   */\
        /* row count: a runtime bound would index partial dynamically and     */\
        /* spill the accumulators to local memory.                            */\
        _Pragma("unroll")                                                      \
        for (int r = 0; r < cap; ++r) {                            \
            if (r >= rows) continue;                                           \
            const int4* activation_vectors = (const int4*)(                    \
                vectors + (long long)r * input_size + (long long)g * 32);      \
            const int4 activation_low = activation_vectors[0];                 \
            const int4 activation_high = activation_vectors[1];                \
            const int acts[8] = {                                              \
                activation_low.x, activation_low.y,                            \
                activation_low.z, activation_low.w,                            \
                activation_high.x, activation_high.y,                          \
                activation_high.z, activation_high.w};                         \
            int dot_low = 0, dot_high = 0;                                     \
            _Pragma("unroll")                                                  \
            for (int step = 0; step < 4; ++step) {                             \
                int dot = 0;                                                   \
                dot = __dp4a(words[step * 2], acts[step * 2], dot);            \
                dot = __dp4a(words[step * 2 + 1], acts[step * 2 + 1], dot);    \
                if (step < 2) dot_low += dot; else dot_high += dot;            \
            }                                                                  \
            partial[r] +=                                                      \
                ((float)dot_low * scale_low + (float)dot_high * scale_high)    \
                * __half2float(                                                \
                    vector_scales[(long long)r * scale_stride + g]);           \
        }                                                                      \
    }                                                                          \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    __shared__ float warp_sums[4][cap];                            \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < cap; ++r) {                                \
        float value = partial[r];                                              \
        for (int offset = 16; offset > 0; offset >>= 1)                        \
            value += __shfl_down_sync(0xffffffffu, value, offset);             \
        if (lane == 0) warp_sums[warp][r] = value;                             \
    }                                                                          \
    __syncthreads();                                                           \
    if (warp != 0) return;                                                     \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < cap; ++r) {                                \
        float value = lane < (int)(blockDim.x >> 5)                            \
            ? warp_sums[lane][r] : 0.0f;                                       \
        for (int offset = 16; offset > 0; offset >>= 1)                        \
            value += __shfl_down_sync(0xffffffffu, value, offset);             \
        if (lane == 0 && r < rows)                                             \
            outputs[(long long)r * output_size + row] = value;                 \
    }                                                                          \
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// The same kernel for the asymmetric K-quants, which reconstruct as
// `d*scale*q - dmin*min` rather than `d*scale*q`.
//
// That per-sub-block minimum is a constant subtracted from every weight in the
// group, so it leaves the dot product and becomes `dmin*min * sum(activations)`
// -- one extra dp4a against 0x01010101 per quad, which is exactly what the
// single-row kernels already do. Two of them here, because Q2_K's sub-block is
// 16 values and its two halves carry different minima; Q4_K and Q5_K set both
// halves the same.
//
// Kept separate from FLYWEIGHT_Q8_MATVEC_ROWS rather than folded into it with
// zero offsets: the symmetric formats would pay the activation sums for
// nothing, and this loop's whole purpose is that its inner work is small.
#define FLYWEIGHT_Q8_MATVEC_ROWS_MIN_CAP(name, decode_fn, stride, cap)         \
extern "C" __global__ void name(                                               \
    const unsigned char* packed, const signed char* vectors,                   \
    const __half* vector_scales, float* outputs,                               \
    const int input_size, const int output_size,                               \
    const int rows, const int scale_stride                                     \
) {                                                                            \
    const int row = blockIdx.x;                                                \
    if (row >= output_size) return;                                            \
    const int blocks_per_row = input_size >> 8;                                \
    const int groups_per_row = blocks_per_row << 3;                            \
    const unsigned char* row_data =                                            \
        packed + (long long)row * blocks_per_row * stride;                     \
    float partial[cap];                                            \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < cap; ++r) partial[r] = 0.0f;               \
    for (int g = threadIdx.x; g < groups_per_row; g += blockDim.x) {           \
        int words[8];                                                          \
        float scale_low = 0.0f, scale_high = 0.0f;                             \
        float offset_low = 0.0f, offset_high = 0.0f;                           \
        decode_fn(row_data, g, words, &scale_low, &scale_high,                 \
                  &offset_low, &offset_high);                                  \
        _Pragma("unroll")                                                      \
        for (int r = 0; r < cap; ++r) {                            \
            if (r >= rows) continue;                                           \
            const int4* activation_vectors = (const int4*)(                    \
                vectors + (long long)r * input_size + (long long)g * 32);      \
            const int4 activation_low = activation_vectors[0];                 \
            const int4 activation_high = activation_vectors[1];                \
            const int acts[8] = {                                              \
                activation_low.x, activation_low.y,                            \
                activation_low.z, activation_low.w,                            \
                activation_high.x, activation_high.y,                          \
                activation_high.z, activation_high.w};                         \
            int dot_low = 0, dot_high = 0, sum_low = 0, sum_high = 0;          \
            _Pragma("unroll")                                                  \
            for (int step = 0; step < 4; ++step) {                             \
                int dot = 0, sum = 0;                                          \
                dot = __dp4a(words[step * 2], acts[step * 2], dot);            \
                dot = __dp4a(words[step * 2 + 1], acts[step * 2 + 1], dot);    \
                sum = __dp4a(0x01010101, acts[step * 2], sum);                 \
                sum = __dp4a(0x01010101, acts[step * 2 + 1], sum);             \
                if (step < 2) { dot_low += dot; sum_low += sum; }              \
                else { dot_high += dot; sum_high += sum; }                     \
            }                                                                  \
            partial[r] +=                                                      \
                ((float)dot_low * scale_low - (float)sum_low * offset_low      \
                 + (float)dot_high * scale_high                                \
                 - (float)sum_high * offset_high)                              \
                * __half2float(                                                \
                    vector_scales[(long long)r * scale_stride + g]);           \
        }                                                                      \
    }                                                                          \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    __shared__ float warp_sums[4][cap];                            \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < cap; ++r) {                                \
        float value = partial[r];                                              \
        for (int offset = 16; offset > 0; offset >>= 1)                        \
            value += __shfl_down_sync(0xffffffffu, value, offset);             \
        if (lane == 0) warp_sums[warp][r] = value;                             \
    }                                                                          \
    __syncthreads();                                                           \
    if (warp != 0) return;                                                     \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < cap; ++r) {                                \
        float value = lane < (int)(blockDim.x >> 5)                            \
            ? warp_sums[lane][r] : 0.0f;                                       \
        for (int offset = 16; offset > 0; offset >>= 1)                        \
            value += __shfl_down_sync(0xffffffffu, value, offset);             \
        if (lane == 0 && r < rows)                                             \
            outputs[(long long)r * output_size + row] = value;                 \
    }                                                                          \
}

// Each format gets the full-cap kernel under its table name plus _r2.._r7
// twins sized for MTP verification, which runs one to seven drafts plus the
// target row. The cap is the length of partial[] and of the unrolled row
// loops, so a twin carries a quarter to a half of the accumulators: on the 27B
// hybrid's IQ2 projections the 4-row cap measured 9-13% faster than the 8-row
// one at the same 2-4 rows, the register file being what the 8-row kernel
// spends its occupancy on.
#define FLYWEIGHT_Q8_MATVEC_ROWS(name, decode_fn, stride)                        \
    FLYWEIGHT_Q8_MATVEC_ROWS_CAP(name, decode_fn, stride, FLYWEIGHT_Q8_ROWS)     \
    FLYWEIGHT_Q8_MATVEC_ROWS_CAP(name##_r2, decode_fn, stride, 2)               \
    FLYWEIGHT_Q8_MATVEC_ROWS_CAP(name##_r3, decode_fn, stride, 3)               \
    FLYWEIGHT_Q8_MATVEC_ROWS_CAP(name##_r4, decode_fn, stride, 4)               \
    FLYWEIGHT_Q8_MATVEC_ROWS_CAP(name##_r5, decode_fn, stride, 5)               \
    FLYWEIGHT_Q8_MATVEC_ROWS_CAP(name##_r6, decode_fn, stride, 6)               \
    FLYWEIGHT_Q8_MATVEC_ROWS_CAP(name##_r7, decode_fn, stride, 7)
#define FLYWEIGHT_Q8_MATVEC_ROWS_MIN(name, decode_fn, stride)                    \
    FLYWEIGHT_Q8_MATVEC_ROWS_MIN_CAP(name, decode_fn, stride, FLYWEIGHT_Q8_ROWS) \
    FLYWEIGHT_Q8_MATVEC_ROWS_MIN_CAP(name##_r2, decode_fn, stride, 2)           \
    FLYWEIGHT_Q8_MATVEC_ROWS_MIN_CAP(name##_r3, decode_fn, stride, 3)           \
    FLYWEIGHT_Q8_MATVEC_ROWS_MIN_CAP(name##_r4, decode_fn, stride, 4)           \
    FLYWEIGHT_Q8_MATVEC_ROWS_MIN_CAP(name##_r5, decode_fn, stride, 5)           \
    FLYWEIGHT_Q8_MATVEC_ROWS_MIN_CAP(name##_r6, decode_fn, stride, 6)           \
    FLYWEIGHT_Q8_MATVEC_ROWS_MIN_CAP(name##_r7, decode_fn, stride, 7)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// The group-decode LM head (FLYWEIGHT_Q8_LM_HEAD below: a warp per vocab row,
// eight rows per block, argmax fused) for an MTP verification batch. Each
// group is decoded once and dotted against every row, the split the matvec
// rows kernels above make: the ~250k-row table is read once per pass instead
// of once per row, and the codebook decode -- the single-row head's real cost,
// it runs well under DRAM bandwidth -- is not repeated per row either.
// Activation r starts at vectors + r*input_size, its scales at
// vector_scales + r*scale_stride (halves); winners[r] receives row r's packed
// (ordered-float << 32 | ~vocab_row) result. cap bounds rows.
#define FLYWEIGHT_Q8_LM_HEAD_ROWS_PROLOGUE(cap)                                 \
    __shared__ unsigned long long warp_best[8][cap];                           \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    const int row = blockIdx.x * 8 + warp;                                     \
    float partial[cap];                                                        \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < cap; ++r) partial[r] = 0.0f;

#define FLYWEIGHT_Q8_LM_HEAD_ROWS_EPILOGUE(cap)                                 \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < cap; ++r) {                                            \
        float value = partial[r];                                              \
        for (int offset = 16; offset > 0; offset >>= 1)                        \
            value += __shfl_down_sync(0xffffffffu, value, offset);             \
        if (lane == 0) {                                                       \
            const unsigned int bits = __float_as_uint(value);                  \
            const unsigned int ordered =                                       \
                bits ^ (((int)bits < 0) ? 0xffffffffu : 0x80000000u);          \
            warp_best[warp][r] = row < output_size                             \
                ? (((unsigned long long)ordered << 32)                         \
                   | (unsigned int)(0xffffffffu - (unsigned int)row))          \
                : 0ull;                                                        \
        }                                                                      \
    }                                                                          \
    __syncthreads();                                                           \
    if ((int)threadIdx.x < cap && (int)threadIdx.x < rows) {                   \
        unsigned long long best = warp_best[0][threadIdx.x];                   \
        for (int i = 1; i < 8; ++i)                                            \
            best = max(best, warp_best[i][threadIdx.x]);                       \
        atomicMax(winners + threadIdx.x, best);                                \
    }

#define FLYWEIGHT_Q8_LM_HEAD_ROWS_CAP(name, decode_fn, stride, cap)             \
extern "C" __global__ void name(                                               \
    const unsigned char* packed, const signed char* vectors,                   \
    const __half* vector_scales, unsigned long long* winners,                  \
    const int input_size, const int output_size,                               \
    const int rows, const int scale_stride                                     \
) {                                                                            \
    FLYWEIGHT_Q8_LM_HEAD_ROWS_PROLOGUE(cap)                                    \
    if (row < output_size) {                                                   \
        const int groups_per_row = input_size >> 5;                            \
        const unsigned char* row_data =                                        \
            q8_weight_row(packed, row, input_size, stride);                    \
        for (int g = lane; g < groups_per_row; g += 32) {                      \
            int words[8];                                                      \
            float scale_low = 0.0f, scale_high = 0.0f;                         \
            decode_fn(row_data, g, words, &scale_low, &scale_high);            \
            _Pragma("unroll")                                                  \
            for (int r = 0; r < cap; ++r) {                                    \
                if (r >= rows) continue;                                       \
                const int4* activation_vectors = (const int4*)(                \
                    vectors + (long long)r * input_size + (long long)g * 32);  \
                const int4 activation_low = activation_vectors[0];             \
                const int4 activation_high = activation_vectors[1];            \
                int dot_low = 0, dot_high = 0;                                 \
                dot_low = __dp4a(words[0], activation_low.x, dot_low);         \
                dot_low = __dp4a(words[1], activation_low.y, dot_low);         \
                dot_low = __dp4a(words[2], activation_low.z, dot_low);         \
                dot_low = __dp4a(words[3], activation_low.w, dot_low);         \
                dot_high = __dp4a(words[4], activation_high.x, dot_high);      \
                dot_high = __dp4a(words[5], activation_high.y, dot_high);      \
                dot_high = __dp4a(words[6], activation_high.z, dot_high);      \
                dot_high = __dp4a(words[7], activation_high.w, dot_high);      \
                partial[r] +=                                                  \
                    ((float)dot_low * scale_low + (float)dot_high * scale_high)\
                    * __half2float(                                            \
                        vector_scales[(long long)r * scale_stride + g]);       \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    FLYWEIGHT_Q8_LM_HEAD_ROWS_EPILOGUE(cap)                                    \
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// The asymmetric K-quants (Q2_K/Q4_K/Q5_K), with the per-sub-block minimum
// folded into an activation sum as FLYWEIGHT_Q8_MATVEC_ROWS_MIN does.
#define FLYWEIGHT_Q8_LM_HEAD_ROWS_MIN_CAP(name, decode_fn, stride, cap)         \
extern "C" __global__ void name(                                               \
    const unsigned char* packed, const signed char* vectors,                   \
    const __half* vector_scales, unsigned long long* winners,                  \
    const int input_size, const int output_size,                               \
    const int rows, const int scale_stride                                     \
) {                                                                            \
    FLYWEIGHT_Q8_LM_HEAD_ROWS_PROLOGUE(cap)                                    \
    if (row < output_size) {                                                   \
        const int blocks_per_row = input_size >> 8;                            \
        const int groups_per_row = blocks_per_row << 3;                        \
        const unsigned char* row_data =                                        \
            packed + (long long)row * blocks_per_row * stride;                 \
        for (int g = lane; g < groups_per_row; g += 32) {                      \
            int words[8];                                                      \
            float scale_low = 0.0f, scale_high = 0.0f;                         \
            float offset_low = 0.0f, offset_high = 0.0f;                       \
            decode_fn(row_data, g, words, &scale_low, &scale_high,             \
                      &offset_low, &offset_high);                              \
            _Pragma("unroll")                                                  \
            for (int r = 0; r < cap; ++r) {                                    \
                if (r >= rows) continue;                                       \
                const int4* activation_vectors = (const int4*)(                \
                    vectors + (long long)r * input_size + (long long)g * 32);  \
                const int4 activation_low = activation_vectors[0];             \
                const int4 activation_high = activation_vectors[1];            \
                int dot_low = 0, dot_high = 0, sum_low = 0, sum_high = 0;      \
                dot_low = __dp4a(words[0], activation_low.x, dot_low);         \
                dot_low = __dp4a(words[1], activation_low.y, dot_low);         \
                dot_low = __dp4a(words[2], activation_low.z, dot_low);         \
                dot_low = __dp4a(words[3], activation_low.w, dot_low);         \
                dot_high = __dp4a(words[4], activation_high.x, dot_high);      \
                dot_high = __dp4a(words[5], activation_high.y, dot_high);      \
                dot_high = __dp4a(words[6], activation_high.z, dot_high);      \
                dot_high = __dp4a(words[7], activation_high.w, dot_high);      \
                sum_low = __dp4a(0x01010101, activation_low.x, sum_low);       \
                sum_low = __dp4a(0x01010101, activation_low.y, sum_low);       \
                sum_low = __dp4a(0x01010101, activation_low.z, sum_low);       \
                sum_low = __dp4a(0x01010101, activation_low.w, sum_low);       \
                sum_high = __dp4a(0x01010101, activation_high.x, sum_high);    \
                sum_high = __dp4a(0x01010101, activation_high.y, sum_high);    \
                sum_high = __dp4a(0x01010101, activation_high.z, sum_high);    \
                sum_high = __dp4a(0x01010101, activation_high.w, sum_high);    \
                partial[r] +=                                                  \
                    ((float)dot_low * scale_low - (float)sum_low * offset_low  \
                     + (float)dot_high * scale_high                            \
                     - (float)sum_high * offset_high)                          \
                    * __half2float(                                            \
                        vector_scales[(long long)r * scale_stride + g]);       \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    FLYWEIGHT_Q8_LM_HEAD_ROWS_EPILOGUE(cap)                                    \
}

// MTP verification is at most nine rows (eight drafts plus the target row).
// `name` is the single-row head's table name; the host appends the suffix.
#define FLYWEIGHT_Q8_LM_HEAD_ROWS(name, decode_fn, stride)                       \
    FLYWEIGHT_Q8_LM_HEAD_ROWS_CAP(name##_rows, decode_fn, stride, 9)           \
    FLYWEIGHT_Q8_LM_HEAD_ROWS_CAP(name##_rows_r2, decode_fn, stride, 2)        \
    FLYWEIGHT_Q8_LM_HEAD_ROWS_CAP(name##_rows_r4, decode_fn, stride, 4)
#define FLYWEIGHT_Q8_LM_HEAD_ROWS_MIN(name, decode_fn, stride)                   \
    FLYWEIGHT_Q8_LM_HEAD_ROWS_MIN_CAP(name##_rows, decode_fn, stride, 9)       \
    FLYWEIGHT_Q8_LM_HEAD_ROWS_MIN_CAP(name##_rows_r2, decode_fn, stride, 2)    \
    FLYWEIGHT_Q8_LM_HEAD_ROWS_MIN_CAP(name##_rows_r4, decode_fn, stride, 4)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// One warp-level int8 tensor-core step: D[16][8] += A[16][16] * B[16][8].
//
// This is the instruction the dp4a path is competing with. A warp issues one
// of these where the scalar loop issues 32 dp4a for the same 2048 MACs, which
// is the whole reason llama.cpp's prompt path outruns ours.
//
// K=16 rather than the wider m16n8k32 because the codebook formats carry two
// half-scales per 32-value group (IQ2_S's scale_low/scale_high split at
// exactly K=16), and a k32 step would mix them into one accumulator with no
// way to weight the halves differently. Two k16 steps per group keep the
// scales separable and cost nothing extra -- the format and the instruction
// happen to divide the same way.
//
// Fragment layout (PTX ISA, mma.m16n8k16 with .s8), lane l:
//   quad = l >> 2, slot = l & 3
//   A: rows {quad, quad+8}, K = slot*4 + {0,1,2,3}  -> a[0], a[1]
//   B: col (token) = quad,  K = slot*4 + {0,1,2,3}  -> b
//   D: rows {quad, quad+8} x cols {slot*2, slot*2+1} -> d[0..3]
// A's four consecutive K per register is exactly how *_q8_decode already packs
// words[k] (elements 4k..4k+3), so fragments come straight out of the decoder.
//
// The PTX form needs sm_80 or newer: Turing has int8 tensor cores, but only
// the m8n8k16 shape, and ptxas refuses m16n8k16 for sm_75 (issue #70, a Tesla
// T4: NVRTC compiled the corpus, the driver rejected the PTX at load, and
// every kernel went with it). NVRTC compiles for whatever the device reports
// (--gpu-architecture=compute_XY), so the floor is a guard here and the
// matching host test (int8_tensor_cores, v2_runtime.cpp); below it the
// emulation compiles and the host prefers the dp4a tile kernel, so the
// emulation is never the hot path.
__device__ __forceinline__ void mma_m16n8k16_s8(int* d, const int* a, int b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b));
#else
    // Emulation: the CPU corpus (so the contract can check the layout maths
    // above without a GPU), and any device below sm_75. Correctness only -- it rebuilds each operand
    // through the warp shuffle the shim already emulates, which is far slower
    // than the scalar loop it stands in for and is never compiled for device.
    const int lane = (int)(threadIdx.x & 31u);
    const int quad = lane >> 2, slot = lane & 3;
    #pragma unroll
    for (int item = 0; item < 4; ++item) {
        const int row = (item < 2) ? quad : quad + 8;
        const int col = slot * 2 + (item & 1);
        int total = 0;
        for (int word = 0; word < 4; ++word) {
            // A[row][*] lives in the lane owning that row, in a[0] for the
            // top half of the tile and a[1] for the bottom.
            const int a_word = __shfl_sync(
                0xffffffffu, (row < 8) ? a[0] : a[1], (row & 7) * 4 + word);
            const int b_word = __shfl_sync(0xffffffffu, b, col * 4 + word);
            for (int byte = 0; byte < 4; ++byte) {
                const int lhs = (int)(signed char)((a_word >> (8 * byte)) & 0xff);
                const int rhs = (int)(signed char)((b_word >> (8 * byte)) & 0xff);
                total += lhs * rhs;
            }
        }
        d[item] += total;
    }
#endif
}

// The k32 shape: one instruction per 32-wide group where the k16 shape needs
// two. On Ampere and later the int8 tensor pipe runs m16n8k16 at half the
// rate of m16n8k32, so a kernel saturating it with k16 MMAs tops out near
// 50% of peak -- which is where Nsight found the MMQ kernel. The A fragment
// is the two k16 fragments back to back (rows g, g+8 at k 0-15, then the same
// rows at k 16-31) and B likewise, so the operands the kernel already loads
// with ldmatrix are reused unchanged. Below sm_80, or on the CPU corpus, two
// k16 steps give the same sum.
__device__ __forceinline__ void mma_m16n8k32_s8(
    int* d, const int* a_lo, const int* a_hi, int b_lo, int b_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a_lo[0]), "r"(a_lo[1]), "r"(a_hi[0]), "r"(a_hi[1]), "r"(b_lo), "r"(b_hi));
#else
    mma_m16n8k16_s8(d, a_lo, b_lo);
    mma_m16n8k16_s8(d, a_hi, b_hi);
#endif
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Two 8x8 b16 tiles out of shared memory in one instruction.
//
// This is the load the MMA above wants, spelled as one instruction instead of
// four. `mma.m16n8k16.s8` takes A as two registers -- rows {quad, quad+8},
// four consecutive K bytes each -- which is byte for byte a pair of m8n8.b16
// tiles. Building that by hand costs four LDS.32 with four computed indices;
// two of these cost two, and the LSU does the lane shuffle.
//
// The contract, which is what dictates the staging layout in the callers:
// lanes 0-15 supply the address of row (l % 8) of matrix (l / 8), and every
// lane receives in d[m] the four bytes at offset (l & 3) * 4 of row (l >> 2)
// of matrix m. So each row of each tile must be 16 contiguous, 16-byte
// aligned bytes, and the eight rows of a tile must land in eight different
// 16-byte bank groups or the load serializes -- `ldmatrix` picks up no
// conflict freedom for free. FLYWEIGHT_MMQ_ROW_UNITS arranges both.
//
// x2 rather than the x4 that would fetch both k16 halves at once, which is
// what this was written as first: x4 needs an aligned register *quad*, and
// ptxas already clamps the MMQ kernel at 255 registers, so the extra
// allocation constraint made it spill (156 bytes, and 8% slower measured).
// The pair constraint of x2 costs nothing -- see the kernel header comment
// for what the whole exercise was worth.
__device__ __forceinline__ void ldmatrix_x2_b16(int* d, const void* source) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    unsigned int address;
    asm("{ .reg .u64 wide;\n"
        "  cvta.to.shared.u64 wide, %1;\n"
        "  cvt.u32.u64 %0, wide; }"
        : "=r"(address) : "l"(source));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(address));
#else
    const int lane = (int)(threadIdx.x & 31u);
    const int* held_at = (const int*)source;
    const int held[4] = {held_at[0], held_at[1], held_at[2], held_at[3]};
    #pragma unroll
    for (int matrix = 0; matrix < 2; ++matrix) {
        const int owner = matrix * 8 + (lane >> 2);
        int value = 0;
        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            const int candidate = __shfl_sync(0xffffffffu, held[word], owner);
            if (word == (lane & 3)) value = candidate;
        }
        d[matrix] = value;
    }
#endif
}

// Prefill twin of FLYWEIGHT_Q8_MATVEC_ROWS, for wide token batches.
//
// The kernel above caps its batch at FLYWEIGHT_Q8_ROWS because `partial[]` is a
// per-thread register array: every extra token costs a register in every
// thread, and past eight the accumulators spill and occupancy collapses.
// Measured on Qwen3.8-27B, raising that cap alone goes the wrong way --
// 8 -> 92 tok/s, 16 -> 84, 32 -> 48.
//
// The cost that matters at prefill widths is not weight *bandwidth* (a 1500
// token prefill moves ~98 GB/s on a part that can do ~600) but the decode ALU
// work, which the kernel above pays once per group per eight tokens. So this
// one decodes a K-tile of groups into shared memory once and lets every warp
// read it, which unbinds "tokens per decode" from "registers per thread": the
// tokens are split across warps, so each thread still holds only
// FLYWEIGHT_Q8_TILE_TOKENS / FLYWEIGHT_Q8_TILE_WARPS accumulators while the block
// covers eight times the batch.
//
// Layout: one block per output row. Lane l of every warp owns group l of the
// current tile; warp w owns tokens w, w+8, w+16, ... The final reduction is
// therefore over lanes within a warp, one shuffle chain per token.
#define FLYWEIGHT_Q8_TILE_GROUPS 32
#define FLYWEIGHT_Q8_TILE_WARPS 8
#define FLYWEIGHT_Q8_TILE_TOKENS 32
#define FLYWEIGHT_Q8_TILE_ROWS 16
#define FLYWEIGHT_Q8_TILE_SLOTS (FLYWEIGHT_Q8_TILE_TOKENS / FLYWEIGHT_Q8_TILE_WARPS)

#define FLYWEIGHT_Q8_MATMUL_TILED(name, decode_fn, stride)                       \
extern "C" __global__ void name(                                               \
    const unsigned char* packed, const signed char* vectors,                   \
    const __half* vector_scales, float* outputs,                               \
    const int input_size, const int output_size,                               \
    const int rows, const int scale_stride                                     \
) {                                                                            \
    const int row_base = blockIdx.x * FLYWEIGHT_Q8_TILE_ROWS;                    \
    if (row_base >= output_size) return;                                       \
    const int groups_per_row = input_size >> 5;                                \
    /* [.][9] not [.][8]: lane l reads word k at l*9+k, and 9 is coprime with  */\
    /* the 32 banks, so the eight reads stay conflict-free. At [.][8] lanes    */\
    /* l and l+4 collide four ways.                                            */\
    __shared__ int tile_words[FLYWEIGHT_Q8_TILE_ROWS][FLYWEIGHT_Q8_TILE_GROUPS][9]; \
    __shared__ float tile_low[FLYWEIGHT_Q8_TILE_ROWS][FLYWEIGHT_Q8_TILE_GROUPS];    \
    __shared__ float tile_high[FLYWEIGHT_Q8_TILE_ROWS][FLYWEIGHT_Q8_TILE_GROUPS];   \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    float acc[FLYWEIGHT_Q8_TILE_SLOTS][FLYWEIGHT_Q8_TILE_ROWS];                    \
    _Pragma("unroll")                                                          \
    for (int s = 0; s < FLYWEIGHT_Q8_TILE_SLOTS; ++s)                            \
        _Pragma("unroll")                                                      \
        for (int r = 0; r < FLYWEIGHT_Q8_TILE_ROWS; ++r) acc[s][r] = 0.0f;       \
    for (int base = 0; base < groups_per_row; base += FLYWEIGHT_Q8_TILE_GROUPS) {\
        const int remaining = groups_per_row - base;                           \
        const int count = remaining < FLYWEIGHT_Q8_TILE_GROUPS                   \
            ? remaining : FLYWEIGHT_Q8_TILE_GROUPS;                              \
        __syncthreads();                                                       \
        /* One decode per (row, group) in the tile, spread over the block. */  \
        for (int i = threadIdx.x; i < FLYWEIGHT_Q8_TILE_ROWS * count;            \
             i += blockDim.x) {                                                \
            const int r = i / count;                                           \
            const int g = i - r * count;                                       \
            if (row_base + r >= output_size) continue;                         \
            const unsigned char* row_data = q8_weight_row(                     \
                packed, row_base + r, input_size, stride);                     \
            float low = 0.0f, high = 0.0f;                                     \
            decode_fn(row_data, base + g, tile_words[r][g], &low, &high);      \
            tile_low[r][g] = low;                                              \
            tile_high[r][g] = high;                                            \
        }                                                                      \
        __syncthreads();                                                       \
        if (lane >= count) continue;                                           \
        const int group = base + lane;                                         \
        /* Both operands are staged before the row loop, so the row loop reads */\
        /* each weight word from shared once and reuses it across every token  */\
        /* slot. With those loads inside the slot loop the kernel issues about */\
        /* one shared load per dp4a; hoisting them cuts that to one per        */\
        /* FLYWEIGHT_Q8_TILE_SLOTS. Shared throughput is what sets the pace here */\
        /* -- row tiling already took the bandwidth terms out of contention.   */\
        /* Inactive slots are zeroed rather than branched around, so the inner */\
        /* loop stays straight-line.                                           */\
        int acts[FLYWEIGHT_Q8_TILE_SLOTS][8];                                    \
        float activation_scale[FLYWEIGHT_Q8_TILE_SLOTS];                         \
        _Pragma("unroll")                                                      \
        for (int s = 0; s < FLYWEIGHT_Q8_TILE_SLOTS; ++s) {                      \
            const int token = warp + s * FLYWEIGHT_Q8_TILE_WARPS;                \
            if (token < rows) {                                                \
                const int4* activation_vectors = (const int4*)(                \
                    vectors + (long long)token * input_size                    \
                    + (long long)group * 32);                                  \
                const int4 activation_low = activation_vectors[0];             \
                const int4 activation_high = activation_vectors[1];            \
                acts[s][0] = activation_low.x;                                 \
                acts[s][1] = activation_low.y;                                 \
                acts[s][2] = activation_low.z;                                 \
                acts[s][3] = activation_low.w;                                 \
                acts[s][4] = activation_high.x;                                \
                acts[s][5] = activation_high.y;                                \
                acts[s][6] = activation_high.z;                                \
                acts[s][7] = activation_high.w;                                \
                activation_scale[s] = __half2float(                            \
                    vector_scales[(long long)token * scale_stride + group]);   \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 8; ++k) acts[s][k] = 0;                    \
                activation_scale[s] = 0.0f;                                    \
            }                                                                  \
        }                                                                      \
        _Pragma("unroll")                                                      \
        for (int r = 0; r < FLYWEIGHT_Q8_TILE_ROWS; ++r) {                       \
            int weights[8];                                                    \
            _Pragma("unroll")                                                  \
            for (int k = 0; k < 8; ++k) weights[k] = tile_words[r][lane][k];   \
            const float weight_low = tile_low[r][lane];                        \
            const float weight_high = tile_high[r][lane];                      \
            _Pragma("unroll")                                                  \
            for (int s = 0; s < FLYWEIGHT_Q8_TILE_SLOTS; ++s) {                  \
                int dot_low = 0, dot_high = 0;                                 \
                _Pragma("unroll")                                              \
                for (int step = 0; step < 4; ++step) {                         \
                    int dot = 0;                                               \
                    dot = __dp4a(weights[step * 2], acts[s][step * 2], dot);   \
                    dot = __dp4a(                                              \
                        weights[step * 2 + 1], acts[s][step * 2 + 1], dot);    \
                    if (step < 2) dot_low += dot; else dot_high += dot;        \
                }                                                              \
                acc[s][r] += ((float)dot_low * weight_low                      \
                              + (float)dot_high * weight_high)                 \
                    * activation_scale[s];                                     \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    _Pragma("unroll")                                                          \
    for (int s = 0; s < FLYWEIGHT_Q8_TILE_SLOTS; ++s) {                          \
        const int token = warp + s * FLYWEIGHT_Q8_TILE_WARPS;                    \
        _Pragma("unroll")                                                      \
        for (int r = 0; r < FLYWEIGHT_Q8_TILE_ROWS; ++r) {                       \
            float value = acc[s][r];                                           \
            for (int offset = 16; offset > 0; offset >>= 1)                    \
                value += __shfl_down_sync(0xffffffffu, value, offset);         \
            if (lane == 0 && token < rows && row_base + r < output_size)       \
                outputs[(long long)token * output_size + row_base + r] = value;\
        }                                                                      \
    }                                                                          \
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Tensor-core prefill matmul. Same contract as FLYWEIGHT_Q8_MATMUL_TILED, which
// it replaces wherever the batch is wide enough to fill it.
//
// The dp4a tile kernel holds its output tile in per-thread registers, which is
// what caps it: 128 registers a thread, two blocks an SM, 33% occupancy, and
// measurements ~8.5x off what its instruction count predicts -- it stalls
// rather than issues. A tensor-core fragment distributes the same tile across
// the warp instead, so the accumulators cost four registers a thread rather
// than sixty-four. The register cliff disappears and the occupancy that hides
// the latency comes back with it.
//
// Shape: a warp owns a FLYWEIGHT_MMQ_ROW_FRAGS x FLYWEIGHT_MMQ_TOKEN_FRAGS grid of
// m16n8k16 fragments -- 4 x 4 here, so 64 rows x 32 tokens per warp. Eight
// warps tile that 2 deep in rows and 4 wide in tokens, so a block covers
// 128 rows x 128 tokens with 256 threads. K advances FLYWEIGHT_MMQ_GROUPS
// super-block groups at a time, staged through shared memory.
//
// Two things fall out of the format rather than being designed: the decoder
// already packs words[k] as elements 4k..4k+3, which is exactly A's four
// consecutive K per register, so fragments load straight from the staged
// words with no repacking; and a 32-value group is two k16 steps, which is
// where IQ2_S's scale_low/scale_high divide, so the halves stay separable.
//
// No cross-lane reduction at the end: the MMA already summed over K within the
// warp, so each thread's accumulators are finished values.
//
// What the shape is tuned against, measured by ablation on a 27B IQ2_S
// checkpoint (each figure is the kernel with that part removed):
//
//     scaling epilogue   +18%      <- largest single cost
//     codebook decode    +19%
//     activation reads    +4%
//     tensor-core MMA     +3%      <- arithmetic was never the problem
//
// So the kernel is bound by shared-memory traffic around the MMA, not by the
// MMA or by DRAM. Two things follow, and both are why a warp owns a *grid* of
// fragments rather than one:
//
//   - Reuse. A weight fragment and its two scales are loaded once and reused
//     across TOKEN_FRAGS MMAs; an activation fragment and its two scales once
//     across ROW_FRAGS. Per group per thread that is 4*TOKEN_FRAGS +
//     8*ROW_FRAGS shared loads for 2*ROW_FRAGS*TOKEN_FRAGS MMAs: 6 per MMA at
//     1x1, 3 at 2x2. Measured, at a fixed 64x64 tile: 1x1 403 tok/s (1024
//     threads), 2x1 441, 1x2 469, 2x2 515, 4x2 472, 4x4 291 -- it tracks the
//     load count down to 256 threads, then falls off as blocks get too small
//     to hide latency.
//   - Tile size. At one fragment per warp the tile *was* the thread count, and
//     128 rows would have needed 2048 threads. Decoupled, 128x128 fits in 256
//     threads and beat 64x64 by 6.1% (3/3 paired runs) because it quarters the
//     activation re-read, which is (output_size/ROWS) x TOKENS x K.
//
// GROUPS is the K depth staged per iteration and is also the block's decode
// parallelism -- the staging loops run over ROWS*GROUPS and TOKENS*GROUPS. It
// is what pays for the bigger tile here: at GROUPS 4 the 128x128 tile needs
// 42 KB, under the 48 KB a kernel gets without opting in, and 512 decode items
// still cover 256 threads twice over. (Cutting GROUPS to 4 at the old 16-row
// tile was a loss for the opposite reason: 64 items over 512 threads.)
//
// Two things that did *not* work, so they are not retried:
//
//   - Pipelining the K loop. Prefetching the next step into registers so its
//     global loads overlap this step's MMAs measured 10% *slower* (3/3 paired),
//     and prefetching only the weights was a wash (0.993). acc[4][4][4] is
//     already 64 registers and the 42 KB tile caps occupancy at 2 blocks/SM;
//     the GPU has enough resident warps to hide the decode without help, and
//     the prefetch buffer costs more than the latency it hides.
//   - Raising the >48 KB shared cap (cuFuncSetAttribute + dynamic shared). It
//     works, but the tiles that win fit statically and it measured a wash.
//   - `ldmatrix` for the *activation* fragments. One x4 would fetch all four
//     token fragments at once, and the staging layout below already supports
//     it, but it spilled ~100 bytes and cost 8%. See below for why.
//
// The weight fragments do come out of `ldmatrix` (see ldmatrix_x2_b16), which
// is what llama.cpp's mmq does and was the identified gap against it. Honest
// accounting: it is worth about +0.5%, three paired rounds, 1.006 at pp1024
// and 1.004 at pp2048 -- a wash, not the 1.7x the gap was supposed to hold.
// The reason it does not pay, and it is the more useful finding:
//
//   ptxas compiles this kernel at 255 registers with 256 threads, which is
//   65280 of the SM's 65536 -- *one* block per SM, eight warps, 12.5%
//   occupancy. Registers cap it, not the 42 KB of shared (which would allow
//   two). So the kernel is latency bound with almost nothing resident to hide
//   the latency with, and `ldmatrix` does not help that: four LDS.32 and two
//   LDSM.x2 move the same four 128-byte wavefronts, so it saves issue slots,
//   which are not the constraint. It also explains the pipelining result
//   above -- a prefetch buffer has to come out of a register file with no
//   slack -- and why anything that adds allocation constraints spills.
//
// Which is where the wide shape comes from: acc[4][4][4] is 64 registers of
// the budget and forcing __launch_bounds__(256, 2) to get a second block
// spills 792 bytes, so buying occupancy needs the fragment grid to shrink,
// not just a flag. The ptxas sweep (2026-08-25) found the spill-free point:
// keep the 128x128 tile -- so none of the weight-decode or activation
// re-reads the tile size was chosen to avoid come back -- and spread it over
// 16 warps at 2x4 fragments each instead of 8 warps at 4x4. Same tile, same
// shared layout, half the accumulator per thread: 128 registers, 8-32 bytes
// of spill, and 512 threads x 128 registers fills the register file exactly,
// so 16 warps are resident where the 4x4 shape leaves 8. (Shrinking the tile
// instead -- 128x64, 64x128, 64x64 at 256 threads -- also reaches 128
// registers, but every one of those re-pays decode or activation traffic
// that the 128x128 tile exists to amortize.)
//
// The defines are guarded so the GPU compile can inject the wide shape ahead
// of the corpus (FLYWEIGHT_MMQ_WIDE; see qwen_mmq_wide() on the host). The CPU
// backend's copy of this corpus is generated at build time with the defaults
// and its launches stay at 256 threads -- occupancy is a GPU concept, and the
// shim ignores __launch_bounds__ entirely.
#ifndef FLYWEIGHT_MMQ_ROW_WARPS
#define FLYWEIGHT_MMQ_ROW_WARPS 2
#endif
// Minimum resident blocks per SM the compiler must fit (registers per thread
// = 65536 / (threads * blocks)). Injected with the shape; see qwen_mmq_shape.
#ifndef FLYWEIGHT_MMQ_MIN_BLOCKS
#define FLYWEIGHT_MMQ_MIN_BLOCKS 1
#endif
#ifndef FLYWEIGHT_MMQ_ROW_FRAGS
#define FLYWEIGHT_MMQ_ROW_FRAGS 4
#endif
#ifndef FLYWEIGHT_MMQ_TOKEN_WARPS
#define FLYWEIGHT_MMQ_TOKEN_WARPS 4
#endif
#ifndef FLYWEIGHT_MMQ_TOKEN_FRAGS
#define FLYWEIGHT_MMQ_TOKEN_FRAGS 4
#endif
// The _MIN variant stages four more arrays (the two sub-block minimum offsets
// and the two activation sums), which at 64 rows would want 50 KB -- past the
// 48 KB a kernel gets without opting in. It keeps the old 32-row tile, at
// 37 KB. The host dispatches rows and threads per family; see kQ8MmqMinRows.
// The _MIN variant still runs one fragment per warp and so keeps its own,
// smaller tile: the plain kernel's 128x128 would need 1024 threads here and
// 50 KB of shared for the four extra staged arrays. 32x64 needs 18.5 KB and
// 512 threads. The host chunks tokens per family -- see kQ8MmqMinTokens.
#define FLYWEIGHT_MMQ_MIN_TOKEN_WARPS 8
#define FLYWEIGHT_MMQ_MIN_TOKENS (FLYWEIGHT_MMQ_MIN_TOKEN_WARPS * 8)
#define FLYWEIGHT_MMQ_MIN_ROW_WARPS 2
#define FLYWEIGHT_MMQ_MIN_ROWS (FLYWEIGHT_MMQ_MIN_ROW_WARPS * 16)
#define FLYWEIGHT_MMQ_ROWS \
    (FLYWEIGHT_MMQ_ROW_WARPS * FLYWEIGHT_MMQ_ROW_FRAGS * 16)
#define FLYWEIGHT_MMQ_TOKENS \
    (FLYWEIGHT_MMQ_TOKEN_WARPS * FLYWEIGHT_MMQ_TOKEN_FRAGS * 8)
#define FLYWEIGHT_MMQ_GROUPS 4

// The staged tile is addressed in 16-byte units, because that is what
// `ldmatrix` reads: one row of an 8x8 b16 tile is 16 contiguous, 16-byte
// aligned bytes, which is exactly one k16 half of one (row, group). So the
// staging atom stops being "nine ints with an odd stride" and becomes an
// int4, two per (row, group).
//
// The old [9] padding spread the eight row-quads of a warp across the banks;
// it cannot survive here, since ldmatrix needs the unit stride to be a whole
// 16 bytes. Padding by a whole unit per *row* does the same job: the unit
// index is row * ROW_UNITS + group * 2 + half, and with an odd ROW_UNITS the
// bank group (unit mod 8) advances by one per row, so the eight rows of a
// tile land in eight different bank groups. Padding rather than an XOR
// swizzle because it leaves the two halves of a (row, group) adjacent, which
// is what lets the decoders keep writing eight contiguous ints -- staging
// through a register array to reassemble a swizzled pair costs ~45 registers
// in a kernel that ptxas already clamps at 255, and it spills.
//
// This is the same 36 ints per row the [9] layout used, so shared memory is
// unchanged; only where the slack sits moves.
#define FLYWEIGHT_MMQ_ROW_UNITS (FLYWEIGHT_MMQ_GROUPS * 2 + 1)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
#define FLYWEIGHT_Q8_MMQ(name, decode_fn, stride)                                \
/* The bound caps registers at what the block's thread count leaves: 255 at  */\
/* the default 256 threads (no change), 128 at the wide shape's 512, which   */\
/* is what makes 16 warps launchable at all. The CPU shim defines this away. */\
extern "C" __global__                                                          \
__launch_bounds__(FLYWEIGHT_MMQ_ROW_WARPS * FLYWEIGHT_MMQ_TOKEN_WARPS * 32,        \
                  FLYWEIGHT_MMQ_MIN_BLOCKS)                                     \
void name(                                                                     \
    const unsigned char* packed, const signed char* vectors,                   \
    const __half* vector_scales, float* outputs,                               \
    const int input_size, const int output_size,                               \
    const int rows_total, const int scale_stride                               \
) {                                                                            \
    const int row_base = blockIdx.x * FLYWEIGHT_MMQ_ROWS;                        \
    if (row_base >= output_size) return;                                       \
    /* grid.y batches tokens in tiles: a launch may carry every row of a     */\
    /* GEMM instead of one tile, which fills the GPU on the diffusion tower's */\
    /* 4096-row batches. With grid.y == 1 this is exactly the old kernel.    */\
    const int token_base = blockIdx.y * FLYWEIGHT_MMQ_TOKENS;                    \
    if (token_base >= rows_total) return;                                      \
    const int rows = min(FLYWEIGHT_MMQ_TOKENS, rows_total - token_base);         \
    vectors += (long long)token_base * input_size;                             \
    vector_scales += (long long)token_base * scale_stride;                     \
    outputs += (long long)token_base * output_size;                            \
    const int blocks_per_row = input_size >> 8;                                \
    const int groups_per_row = blocks_per_row << 3;                            \
    /* Staged in 16-byte units -- one k16 half of one (row, group), which is */\
    /* one ldmatrix row. See FLYWEIGHT_MMQ_ROW_UNITS for the padding.          */\
    __shared__ int4 w_units[FLYWEIGHT_MMQ_ROWS][FLYWEIGHT_MMQ_ROW_UNITS];          \
    __shared__ float w_low[FLYWEIGHT_MMQ_ROWS][FLYWEIGHT_MMQ_GROUPS];              \
    __shared__ float w_high[FLYWEIGHT_MMQ_ROWS][FLYWEIGHT_MMQ_GROUPS];             \
    __shared__ int4 a_units[FLYWEIGHT_MMQ_TOKENS][FLYWEIGHT_MMQ_ROW_UNITS];        \
    __shared__ float a_scale[FLYWEIGHT_MMQ_TOKENS][FLYWEIGHT_MMQ_GROUPS];          \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    const int warp_row =                                                  \
        (warp / FLYWEIGHT_MMQ_TOKEN_WARPS) * (FLYWEIGHT_MMQ_ROW_FRAGS * 16);  \
    const int warp_token =                                                \
        (warp % FLYWEIGHT_MMQ_TOKEN_WARPS) * (FLYWEIGHT_MMQ_TOKEN_FRAGS * 8); \
    const int quad = lane >> 2;                                           \
    const int slot = lane & 3;                                            \
    float acc[FLYWEIGHT_MMQ_ROW_FRAGS][FLYWEIGHT_MMQ_TOKEN_FRAGS][4];         \
    _Pragma("unroll")                                                     \
    for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf)                    \
        _Pragma("unroll")                                                 \
        for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf)              \
            _Pragma("unroll")                                             \
            for (int i = 0; i < 4; ++i) acc[rf][tf][i] = 0.0f;            \
    for (int base = 0; base < groups_per_row; base += FLYWEIGHT_MMQ_GROUPS) {    \
        __syncthreads();                                                       \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {     \
            const int r = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - r * FLYWEIGHT_MMQ_GROUPS;                          \
            float low = 0.0f, high = 0.0f;                                     \
            /* The two k16 halves are adjacent units, so this is still the    */\
            /* eight contiguous ints every decoder writes.                    */\
            int* const decoded = (int*)&w_units[r][g * 2];                     \
            if (row_base + r < output_size && base + g < groups_per_row) {     \
                decode_fn(packed + (long long)(row_base + r)                   \
                              * blocks_per_row * stride,                       \
                          base + g, decoded, &low, &high);                     \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 8; ++k) decoded[k] = 0;                    \
            }                                                                  \
            w_low[r][g] = low;                                                 \
            w_high[r][g] = high;                                               \
        }                                                                      \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MMQ_TOKENS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {   \
            const int t = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - t * FLYWEIGHT_MMQ_GROUPS;                          \
            if (t < rows && base + g < groups_per_row) {                       \
                const int4* source = (const int4*)(                            \
                    vectors + (long long)t * input_size                        \
                    + (long long)(base + g) * 32);                             \
                a_units[t][g * 2] = source[0];                                 \
                a_units[t][g * 2 + 1] = source[1];                             \
                a_scale[t][g] = __half2float(                                  \
                    vector_scales[(long long)t * scale_stride + base + g]);    \
            } else {                                                           \
                a_units[t][g * 2] = make_int4(0, 0, 0, 0);                     \
                a_units[t][g * 2 + 1] = make_int4(0, 0, 0, 0);                 \
                a_scale[t][g] = 0.0f;                                          \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
        _Pragma("unroll")                                                 \
        for (int g = 0; g < FLYWEIGHT_MMQ_GROUPS; ++g) {                    \
            /* Activation fragment and its two output-column scales, out */\
            /* of the row loop: every row fragment reuses them. Scalar,  */\
            /* not ldmatrix -- see the header comment.                   */\
            int a_low[FLYWEIGHT_MMQ_TOKEN_FRAGS];                           \
            int a_high[FLYWEIGHT_MMQ_TOKEN_FRAGS];                          \
            float a_s0[FLYWEIGHT_MMQ_TOKEN_FRAGS];                          \
            float a_s1[FLYWEIGHT_MMQ_TOKEN_FRAGS];                          \
            _Pragma("unroll")                                             \
            for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf) {        \
                const int tb = warp_token + tf * 8;                       \
                a_low[tf] = ((const int*)&a_units[tb + quad][g * 2])[slot];\
                a_high[tf] =                                              \
                    ((const int*)&a_units[tb + quad][g * 2 + 1])[slot];   \
                a_s0[tf] = a_scale[tb + slot * 2][g];                     \
                a_s1[tf] = a_scale[tb + slot * 2 + 1][g];                 \
            }                                                             \
            _Pragma("unroll")                                             \
            for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf) {          \
                const int rb = warp_row + rf * 16;                        \
                /* Weight fragment and its two output-row scales, loaded */\
                /* once and reused across every token fragment. One      */\
                /* ldmatrix per k16 half: its two tiles are the two row  */\
                /* halves the MMA wants, so lane l hands it row l & 15.  */\
                int frag_low[2], frag_high[2];                            \
                ldmatrix_x2_b16(                                          \
                    frag_low, &w_units[rb + (lane & 15)][g * 2]);         \
                ldmatrix_x2_b16(                                          \
                    frag_high, &w_units[rb + (lane & 15)][g * 2 + 1]);    \
                const float wl0 = w_low[rb + quad][g];                    \
                const float wl1 = w_low[rb + quad + 8][g];                \
                const float wh0 = w_high[rb + quad][g];                   \
                const float wh1 = w_high[rb + quad + 8][g];               \
                _Pragma("unroll")                                         \
                for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf) {    \
                    int low_dot[4] = {0, 0, 0, 0};                        \
                    int high_dot[4] = {0, 0, 0, 0};                       \
                    mma_m16n8k16_s8(low_dot, frag_low, a_low[tf]);        \
                    mma_m16n8k16_s8(high_dot, frag_high, a_high[tf]);     \
                    _Pragma("unroll")                                     \
                    for (int item = 0; item < 4; ++item) {                \
                        const float wl = (item < 2) ? wl0 : wl1;          \
                        const float wh = (item < 2) ? wh0 : wh1;          \
                        const float as = (item & 1) ? a_s1[tf] : a_s0[tf];\
                        acc[rf][tf][item] += ((float)low_dot[item] * wl   \
                            + (float)high_dot[item] * wh) * as;           \
                    }                                                     \
                }                                                         \
            }                                                             \
        }                                                                 \
    }                                                                          \
    _Pragma("unroll")                                                     \
    for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf)                    \
        _Pragma("unroll")                                                 \
        for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf)              \
            _Pragma("unroll")                                             \
            for (int item = 0; item < 4; ++item) {                        \
                const int r = row_base + warp_row + rf * 16               \
                    + ((item < 2) ? quad : quad + 8);                     \
                const int t = warp_token + tf * 8 + slot * 2 + (item & 1);\
                if (r < output_size && t < rows)                          \
                    outputs[(long long)t * output_size + r] =             \
                        acc[rf][tf][item];                                \
            }                                                             \
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// The two-scale kernel at one token fragment per warp (a 32-token tile) for
// a chunk's rows past its last full tile; see FLYWEIGHT_Q8_MMQ_ONE_N.
#define FLYWEIGHT_Q8_MMQ_N(name, decode_fn, stride)                                \
/* The bound caps registers at what the block's thread count leaves: 255 at  */\
/* the default 256 threads (no change), 128 at the wide shape's 512, which   */\
/* is what makes 16 warps launchable at all. The CPU shim defines this away. */\
extern "C" __global__                                                          \
__launch_bounds__(FLYWEIGHT_MMQ_ROW_WARPS * FLYWEIGHT_MMQ_TOKEN_WARPS * 32,        \
                  FLYWEIGHT_MMQ_MIN_BLOCKS)                                     \
void name(                                                                     \
    const unsigned char* packed, const signed char* vectors,                   \
    const __half* vector_scales, float* outputs,                               \
    const int input_size, const int output_size,                               \
    const int rows_total, const int scale_stride                               \
) {                                                                            \
    const int row_base = blockIdx.x * FLYWEIGHT_MMQ_ROWS;                        \
    if (row_base >= output_size) return;                                       \
    /* grid.y batches tokens in tiles: a launch may carry every row of a     */\
    /* GEMM instead of one tile, which fills the GPU on the diffusion tower's */\
    /* 4096-row batches. With grid.y == 1 this is exactly the old kernel.    */\
    const int token_base = blockIdx.y * (FLYWEIGHT_MMQ_TOKEN_WARPS * 8);                    \
    if (token_base >= rows_total) return;                                      \
    const int rows = min((FLYWEIGHT_MMQ_TOKEN_WARPS * 8), rows_total - token_base);         \
    vectors += (long long)token_base * input_size;                             \
    vector_scales += (long long)token_base * scale_stride;                     \
    outputs += (long long)token_base * output_size;                            \
    const int blocks_per_row = input_size >> 8;                                \
    const int groups_per_row = blocks_per_row << 3;                            \
    /* Staged in 16-byte units -- one k16 half of one (row, group), which is */\
    /* one ldmatrix row. See FLYWEIGHT_MMQ_ROW_UNITS for the padding.          */\
    __shared__ int4 w_units[FLYWEIGHT_MMQ_ROWS][FLYWEIGHT_MMQ_ROW_UNITS];          \
    __shared__ float w_low[FLYWEIGHT_MMQ_ROWS][FLYWEIGHT_MMQ_GROUPS];              \
    __shared__ float w_high[FLYWEIGHT_MMQ_ROWS][FLYWEIGHT_MMQ_GROUPS];             \
    __shared__ int4 a_units[(FLYWEIGHT_MMQ_TOKEN_WARPS * 8)][FLYWEIGHT_MMQ_ROW_UNITS];        \
    __shared__ float a_scale[(FLYWEIGHT_MMQ_TOKEN_WARPS * 8)][FLYWEIGHT_MMQ_GROUPS];          \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    const int warp_row =                                                  \
        (warp / FLYWEIGHT_MMQ_TOKEN_WARPS) * (FLYWEIGHT_MMQ_ROW_FRAGS * 16);  \
    const int warp_token =                                                \
        (warp % FLYWEIGHT_MMQ_TOKEN_WARPS) * (1 * 8); \
    const int quad = lane >> 2;                                           \
    const int slot = lane & 3;                                            \
    float acc[FLYWEIGHT_MMQ_ROW_FRAGS][1][4];         \
    _Pragma("unroll")                                                     \
    for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf)                    \
        _Pragma("unroll")                                                 \
        for (int tf = 0; tf < 1; ++tf)              \
            _Pragma("unroll")                                             \
            for (int i = 0; i < 4; ++i) acc[rf][tf][i] = 0.0f;            \
    for (int base = 0; base < groups_per_row; base += FLYWEIGHT_MMQ_GROUPS) {    \
        __syncthreads();                                                       \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {     \
            const int r = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - r * FLYWEIGHT_MMQ_GROUPS;                          \
            float low = 0.0f, high = 0.0f;                                     \
            /* The two k16 halves are adjacent units, so this is still the    */\
            /* eight contiguous ints every decoder writes.                    */\
            int* const decoded = (int*)&w_units[r][g * 2];                     \
            if (row_base + r < output_size && base + g < groups_per_row) {     \
                decode_fn(packed + (long long)(row_base + r)                   \
                              * blocks_per_row * stride,                       \
                          base + g, decoded, &low, &high);                     \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 8; ++k) decoded[k] = 0;                    \
            }                                                                  \
            w_low[r][g] = low;                                                 \
            w_high[r][g] = high;                                               \
        }                                                                      \
        for (int i = threadIdx.x;                                              \
             i < (FLYWEIGHT_MMQ_TOKEN_WARPS * 8) * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {   \
            const int t = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - t * FLYWEIGHT_MMQ_GROUPS;                          \
            if (t < rows && base + g < groups_per_row) {                       \
                const int4* source = (const int4*)(                            \
                    vectors + (long long)t * input_size                        \
                    + (long long)(base + g) * 32);                             \
                a_units[t][g * 2] = source[0];                                 \
                a_units[t][g * 2 + 1] = source[1];                             \
                a_scale[t][g] = __half2float(                                  \
                    vector_scales[(long long)t * scale_stride + base + g]);    \
            } else {                                                           \
                a_units[t][g * 2] = make_int4(0, 0, 0, 0);                     \
                a_units[t][g * 2 + 1] = make_int4(0, 0, 0, 0);                 \
                a_scale[t][g] = 0.0f;                                          \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
        _Pragma("unroll")                                                 \
        for (int g = 0; g < FLYWEIGHT_MMQ_GROUPS; ++g) {                    \
            /* Activation fragment and its two output-column scales, out */\
            /* of the row loop: every row fragment reuses them. Scalar,  */\
            /* not ldmatrix -- see the header comment.                   */\
            int a_low[1];                           \
            int a_high[1];                          \
            float a_s0[1];                          \
            float a_s1[1];                          \
            _Pragma("unroll")                                             \
            for (int tf = 0; tf < 1; ++tf) {        \
                const int tb = warp_token + tf * 8;                       \
                a_low[tf] = ((const int*)&a_units[tb + quad][g * 2])[slot];\
                a_high[tf] =                                              \
                    ((const int*)&a_units[tb + quad][g * 2 + 1])[slot];   \
                a_s0[tf] = a_scale[tb + slot * 2][g];                     \
                a_s1[tf] = a_scale[tb + slot * 2 + 1][g];                 \
            }                                                             \
            _Pragma("unroll")                                             \
            for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf) {          \
                const int rb = warp_row + rf * 16;                        \
                /* Weight fragment and its two output-row scales, loaded */\
                /* once and reused across every token fragment. One      */\
                /* ldmatrix per k16 half: its two tiles are the two row  */\
                /* halves the MMA wants, so lane l hands it row l & 15.  */\
                int frag_low[2], frag_high[2];                            \
                ldmatrix_x2_b16(                                          \
                    frag_low, &w_units[rb + (lane & 15)][g * 2]);         \
                ldmatrix_x2_b16(                                          \
                    frag_high, &w_units[rb + (lane & 15)][g * 2 + 1]);    \
                const float wl0 = w_low[rb + quad][g];                    \
                const float wl1 = w_low[rb + quad + 8][g];                \
                const float wh0 = w_high[rb + quad][g];                   \
                const float wh1 = w_high[rb + quad + 8][g];               \
                _Pragma("unroll")                                         \
                for (int tf = 0; tf < 1; ++tf) {    \
                    int low_dot[4] = {0, 0, 0, 0};                        \
                    int high_dot[4] = {0, 0, 0, 0};                       \
                    mma_m16n8k16_s8(low_dot, frag_low, a_low[tf]);        \
                    mma_m16n8k16_s8(high_dot, frag_high, a_high[tf]);     \
                    _Pragma("unroll")                                     \
                    for (int item = 0; item < 4; ++item) {                \
                        const float wl = (item < 2) ? wl0 : wl1;          \
                        const float wh = (item < 2) ? wh0 : wh1;          \
                        const float as = (item & 1) ? a_s1[tf] : a_s0[tf];\
                        acc[rf][tf][item] += ((float)low_dot[item] * wl   \
                            + (float)high_dot[item] * wh) * as;           \
                    }                                                     \
                }                                                         \
            }                                                             \
        }                                                                 \
    }                                                                          \
    _Pragma("unroll")                                                     \
    for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf)                    \
        _Pragma("unroll")                                                 \
        for (int tf = 0; tf < 1; ++tf)              \
            _Pragma("unroll")                                             \
            for (int item = 0; item < 4; ++item) {                        \
                const int r = row_base + warp_row + rf * 16               \
                    + ((item < 2) ? quad : quad + 8);                     \
                const int t = warp_token + tf * 8 + slot * 2 + (item & 1);\
                if (r < output_size && t < rows)                          \
                    outputs[(long long)t * output_size + r] =             \
                        acc[rf][tf][item];                                \
            }                                                             \
}


)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// The single-scale, double-buffered twin of FLYWEIGHT_Q8_MMQ, for families whose decoder gives
// both k16 halves of a 32-group the same scale (IQ2_XXS, IQ3_XXS, IQ3_S,
// IQ4_XS, IQ1_S, Q8_0). The two-scale fold above was the kernel's bound, not the
// MMAs or the decode: per fragment pair and group it spent ~28 scalar float
// ops against two tensor-core instructions. Here the halves accumulate in
// one int32 and the scale product is applied once per output. Results differ
// from the two-scale kernel only in float rounding order.
#define FLYWEIGHT_Q8_MMQ_ONE(name, decode_fn, stride)                            \
    FLYWEIGHT_Q8_MMQ_ONE_SHAPED(name, decode_fn, stride, 8, 3)
/* `block_shift` / `group_shift` as in FLYWEIGHT_Q8_MMQ_ROUTED: (8, 3) for a  */
/* 256-element super-block of eight groups, (5, 0) for a flat 32-element     */
/* block, which lets Q8_0 rows that are a multiple of 32 but not 256 (the    */
/* qwen4exp hyper-connection 320- and 640-wide projections) use the MMQ.     */
#define FLYWEIGHT_Q8_MMQ_ONE_SHAPED(name, decode_fn, stride, block_shift, group_shift)\
extern "C" __global__                                                          \
__launch_bounds__(FLYWEIGHT_MMQ_ROW_WARPS * FLYWEIGHT_MMQ_TOKEN_WARPS * 32,        \
                  FLYWEIGHT_MMQ_MIN_BLOCKS)                                     \
void name(                                                                     \
    const unsigned char* packed, const signed char* vectors,                   \
    const __half* vector_scales, float* outputs,                               \
    const int input_size, const int output_size,                               \
    const int rows_total, const int scale_stride                               \
) {                                                                            \
    const int row_base = blockIdx.x * FLYWEIGHT_MMQ_ROWS;                        \
    if (row_base >= output_size) return;                                       \
    const int token_base = blockIdx.y * FLYWEIGHT_MMQ_TOKENS;                    \
    if (token_base >= rows_total) return;                                      \
    const int rows = min(FLYWEIGHT_MMQ_TOKENS, rows_total - token_base);         \
    vectors += (long long)token_base * input_size;                             \
    vector_scales += (long long)token_base * scale_stride;                     \
    outputs += (long long)token_base * output_size;                            \
    const int blocks_per_row = input_size >> (block_shift);                    \
    const int groups_per_row = blocks_per_row << (group_shift);                \
    /* Two copies of the tile in dynamic shared memory (sized by the host   */\
    /* from the same shape: qwen_mmq_dynamic_shared). Staging step s+1 into */\
    /* one copy while the MMAs read the other needs one barrier per step    */\
    /* instead of two, and lets a warp still waiting on its loads overlap   */\
    /* a warp already on the tensor pipe. The layout: weight units, then    */\
    /* activation units, then the two scale arrays, each [2][...].          */\
    extern __shared__ int4 mmq_dynamic[];                                      \
    typedef int4 WUnits[FLYWEIGHT_MMQ_ROWS][FLYWEIGHT_MMQ_ROW_UNITS];             \
    typedef int4 AUnits[FLYWEIGHT_MMQ_TOKENS][FLYWEIGHT_MMQ_ROW_UNITS];           \
    typedef float WLow[FLYWEIGHT_MMQ_ROWS][FLYWEIGHT_MMQ_GROUPS];                 \
    typedef float AScale[FLYWEIGHT_MMQ_TOKENS][FLYWEIGHT_MMQ_GROUPS];             \
    WUnits* w_units = (WUnits*)mmq_dynamic;                                     \
    AUnits* a_units = (AUnits*)(mmq_dynamic                                     \
        + 2 * FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_ROW_UNITS);                       \
    WLow* w_low = (WLow*)(mmq_dynamic                                           \
        + 2 * FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_ROW_UNITS                         \
        + 2 * FLYWEIGHT_MMQ_TOKENS * FLYWEIGHT_MMQ_ROW_UNITS);                     \
    AScale* a_scale = (AScale*)((float*)w_low                                   \
        + 2 * FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_GROUPS);                          \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    const int warp_row =                                                  \
        (warp / FLYWEIGHT_MMQ_TOKEN_WARPS) * (FLYWEIGHT_MMQ_ROW_FRAGS * 16);  \
    const int warp_token =                                                \
        (warp % FLYWEIGHT_MMQ_TOKEN_WARPS) * (FLYWEIGHT_MMQ_TOKEN_FRAGS * 8); \
    const int quad = lane >> 2;                                           \
    const int slot = lane & 3;                                            \
    float acc[FLYWEIGHT_MMQ_ROW_FRAGS][FLYWEIGHT_MMQ_TOKEN_FRAGS][4];         \
    _Pragma("unroll")                                                     \
    for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf)                    \
        _Pragma("unroll")                                                 \
        for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf)              \
            _Pragma("unroll")                                             \
            for (int i = 0; i < 4; ++i) acc[rf][tf][i] = 0.0f;            \
    auto stage = [&](const int base, const int buf) {                          \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {     \
            const int r = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - r * FLYWEIGHT_MMQ_GROUPS;                          \
            float low = 0.0f, high = 0.0f;                                     \
            int* const decoded = (int*)&w_units[buf][r][g * 2];                \
            if (row_base + r < output_size && base + g < groups_per_row) {     \
                decode_fn(packed + (long long)(row_base + r)                   \
                              * blocks_per_row * stride,                       \
                          base + g, decoded, &low, &high);                     \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 8; ++k) decoded[k] = 0;                    \
            }                                                                  \
            w_low[buf][r][g] = low;                                            \
        }                                                                      \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MMQ_TOKENS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {   \
            const int t = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - t * FLYWEIGHT_MMQ_GROUPS;                          \
            if (t < rows && base + g < groups_per_row) {                       \
                const int4* source = (const int4*)(                            \
                    vectors + (long long)t * input_size                        \
                    + (long long)(base + g) * 32);                             \
                a_units[buf][t][g * 2] = source[0];                            \
                a_units[buf][t][g * 2 + 1] = source[1];                        \
                a_scale[buf][t][g] = __half2float(                             \
                    vector_scales[(long long)t * scale_stride + base + g]);    \
            } else {                                                           \
                a_units[buf][t][g * 2] = make_int4(0, 0, 0, 0);                \
                a_units[buf][t][g * 2 + 1] = make_int4(0, 0, 0, 0);            \
                a_scale[buf][t][g] = 0.0f;                                     \
            }                                                                  \
        }                                                                      \
    };                                                                         \
    stage(0, 0);                                                               \
    __syncthreads();                                                           \
    int buf = 0;                                                               \
    for (int base = 0; base < groups_per_row;                                  \
         base += FLYWEIGHT_MMQ_GROUPS, buf ^= 1) {                               \
        /* Next step's tile goes into the other copy while this one is read. */\
        if (base + FLYWEIGHT_MMQ_GROUPS < groups_per_row)                      \
            stage(base + FLYWEIGHT_MMQ_GROUPS, buf ^ 1);                       \
        _Pragma("unroll")                                                 \
        for (int g = 0; g < FLYWEIGHT_MMQ_GROUPS; ++g) {                    \
            int a_low[FLYWEIGHT_MMQ_TOKEN_FRAGS];                           \
            int a_high[FLYWEIGHT_MMQ_TOKEN_FRAGS];                          \
            float a_s0[FLYWEIGHT_MMQ_TOKEN_FRAGS];                          \
            float a_s1[FLYWEIGHT_MMQ_TOKEN_FRAGS];                          \
            _Pragma("unroll")                                             \
            for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf) {        \
                const int tb = warp_token + tf * 8;                       \
                a_low[tf] = ((const int*)&a_units[buf][tb + quad][g * 2])[slot];\
                a_high[tf] =                                              \
                    ((const int*)&a_units[buf][tb + quad][g * 2 + 1])[slot];\
                a_s0[tf] = a_scale[buf][tb + slot * 2][g];                \
                a_s1[tf] = a_scale[buf][tb + slot * 2 + 1][g];            \
            }                                                             \
            _Pragma("unroll")                                             \
            for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf) {          \
                const int rb = warp_row + rf * 16;                        \
                int frag_low[2], frag_high[2];                            \
                ldmatrix_x2_b16(                                          \
                    frag_low, &w_units[buf][rb + (lane & 15)][g * 2]);    \
                ldmatrix_x2_b16(                                          \
                    frag_high, &w_units[buf][rb + (lane & 15)][g * 2 + 1]);\
                const float wl0 = w_low[buf][rb + quad][g];               \
                const float wl1 = w_low[buf][rb + quad + 8][g];           \
                _Pragma("unroll")                                         \
                for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf) {    \
                    int dot[4] = {0, 0, 0, 0};                            \
                    mma_m16n8k32_s8(dot, frag_low, frag_high,             \
                                    a_low[tf], a_high[tf]);               \
                    acc[rf][tf][0] += (float)dot[0] * (wl0 * a_s0[tf]);   \
                    acc[rf][tf][1] += (float)dot[1] * (wl0 * a_s1[tf]);   \
                    acc[rf][tf][2] += (float)dot[2] * (wl1 * a_s0[tf]);   \
                    acc[rf][tf][3] += (float)dot[3] * (wl1 * a_s1[tf]);   \
                }                                                         \
            }                                                             \
        }                                                                 \
        __syncthreads();                                                       \
    }                                                                          \
    _Pragma("unroll")                                                     \
    for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf)                    \
        _Pragma("unroll")                                                 \
        for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf)              \
            _Pragma("unroll")                                             \
            for (int item = 0; item < 4; ++item) {                        \
                const int r = row_base + warp_row + rf * 16               \
                    + ((item < 2) ? quad : quad + 8);                     \
                const int t = warp_token + tf * 8 + slot * 2 + (item & 1);\
                if (r < output_size && t < rows)                          \
                    outputs[(long long)t * output_size + r] =             \
                        acc[rf][tf][item];                                \
            }                                                             \
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// FLYWEIGHT_Q8_MMQ_ONE for the K-quants whose 32-group carries one scale and
// one minimum (Q4_K, Q5_K): w = scale * q - offset, so a group's dot is
// scale * (q . a) - offset * sum(a). The sums are staged beside the
// activations, pre-multiplied by the activation scale, which turns the
// minimum into one FMA per accumulator. FLYWEIGHT_Q8_MMQ_MIN computes the same
// sum on a 32x64 k16 tile without ldmatrix or double buffering; this one is
// the 128x128 k32 tile. Results differ only in float rounding order (the two
// k16 halves fold into one int32 before scaling). The host adds the two extra
// arrays to the dynamic shared size (qwen_mmq_dynamic_shared).
#define FLYWEIGHT_Q8_MMQ_ONE_MIN(name, decode_fn, stride)                        \
extern "C" __global__                                                          \
__launch_bounds__(FLYWEIGHT_MMQ_ROW_WARPS * FLYWEIGHT_MMQ_TOKEN_WARPS * 32,        \
                  FLYWEIGHT_MMQ_MIN_BLOCKS)                                     \
void name(                                                                     \
    const unsigned char* packed, const signed char* vectors,                   \
    const __half* vector_scales, float* outputs,                               \
    const int input_size, const int output_size,                               \
    const int rows_total, const int scale_stride                               \
) {                                                                            \
    const int row_base = blockIdx.x * FLYWEIGHT_MMQ_ROWS;                        \
    if (row_base >= output_size) return;                                       \
    const int token_base = blockIdx.y * FLYWEIGHT_MMQ_TOKENS;                    \
    if (token_base >= rows_total) return;                                      \
    const int rows = min(FLYWEIGHT_MMQ_TOKENS, rows_total - token_base);         \
    vectors += (long long)token_base * input_size;                             \
    vector_scales += (long long)token_base * scale_stride;                     \
    outputs += (long long)token_base * output_size;                            \
    const int blocks_per_row = input_size >> 8;                               \
    const int groups_per_row = blocks_per_row << 3;                            \
    /* Two copies of the tile in dynamic shared memory (sized by the host   */\
    /* from the same shape: qwen_mmq_dynamic_shared). Staging step s+1 into */\
    /* one copy while the MMAs read the other needs one barrier per step    */\
    /* instead of two, and lets a warp still waiting on its loads overlap   */\
    /* a warp already on the tensor pipe. The layout: weight units, then    */\
    /* activation units, then the two scale arrays, each [2][...].          */\
    extern __shared__ int4 mmq_dynamic[];                                      \
    typedef int4 WUnits[FLYWEIGHT_MMQ_ROWS][FLYWEIGHT_MMQ_ROW_UNITS];             \
    typedef int4 AUnits[FLYWEIGHT_MMQ_TOKENS][FLYWEIGHT_MMQ_ROW_UNITS];           \
    typedef float WLow[FLYWEIGHT_MMQ_ROWS][FLYWEIGHT_MMQ_GROUPS];                 \
    typedef float AScale[FLYWEIGHT_MMQ_TOKENS][FLYWEIGHT_MMQ_GROUPS];             \
    WUnits* w_units = (WUnits*)mmq_dynamic;                                     \
    AUnits* a_units = (AUnits*)(mmq_dynamic                                     \
        + 2 * FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_ROW_UNITS);                       \
    WLow* w_low = (WLow*)(mmq_dynamic                                           \
        + 2 * FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_ROW_UNITS                         \
        + 2 * FLYWEIGHT_MMQ_TOKENS * FLYWEIGHT_MMQ_ROW_UNITS);                     \
    AScale* a_scale = (AScale*)((float*)w_low                                   \
        + 2 * FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_GROUPS);                          \
    /* Past the plain tile: each (row, group)'s minimum offset and each     */\
    /* (token, group)'s activation sum, already times its scale.            */\
    WLow* w_off = (WLow*)((float*)a_scale                                       \
        + 2 * FLYWEIGHT_MMQ_TOKENS * FLYWEIGHT_MMQ_GROUPS);                        \
    AScale* a_sum = (AScale*)((float*)w_off                                     \
        + 2 * FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_GROUPS);                          \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    const int warp_row =                                                  \
        (warp / FLYWEIGHT_MMQ_TOKEN_WARPS) * (FLYWEIGHT_MMQ_ROW_FRAGS * 16);  \
    const int warp_token =                                                \
        (warp % FLYWEIGHT_MMQ_TOKEN_WARPS) * (FLYWEIGHT_MMQ_TOKEN_FRAGS * 8); \
    const int quad = lane >> 2;                                           \
    const int slot = lane & 3;                                            \
    float acc[FLYWEIGHT_MMQ_ROW_FRAGS][FLYWEIGHT_MMQ_TOKEN_FRAGS][4];         \
    _Pragma("unroll")                                                     \
    for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf)                    \
        _Pragma("unroll")                                                 \
        for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf)              \
            _Pragma("unroll")                                             \
            for (int i = 0; i < 4; ++i) acc[rf][tf][i] = 0.0f;            \
    auto stage = [&](const int base, const int buf) {                          \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {     \
            const int r = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - r * FLYWEIGHT_MMQ_GROUPS;                          \
            float low = 0.0f, high = 0.0f, off_low = 0.0f, off_high = 0.0f;    \
            int* const decoded = (int*)&w_units[buf][r][g * 2];                \
            if (row_base + r < output_size && base + g < groups_per_row) {     \
                decode_fn(packed + (long long)(row_base + r)                   \
                              * blocks_per_row * stride,                       \
                          base + g, decoded, &low, &high,                      \
                          &off_low, &off_high);                                \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 8; ++k) decoded[k] = 0;                    \
            }                                                                  \
            w_low[buf][r][g] = low;                                            \
            w_off[buf][r][g] = off_low;                                        \
        }                                                                      \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MMQ_TOKENS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {   \
            const int t = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - t * FLYWEIGHT_MMQ_GROUPS;                          \
            if (t < rows && base + g < groups_per_row) {                       \
                const int4* source = (const int4*)(                            \
                    vectors + (long long)t * input_size                        \
                    + (long long)(base + g) * 32);                             \
                const int4 first = source[0], second = source[1];              \
                a_units[buf][t][g * 2] = first;                                \
                a_units[buf][t][g * 2 + 1] = second;                           \
                int sum = 0;                                                   \
                sum = __dp4a(0x01010101, first.x, sum);                        \
                sum = __dp4a(0x01010101, first.y, sum);                        \
                sum = __dp4a(0x01010101, first.z, sum);                        \
                sum = __dp4a(0x01010101, first.w, sum);                        \
                sum = __dp4a(0x01010101, second.x, sum);                       \
                sum = __dp4a(0x01010101, second.y, sum);                       \
                sum = __dp4a(0x01010101, second.z, sum);                       \
                sum = __dp4a(0x01010101, second.w, sum);                       \
                const float scale = __half2float(                              \
                    vector_scales[(long long)t * scale_stride + base + g]);    \
                a_scale[buf][t][g] = scale;                                    \
                a_sum[buf][t][g] = (float)sum * scale;                         \
            } else {                                                           \
                a_units[buf][t][g * 2] = make_int4(0, 0, 0, 0);                \
                a_units[buf][t][g * 2 + 1] = make_int4(0, 0, 0, 0);            \
                a_scale[buf][t][g] = 0.0f;                                     \
                a_sum[buf][t][g] = 0.0f;                                       \
            }                                                                  \
        }                                                                      \
    };                                                                         \
    stage(0, 0);                                                               \
    __syncthreads();                                                           \
    int buf = 0;                                                               \
    for (int base = 0; base < groups_per_row;                                  \
         base += FLYWEIGHT_MMQ_GROUPS, buf ^= 1) {                               \
        /* Next step's tile goes into the other copy while this one is read. */\
        if (base + FLYWEIGHT_MMQ_GROUPS < groups_per_row)                      \
            stage(base + FLYWEIGHT_MMQ_GROUPS, buf ^ 1);                       \
        _Pragma("unroll")                                                 \
        for (int g = 0; g < FLYWEIGHT_MMQ_GROUPS; ++g) {                    \
            int a_low[FLYWEIGHT_MMQ_TOKEN_FRAGS];                           \
            int a_high[FLYWEIGHT_MMQ_TOKEN_FRAGS];                          \
            float a_s0[FLYWEIGHT_MMQ_TOKEN_FRAGS];                          \
            float a_s1[FLYWEIGHT_MMQ_TOKEN_FRAGS];                          \
            float a_m0[FLYWEIGHT_MMQ_TOKEN_FRAGS];                          \
            float a_m1[FLYWEIGHT_MMQ_TOKEN_FRAGS];                          \
            _Pragma("unroll")                                             \
            for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf) {        \
                const int tb = warp_token + tf * 8;                       \
                a_low[tf] = ((const int*)&a_units[buf][tb + quad][g * 2])[slot];\
                a_high[tf] =                                              \
                    ((const int*)&a_units[buf][tb + quad][g * 2 + 1])[slot];\
                a_s0[tf] = a_scale[buf][tb + slot * 2][g];                \
                a_s1[tf] = a_scale[buf][tb + slot * 2 + 1][g];            \
                a_m0[tf] = a_sum[buf][tb + slot * 2][g];                  \
                a_m1[tf] = a_sum[buf][tb + slot * 2 + 1][g];              \
            }                                                             \
            _Pragma("unroll")                                             \
            for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf) {          \
                const int rb = warp_row + rf * 16;                        \
                int frag_low[2], frag_high[2];                            \
                ldmatrix_x2_b16(                                          \
                    frag_low, &w_units[buf][rb + (lane & 15)][g * 2]);    \
                ldmatrix_x2_b16(                                          \
                    frag_high, &w_units[buf][rb + (lane & 15)][g * 2 + 1]);\
                const float wl0 = w_low[buf][rb + quad][g];               \
                const float wl1 = w_low[buf][rb + quad + 8][g];           \
                const float wo0 = w_off[buf][rb + quad][g];               \
                const float wo1 = w_off[buf][rb + quad + 8][g];           \
                _Pragma("unroll")                                         \
                for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf) {    \
                    int dot[4] = {0, 0, 0, 0};                            \
                    mma_m16n8k32_s8(dot, frag_low, frag_high,             \
                                    a_low[tf], a_high[tf]);               \
                    acc[rf][tf][0] += (float)dot[0] * (wl0 * a_s0[tf])    \
                        - wo0 * a_m0[tf];                                 \
                    acc[rf][tf][1] += (float)dot[1] * (wl0 * a_s1[tf])    \
                        - wo0 * a_m1[tf];                                 \
                    acc[rf][tf][2] += (float)dot[2] * (wl1 * a_s0[tf])    \
                        - wo1 * a_m0[tf];                                 \
                    acc[rf][tf][3] += (float)dot[3] * (wl1 * a_s1[tf])    \
                        - wo1 * a_m1[tf];                                 \
                }                                                         \
            }                                                             \
        }                                                                 \
        __syncthreads();                                                       \
    }                                                                          \
    _Pragma("unroll")                                                     \
    for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf)                    \
        _Pragma("unroll")                                                 \
        for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf)              \
            _Pragma("unroll")                                             \
            for (int item = 0; item < 4; ++item) {                        \
                const int r = row_base + warp_row + rf * 16               \
                    + ((item < 2) ? quad : quad + 8);                     \
                const int t = warp_token + tf * 8 + slot * 2 + (item & 1);\
                if (r < output_size && t < rows)                          \
                    outputs[(long long)t * output_size + r] =             \
                        acc[rf][tf][item];                                \
            }                                                             \
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// The same kernel with a per-block shared copy of the decoder's codebook.
#define FLYWEIGHT_Q8_MMQ_ONE_T(name, decode_fn, stride, table_fn, table_bytes)                            \
extern "C" __global__                                                          \
__launch_bounds__(FLYWEIGHT_MMQ_ROW_WARPS * FLYWEIGHT_MMQ_TOKEN_WARPS * 32,        \
                  FLYWEIGHT_MMQ_MIN_BLOCKS)                                     \
void name(                                                                     \
    const unsigned char* packed, const signed char* vectors,                   \
    const __half* vector_scales, float* outputs,                               \
    const int input_size, const int output_size,                               \
    const int rows_total, const int scale_stride                               \
) {                                                                            \
    const int row_base = blockIdx.x * FLYWEIGHT_MMQ_ROWS;                        \
    if (row_base >= output_size) return;                                       \
    const int token_base = blockIdx.y * FLYWEIGHT_MMQ_TOKENS;                    \
    if (token_base >= rows_total) return;                                      \
    const int rows = min(FLYWEIGHT_MMQ_TOKENS, rows_total - token_base);         \
    vectors += (long long)token_base * input_size;                             \
    vector_scales += (long long)token_base * scale_stride;                     \
    outputs += (long long)token_base * output_size;                            \
    const int blocks_per_row = input_size >> 8;                                \
    const int groups_per_row = blocks_per_row << 3;                            \
    /* Two copies of the tile in dynamic shared memory (sized by the host   */\
    /* from the same shape: qwen_mmq_dynamic_shared). Staging step s+1 into */\
    /* one copy while the MMAs read the other needs one barrier per step    */\
    /* instead of two, and lets a warp still waiting on its loads overlap   */\
    /* a warp already on the tensor pipe. The layout: weight units, then    */\
    /* activation units, then the two scale arrays, each [2][...].          */\
    extern __shared__ int4 mmq_dynamic[];                                      \
    typedef int4 WUnits[FLYWEIGHT_MMQ_ROWS][FLYWEIGHT_MMQ_ROW_UNITS];             \
    typedef int4 AUnits[FLYWEIGHT_MMQ_TOKENS][FLYWEIGHT_MMQ_ROW_UNITS];           \
    typedef float WLow[FLYWEIGHT_MMQ_ROWS][FLYWEIGHT_MMQ_GROUPS];                 \
    typedef float AScale[FLYWEIGHT_MMQ_TOKENS][FLYWEIGHT_MMQ_GROUPS];             \
    WUnits* w_units = (WUnits*)mmq_dynamic;                                     \
    AUnits* a_units = (AUnits*)(mmq_dynamic                                     \
        + 2 * FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_ROW_UNITS);                       \
    WLow* w_low = (WLow*)(mmq_dynamic                                           \
        + 2 * FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_ROW_UNITS                         \
        + 2 * FLYWEIGHT_MMQ_TOKENS * FLYWEIGHT_MMQ_ROW_UNITS);                     \
    AScale* a_scale = (AScale*)((float*)w_low                                   \
        + 2 * FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_GROUPS);                          \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    const int warp_row =                                                  \
        (warp / FLYWEIGHT_MMQ_TOKEN_WARPS) * (FLYWEIGHT_MMQ_ROW_FRAGS * 16);  \
    const int warp_token =                                                \
        (warp % FLYWEIGHT_MMQ_TOKEN_WARPS) * (FLYWEIGHT_MMQ_TOKEN_FRAGS * 8); \
    const int quad = lane >> 2;                                           \
    const int slot = lane & 3;                                            \
    float acc[FLYWEIGHT_MMQ_ROW_FRAGS][FLYWEIGHT_MMQ_TOKEN_FRAGS][4];         \
    _Pragma("unroll")                                                     \
    for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf)                    \
        _Pragma("unroll")                                                 \
        for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf)              \
            _Pragma("unroll")                                             \
            for (int i = 0; i < 4; ++i) acc[rf][tf][i] = 0.0f;            \
    /* Per-block copy of the decoder's codebook (static shared, beside the */\
    /* dynamic tile).                                                       */\
    __shared__ unsigned long long mmq_table_words[((table_bytes) > 0 ? (table_bytes) : 16) / 8];\
    unsigned char* mmq_tables = (unsigned char*)mmq_table_words;              \
    auto stage = [&](const int base, const int buf) {                          \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {     \
            const int r = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - r * FLYWEIGHT_MMQ_GROUPS;                          \
            float low = 0.0f, high = 0.0f;                                     \
            int* const decoded = (int*)&w_units[buf][r][g * 2];                \
            if (row_base + r < output_size && base + g < groups_per_row) {     \
                decode_fn(packed + (long long)(row_base + r)                   \
                              * blocks_per_row * stride,                       \
                          base + g, decoded, &low, &high, mmq_tables);         \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 8; ++k) decoded[k] = 0;                    \
            }                                                                  \
            w_low[buf][r][g] = low;                                            \
        }                                                                      \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MMQ_TOKENS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {   \
            const int t = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - t * FLYWEIGHT_MMQ_GROUPS;                          \
            if (t < rows && base + g < groups_per_row) {                       \
                const int4* source = (const int4*)(                            \
                    vectors + (long long)t * input_size                        \
                    + (long long)(base + g) * 32);                             \
                a_units[buf][t][g * 2] = source[0];                            \
                a_units[buf][t][g * 2 + 1] = source[1];                        \
                a_scale[buf][t][g] = __half2float(                             \
                    vector_scales[(long long)t * scale_stride + base + g]);    \
            } else {                                                           \
                a_units[buf][t][g * 2] = make_int4(0, 0, 0, 0);                \
                a_units[buf][t][g * 2 + 1] = make_int4(0, 0, 0, 0);            \
                a_scale[buf][t][g] = 0.0f;                                     \
            }                                                                  \
        }                                                                      \
    };                                                                         \
    table_fn(mmq_tables);                                                      \
    __syncthreads();                                                           \
    stage(0, 0);                                                               \
    __syncthreads();                                                           \
    int buf = 0;                                                               \
    for (int base = 0; base < groups_per_row;                                  \
         base += FLYWEIGHT_MMQ_GROUPS, buf ^= 1) {                               \
        /* Next step's tile goes into the other copy while this one is read. */\
        if (base + FLYWEIGHT_MMQ_GROUPS < groups_per_row)                      \
            stage(base + FLYWEIGHT_MMQ_GROUPS, buf ^ 1);                       \
        _Pragma("unroll")                                                 \
        for (int g = 0; g < FLYWEIGHT_MMQ_GROUPS; ++g) {                    \
            int a_low[FLYWEIGHT_MMQ_TOKEN_FRAGS];                           \
            int a_high[FLYWEIGHT_MMQ_TOKEN_FRAGS];                          \
            float a_s0[FLYWEIGHT_MMQ_TOKEN_FRAGS];                          \
            float a_s1[FLYWEIGHT_MMQ_TOKEN_FRAGS];                          \
            _Pragma("unroll")                                             \
            for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf) {        \
                const int tb = warp_token + tf * 8;                       \
                a_low[tf] = ((const int*)&a_units[buf][tb + quad][g * 2])[slot];\
                a_high[tf] =                                              \
                    ((const int*)&a_units[buf][tb + quad][g * 2 + 1])[slot];\
                a_s0[tf] = a_scale[buf][tb + slot * 2][g];                \
                a_s1[tf] = a_scale[buf][tb + slot * 2 + 1][g];            \
            }                                                             \
            _Pragma("unroll")                                             \
            for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf) {          \
                const int rb = warp_row + rf * 16;                        \
                int frag_low[2], frag_high[2];                            \
                ldmatrix_x2_b16(                                          \
                    frag_low, &w_units[buf][rb + (lane & 15)][g * 2]);    \
                ldmatrix_x2_b16(                                          \
                    frag_high, &w_units[buf][rb + (lane & 15)][g * 2 + 1]);\
                const float wl0 = w_low[buf][rb + quad][g];               \
                const float wl1 = w_low[buf][rb + quad + 8][g];           \
                _Pragma("unroll")                                         \
                for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf) {    \
                    int dot[4] = {0, 0, 0, 0};                            \
                    mma_m16n8k32_s8(dot, frag_low, frag_high,             \
                                    a_low[tf], a_high[tf]);               \
                    acc[rf][tf][0] += (float)dot[0] * (wl0 * a_s0[tf]);   \
                    acc[rf][tf][1] += (float)dot[1] * (wl0 * a_s1[tf]);   \
                    acc[rf][tf][2] += (float)dot[2] * (wl1 * a_s0[tf]);   \
                    acc[rf][tf][3] += (float)dot[3] * (wl1 * a_s1[tf]);   \
                }                                                         \
            }                                                             \
        }                                                                 \
        __syncthreads();                                                       \
    }                                                                          \
    _Pragma("unroll")                                                     \
    for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf)                    \
        _Pragma("unroll")                                                 \
        for (int tf = 0; tf < FLYWEIGHT_MMQ_TOKEN_FRAGS; ++tf)              \
            _Pragma("unroll")                                             \
            for (int item = 0; item < 4; ++item) {                        \
                const int r = row_base + warp_row + rf * 16               \
                    + ((item < 2) ? quad : quad + 8);                     \
                const int t = warp_token + tf * 8 + slot * 2 + (item & 1);\
                if (r < output_size && t < rows)                          \
                    outputs[(long long)t * output_size + r] =             \
                        acc[rf][tf][item];                                \
            }                                                             \
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// The single-scale kernel at one token fragment per warp: a 32-token tile.
// A chunk's rows past the last full 128-token tile cost a whole tile in the
// kernel above, and every kernel decodes the matrix once regardless, so the
// only part of that cost that shrinks with fewer rows is the MMA phase.
// This variant keeps the decode and runs a quarter of the MMAs for
// remainders of up to 32 rows (host: kQ8TailRows).
#define FLYWEIGHT_Q8_MMQ_ONE_N(name, decode_fn, stride, table_fn, table_bytes)                            \
extern "C" __global__                                                          \
__launch_bounds__(FLYWEIGHT_MMQ_ROW_WARPS * FLYWEIGHT_MMQ_TOKEN_WARPS * 32,        \
                  FLYWEIGHT_MMQ_MIN_BLOCKS)                                     \
void name(                                                                     \
    const unsigned char* packed, const signed char* vectors,                   \
    const __half* vector_scales, float* outputs,                               \
    const int input_size, const int output_size,                               \
    const int rows_total, const int scale_stride                               \
) {                                                                            \
    const int row_base = blockIdx.x * FLYWEIGHT_MMQ_ROWS;                        \
    if (row_base >= output_size) return;                                       \
    const int token_base = blockIdx.y * (FLYWEIGHT_MMQ_TOKEN_WARPS * 8);                    \
    if (token_base >= rows_total) return;                                      \
    const int rows = min((FLYWEIGHT_MMQ_TOKEN_WARPS * 8), rows_total - token_base);         \
    vectors += (long long)token_base * input_size;                             \
    vector_scales += (long long)token_base * scale_stride;                     \
    outputs += (long long)token_base * output_size;                            \
    const int blocks_per_row = input_size >> 8;                                \
    const int groups_per_row = blocks_per_row << 3;                            \
    /* Two copies of the tile in dynamic shared memory (sized by the host   */\
    /* from the same shape: qwen_mmq_dynamic_shared). Staging step s+1 into */\
    /* one copy while the MMAs read the other needs one barrier per step    */\
    /* instead of two, and lets a warp still waiting on its loads overlap   */\
    /* a warp already on the tensor pipe. The layout: weight units, then    */\
    /* activation units, then the two scale arrays, each [2][...].          */\
    extern __shared__ int4 mmq_dynamic[];                                      \
    typedef int4 WUnits[FLYWEIGHT_MMQ_ROWS][FLYWEIGHT_MMQ_ROW_UNITS];             \
    typedef int4 AUnits[(FLYWEIGHT_MMQ_TOKEN_WARPS * 8)][FLYWEIGHT_MMQ_ROW_UNITS];           \
    typedef float WLow[FLYWEIGHT_MMQ_ROWS][FLYWEIGHT_MMQ_GROUPS];                 \
    typedef float AScale[(FLYWEIGHT_MMQ_TOKEN_WARPS * 8)][FLYWEIGHT_MMQ_GROUPS];             \
    WUnits* w_units = (WUnits*)mmq_dynamic;                                     \
    AUnits* a_units = (AUnits*)(mmq_dynamic                                     \
        + 2 * FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_ROW_UNITS);                       \
    WLow* w_low = (WLow*)(mmq_dynamic                                           \
        + 2 * FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_ROW_UNITS                         \
        + 2 * (FLYWEIGHT_MMQ_TOKEN_WARPS * 8) * FLYWEIGHT_MMQ_ROW_UNITS);                     \
    AScale* a_scale = (AScale*)((float*)w_low                                   \
        + 2 * FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_GROUPS);                          \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    const int warp_row =                                                  \
        (warp / FLYWEIGHT_MMQ_TOKEN_WARPS) * (FLYWEIGHT_MMQ_ROW_FRAGS * 16);  \
    const int warp_token =                                                \
        (warp % FLYWEIGHT_MMQ_TOKEN_WARPS) * (1 * 8); \
    const int quad = lane >> 2;                                           \
    const int slot = lane & 3;                                            \
    float acc[FLYWEIGHT_MMQ_ROW_FRAGS][1][4];         \
    _Pragma("unroll")                                                     \
    for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf)                    \
        _Pragma("unroll")                                                 \
        for (int tf = 0; tf < 1; ++tf)              \
            _Pragma("unroll")                                             \
            for (int i = 0; i < 4; ++i) acc[rf][tf][i] = 0.0f;            \
    /* Per-block copy of the decoder's codebook (static shared, beside the */\
    /* dynamic tile).                                                       */\
    __shared__ unsigned long long mmq_table_words[((table_bytes) > 0 ? (table_bytes) : 16) / 8];\
    unsigned char* mmq_tables = (unsigned char*)mmq_table_words;              \
    auto stage = [&](const int base, const int buf) {                          \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MMQ_ROWS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {     \
            const int r = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - r * FLYWEIGHT_MMQ_GROUPS;                          \
            float low = 0.0f, high = 0.0f;                                     \
            int* const decoded = (int*)&w_units[buf][r][g * 2];                \
            if (row_base + r < output_size && base + g < groups_per_row) {     \
                decode_fn(packed + (long long)(row_base + r)                   \
                              * blocks_per_row * stride,                       \
                          base + g, decoded, &low, &high, mmq_tables);         \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 8; ++k) decoded[k] = 0;                    \
            }                                                                  \
            w_low[buf][r][g] = low;                                            \
        }                                                                      \
        for (int i = threadIdx.x;                                              \
             i < (FLYWEIGHT_MMQ_TOKEN_WARPS * 8) * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {   \
            const int t = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - t * FLYWEIGHT_MMQ_GROUPS;                          \
            if (t < rows && base + g < groups_per_row) {                       \
                const int4* source = (const int4*)(                            \
                    vectors + (long long)t * input_size                        \
                    + (long long)(base + g) * 32);                             \
                a_units[buf][t][g * 2] = source[0];                            \
                a_units[buf][t][g * 2 + 1] = source[1];                        \
                a_scale[buf][t][g] = __half2float(                             \
                    vector_scales[(long long)t * scale_stride + base + g]);    \
            } else {                                                           \
                a_units[buf][t][g * 2] = make_int4(0, 0, 0, 0);                \
                a_units[buf][t][g * 2 + 1] = make_int4(0, 0, 0, 0);            \
                a_scale[buf][t][g] = 0.0f;                                     \
            }                                                                  \
        }                                                                      \
    };                                                                         \
    table_fn(mmq_tables);                                                      \
    __syncthreads();                                                           \
    stage(0, 0);                                                               \
    __syncthreads();                                                           \
    int buf = 0;                                                               \
    for (int base = 0; base < groups_per_row;                                  \
         base += FLYWEIGHT_MMQ_GROUPS, buf ^= 1) {                               \
        /* Next step's tile goes into the other copy while this one is read. */\
        if (base + FLYWEIGHT_MMQ_GROUPS < groups_per_row)                      \
            stage(base + FLYWEIGHT_MMQ_GROUPS, buf ^ 1);                       \
        _Pragma("unroll")                                                 \
        for (int g = 0; g < FLYWEIGHT_MMQ_GROUPS; ++g) {                    \
            int a_low[1];                           \
            int a_high[1];                          \
            float a_s0[1];                          \
            float a_s1[1];                          \
            _Pragma("unroll")                                             \
            for (int tf = 0; tf < 1; ++tf) {        \
                const int tb = warp_token + tf * 8;                       \
                a_low[tf] = ((const int*)&a_units[buf][tb + quad][g * 2])[slot];\
                a_high[tf] =                                              \
                    ((const int*)&a_units[buf][tb + quad][g * 2 + 1])[slot];\
                a_s0[tf] = a_scale[buf][tb + slot * 2][g];                \
                a_s1[tf] = a_scale[buf][tb + slot * 2 + 1][g];            \
            }                                                             \
            _Pragma("unroll")                                             \
            for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf) {          \
                const int rb = warp_row + rf * 16;                        \
                int frag_low[2], frag_high[2];                            \
                ldmatrix_x2_b16(                                          \
                    frag_low, &w_units[buf][rb + (lane & 15)][g * 2]);    \
                ldmatrix_x2_b16(                                          \
                    frag_high, &w_units[buf][rb + (lane & 15)][g * 2 + 1]);\
                const float wl0 = w_low[buf][rb + quad][g];               \
                const float wl1 = w_low[buf][rb + quad + 8][g];           \
                _Pragma("unroll")                                         \
                for (int tf = 0; tf < 1; ++tf) {    \
                    int dot[4] = {0, 0, 0, 0};                            \
                    mma_m16n8k32_s8(dot, frag_low, frag_high,             \
                                    a_low[tf], a_high[tf]);               \
                    acc[rf][tf][0] += (float)dot[0] * (wl0 * a_s0[tf]);   \
                    acc[rf][tf][1] += (float)dot[1] * (wl0 * a_s1[tf]);   \
                    acc[rf][tf][2] += (float)dot[2] * (wl1 * a_s0[tf]);   \
                    acc[rf][tf][3] += (float)dot[3] * (wl1 * a_s1[tf]);   \
                }                                                         \
            }                                                             \
        }                                                                 \
        __syncthreads();                                                       \
    }                                                                          \
    _Pragma("unroll")                                                     \
    for (int rf = 0; rf < FLYWEIGHT_MMQ_ROW_FRAGS; ++rf)                    \
        _Pragma("unroll")                                                 \
        for (int tf = 0; tf < 1; ++tf)              \
            _Pragma("unroll")                                             \
            for (int item = 0; item < 4; ++item) {                        \
                const int r = row_base + warp_row + rf * 16               \
                    + ((item < 2) ? quad : quad + 8);                     \
                const int t = warp_token + tf * 8 + slot * 2 + (item & 1);\
                if (r < output_size && t < rows)                          \
                    outputs[(long long)t * output_size + r] =             \
                        acc[rf][tf][item];                                \
            }                                                             \
}


)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Routed MMQ: the kernel above, driven by a block table instead of a token
// range.
//
// WHY. A prefill layer routes ~10k tokens over 512 experts, and the two ways
// the runtime had to run that on the device each paid a cost the other avoided.
// The streaming path stages one expert and runs this MMQ over its tokens --
// efficient per expert, but the host issues ~4096 launches per layer. The
// block-major octet kernels replaced those launches with one, and were measured
// at 17 GB/s on a 391 GB/s card because their inner loop is a scalar float
// decode with sixteen block reductions per CUDA block.
//
// The dispatch shape of the second and the inner engine of the first. Routes
// arrive grouped by expert and padded to FLYWEIGHT_MOE_MMQ_TOKENS
// (flyweight_v2_moe_align.hpp), so blockIdx.y picks a route-block, reads its
// expert from `block_experts`, and every token this CUDA block stages comes
// from `sorted_routes`. Everything between the staging and the store -- the
// ldmatrix pairs, the m16n8k16 MMAs, the per-fragment scale folding -- is the
// proven MMQ core, unchanged.
//
// The tile is 128 rows x 32 tokens rather than 128x128: an expert here holds
// ~20 routes, so a 128-token tile would be 84% padding. 32 is the measured
// knee (37.6% padding against 14.4% at 8, but 2.9x fewer weight decodes, and
// this kernel is decode-bound not MMA-bound). 27 KB of shared, 256 threads.
#define FLYWEIGHT_MOE_MMQ_ROW_WARPS 4
#define FLYWEIGHT_MOE_MMQ_ROW_FRAGS 2
#define FLYWEIGHT_MOE_MMQ_TOKEN_WARPS 2
#define FLYWEIGHT_MOE_MMQ_TOKEN_FRAGS 2
#define FLYWEIGHT_MOE_MMQ_ROWS (FLYWEIGHT_MOE_MMQ_ROW_WARPS * FLYWEIGHT_MOE_MMQ_ROW_FRAGS * 16)
// MUST match flyweight::v2::moe::kMmqBlockSize in flyweight_v2_moe_align.hpp.
#define FLYWEIGHT_MOE_MMQ_TOKENS (FLYWEIGHT_MOE_MMQ_TOKEN_WARPS * FLYWEIGHT_MOE_MMQ_TOKEN_FRAGS * 8)
// `block_shift` / `group_shift` carry the format's blocking: a 256-element
// super-block with eight 32-wide groups is (8, 3), and IQ4_NL's flat 32-element
// block is (5, 0). The plain FLYWEIGHT_Q8_MMQ hardcodes the first, which is the
// reason the expert down projection -- 640 wide, so not a whole number of
// super-blocks -- has no MMQ of its own.
//
// `top_k` of 0 means the activations are already slot-major, which is what the
// down projection needs: its input is the per-slot SwiGLU output, not a token
// row. Any positive value means token-major, and a slot reads the token its
// route names.
#define FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(name, decode_fn, stride, block_shift, group_shift, token_frags)\
extern "C" __global__                                                          \
__launch_bounds__(FLYWEIGHT_MOE_MMQ_ROW_WARPS * FLYWEIGHT_MOE_MMQ_TOKEN_WARPS * 32, 1)\
void name(                                                                     \
    const unsigned long long* expert_ptrs, const int* block_experts,           \
    const int* sorted_routes, const signed char* vectors,                      \
    const __half* vector_scales, float* outputs,                               \
    const int input_size, const int output_size,                               \
    const int top_k, const int scale_stride, const int blocks,                \
    const float* expert_scales                                                 \
) {                                                                            \
    const int row_base = blockIdx.x * FLYWEIGHT_MOE_MMQ_ROWS;                    \
    const int route_block = blockIdx.y;                                        \
    if (row_base >= output_size || route_block >= blocks) return;              \
    /* One factor per expert (NVFP4's weight_scale_2); null means 1.   */\
    const float expert_scale = expert_scales                                \
        ? expert_scales[block_experts[route_block]] : 1.0f;                \
    const int slot_base = route_block * (FLYWEIGHT_MOE_MMQ_TOKEN_WARPS * token_frags * 8);                \
    const unsigned char* packed =                                              \
        (const unsigned char*)expert_ptrs[block_experts[route_block]];         \
    const int blocks_per_row = input_size >> (block_shift);                    \
    const int groups_per_row = blocks_per_row << (group_shift);                \
    __shared__ int4 w_units[FLYWEIGHT_MOE_MMQ_ROWS][FLYWEIGHT_MMQ_ROW_UNITS];      \
    __shared__ float w_low[FLYWEIGHT_MOE_MMQ_ROWS][FLYWEIGHT_MMQ_GROUPS];          \
    __shared__ float w_high[FLYWEIGHT_MOE_MMQ_ROWS][FLYWEIGHT_MMQ_GROUPS];         \
    __shared__ int4 a_units[(FLYWEIGHT_MOE_MMQ_TOKEN_WARPS * token_frags * 8)][FLYWEIGHT_MMQ_ROW_UNITS];    \
    __shared__ float a_scale[(FLYWEIGHT_MOE_MMQ_TOKEN_WARPS * token_frags * 8)][FLYWEIGHT_MMQ_GROUPS];      \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    const int warp_row =                                                       \
        (warp / FLYWEIGHT_MOE_MMQ_TOKEN_WARPS) * (FLYWEIGHT_MOE_MMQ_ROW_FRAGS * 16);\
    const int warp_token =                                                     \
        (warp % FLYWEIGHT_MOE_MMQ_TOKEN_WARPS) * (token_frags * 8);\
    const int quad = lane >> 2;                                                \
    const int slot = lane & 3;                                                 \
    float acc[FLYWEIGHT_MOE_MMQ_ROW_FRAGS][token_frags][4];      \
    _Pragma("unroll")                                                          \
    for (int rf = 0; rf < FLYWEIGHT_MOE_MMQ_ROW_FRAGS; ++rf)                     \
        _Pragma("unroll")                                                      \
        for (int tf = 0; tf < token_frags; ++tf)               \
            _Pragma("unroll")                                                  \
            for (int i = 0; i < 4; ++i) acc[rf][tf][i] = 0.0f;                 \
    for (int base = 0; base < groups_per_row; base += FLYWEIGHT_MMQ_GROUPS) {    \
        __syncthreads();                                                       \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MOE_MMQ_ROWS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) { \
            const int r = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - r * FLYWEIGHT_MMQ_GROUPS;                          \
            float low = 0.0f, high = 0.0f;                                     \
            int* const decoded = (int*)&w_units[r][g * 2];                     \
            if (row_base + r < output_size && base + g < groups_per_row) {     \
                decode_fn(packed + (long long)(row_base + r)                   \
                              * blocks_per_row * stride,                       \
                          base + g, decoded, &low, &high);                     \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 8; ++k) decoded[k] = 0;                    \
            }                                                                  \
            w_low[r][g] = low;                                                 \
            w_high[r][g] = high;                                               \
        }                                                                      \
        /* The only other difference from the plain kernel: a slot's token is */\
        /* whatever route the block table put there, and a padded slot stages */\
        /* zeros so its MMA contributes nothing.                              */\
        for (int i = threadIdx.x;                                              \
             i < (FLYWEIGHT_MOE_MMQ_TOKEN_WARPS * token_frags * 8) * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {\
            const int t = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - t * FLYWEIGHT_MMQ_GROUPS;                          \
            const int route = sorted_routes[slot_base + t];                    \
            if (route >= 0 && base + g < groups_per_row) {                     \
                const long long token = top_k > 0                              \
                    ? (long long)(route / top_k) : (long long)(slot_base + t); \
                const int4* source = (const int4*)(                            \
                    vectors + token * input_size                               \
                    + (long long)(base + g) * 32);                             \
                a_units[t][g * 2] = source[0];                                 \
                a_units[t][g * 2 + 1] = source[1];                             \
                a_scale[t][g] = __half2float(                                  \
                    vector_scales[token * scale_stride + base + g]);           \
            } else {                                                           \
                a_units[t][g * 2] = make_int4(0, 0, 0, 0);                     \
                a_units[t][g * 2 + 1] = make_int4(0, 0, 0, 0);                 \
                a_scale[t][g] = 0.0f;                                          \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
        _Pragma("unroll")                                                      \
        for (int g = 0; g < FLYWEIGHT_MMQ_GROUPS; ++g) {                         \
            int a_low[token_frags];                            \
            int a_high[token_frags];                           \
            float a_s0[token_frags];                           \
            float a_s1[token_frags];                           \
            _Pragma("unroll")                                                  \
            for (int tf = 0; tf < token_frags; ++tf) {         \
                const int tb = warp_token + tf * 8;                            \
                a_low[tf] = ((const int*)&a_units[tb + quad][g * 2])[slot];    \
                a_high[tf] =                                                   \
                    ((const int*)&a_units[tb + quad][g * 2 + 1])[slot];        \
                a_s0[tf] = a_scale[tb + slot * 2][g];                          \
                a_s1[tf] = a_scale[tb + slot * 2 + 1][g];                      \
            }                                                                  \
            _Pragma("unroll")                                                  \
            for (int rf = 0; rf < FLYWEIGHT_MOE_MMQ_ROW_FRAGS; ++rf) {           \
                const int rb = warp_row + rf * 16;                             \
                int frag_low[2], frag_high[2];                                 \
                ldmatrix_x2_b16(                                               \
                    frag_low, &w_units[rb + (lane & 15)][g * 2]);              \
                ldmatrix_x2_b16(                                               \
                    frag_high, &w_units[rb + (lane & 15)][g * 2 + 1]);         \
                const float wl0 = w_low[rb + quad][g];                         \
                const float wl1 = w_low[rb + quad + 8][g];                     \
                const float wh0 = w_high[rb + quad][g];                        \
                const float wh1 = w_high[rb + quad + 8][g];                    \
                _Pragma("unroll")                                              \
                for (int tf = 0; tf < token_frags; ++tf) {     \
                    int low_dot[4] = {0, 0, 0, 0};                             \
                    int high_dot[4] = {0, 0, 0, 0};                            \
                    mma_m16n8k16_s8(low_dot, frag_low, a_low[tf]);             \
                    mma_m16n8k16_s8(high_dot, frag_high, a_high[tf]);          \
                    _Pragma("unroll")                                          \
                    for (int item = 0; item < 4; ++item) {                     \
                        const float wl = (item < 2) ? wl0 : wl1;               \
                        const float wh = (item < 2) ? wh0 : wh1;               \
                        const float as = (item & 1) ? a_s1[tf] : a_s0[tf];     \
                        acc[rf][tf][item] += ((float)low_dot[item] * wl        \
                            + (float)high_dot[item] * wh) * as;                \
                    }                                                          \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    /* Padded slots store 0.0 rather than being skipped, so the elementwise   */\
    /* SwiGLU and the scatter behind it need no branch and no sentinel.       */\
    _Pragma("unroll")                                                          \
    for (int rf = 0; rf < FLYWEIGHT_MOE_MMQ_ROW_FRAGS; ++rf)                     \
        _Pragma("unroll")                                                      \
        for (int tf = 0; tf < token_frags; ++tf)               \
            _Pragma("unroll")                                                  \
            for (int item = 0; item < 4; ++item) {                             \
                const int r = row_base + warp_row + rf * 16                    \
                    + ((item < 2) ? quad : quad + 8);                          \
                const int t = warp_token + tf * 8 + slot * 2 + (item & 1);     \
                if (r < output_size)                                           \
                    outputs[(long long)(slot_base + t) * output_size + r] =    \
                        sorted_routes[slot_base + t] >= 0                      \
                            ? acc[rf][tf][item] * expert_scale : 0.0f;                        \
            }                                                                  \
}
#define FLYWEIGHT_Q8_MMQ_ROUTED(name, decode_fn, stride, block_shift, group_shift)\
    FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(name, decode_fn, stride, block_shift, group_shift,\
        FLYWEIGHT_MOE_MMQ_TOKEN_FRAGS)
// The 128-token tile ("_w" instances): four times the tokens per weight decode.
// It loses where an expert holds few routes (84% padding at 20) and wins from
// ~65 routes up, so the host fills it per expert. MUST match
// flyweight::v2::moe::kMmqWideBlockSize.
#define FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS 8

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// The 128-token tile for the asymmetric K-quants ("_w" instances): the plain
// routed macro's 128 x 128 tile over 8 warps -- two row fragments against
// eight token fragments per warp, so an expert's rows are decoded once for 128
// routes and each weight fragment is loaded once for eight MMAs -- with the
// _MIN correction staged beside it. The 16-warp _MIN shape stretched to 128
// tokens measured 28 T ops/s with the decode removed, against 44 for this
// shape. The token-side scalars are staged at two bytes each (the scale
// arrives as a half, a sum of 16 int8 fits a short) to keep the tile inside
// 48 KB of shared. Launched like the plain routed kernels: 128 rows, 256
// threads. Term for term the narrow kernel's arithmetic.
#define FLYWEIGHT_Q8_MMQ_MIN_ROUTED_WIDE(name, decode_fn, stride)              \
extern "C" __global__                                                          \
__launch_bounds__(FLYWEIGHT_MOE_MMQ_ROW_WARPS * FLYWEIGHT_MOE_MMQ_TOKEN_WARPS * 32, 1) \
void name(                                                                     \
    const unsigned long long* expert_ptrs, const int* block_experts,           \
    const int* sorted_routes, const signed char* vectors,                      \
    const __half* vector_scales, float* outputs,                               \
    const int input_size, const int output_size,                               \
    const int top_k, const int scale_stride, const int blocks,                \
    const float* expert_scales                                                 \
) {                                                                            \
    const int row_base = blockIdx.x * FLYWEIGHT_MOE_MMQ_ROWS;                  \
    const int route_block = blockIdx.y;                                        \
    if (row_base >= output_size || route_block >= blocks) return;              \
    /* One factor per expert (NVFP4's weight_scale_2); null means 1.   */\
    const float expert_scale = expert_scales                                \
        ? expert_scales[block_experts[route_block]] : 1.0f;                \
    const int slot_base = route_block * (FLYWEIGHT_MOE_MMQ_TOKEN_WARPS * FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS * 8); \
    const unsigned char* packed =                                              \
        (const unsigned char*)expert_ptrs[block_experts[route_block]];         \
    const int blocks_per_row = input_size >> 8;                                \
    const int groups_per_row = blocks_per_row << 3;                            \
    __shared__ int4 w_units[FLYWEIGHT_MOE_MMQ_ROWS][FLYWEIGHT_MMQ_ROW_UNITS];  \
    __shared__ float w_low[FLYWEIGHT_MOE_MMQ_ROWS][FLYWEIGHT_MMQ_GROUPS];      \
    __shared__ float w_high[FLYWEIGHT_MOE_MMQ_ROWS][FLYWEIGHT_MMQ_GROUPS];     \
    __shared__ float w_off_low[FLYWEIGHT_MOE_MMQ_ROWS][FLYWEIGHT_MMQ_GROUPS];  \
    __shared__ float w_off_high[FLYWEIGHT_MOE_MMQ_ROWS][FLYWEIGHT_MMQ_GROUPS]; \
    __shared__ int4 a_units[(FLYWEIGHT_MOE_MMQ_TOKEN_WARPS * FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS * 8)][FLYWEIGHT_MMQ_ROW_UNITS]; \
    __shared__ __half a_scale[(FLYWEIGHT_MOE_MMQ_TOKEN_WARPS * FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS * 8)][FLYWEIGHT_MMQ_GROUPS]; \
    __shared__ short a_sum_low[(FLYWEIGHT_MOE_MMQ_TOKEN_WARPS * FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS * 8)][FLYWEIGHT_MMQ_GROUPS]; \
    __shared__ short a_sum_high[(FLYWEIGHT_MOE_MMQ_TOKEN_WARPS * FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS * 8)][FLYWEIGHT_MMQ_GROUPS]; \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    const int warp_row =                                                       \
        (warp / FLYWEIGHT_MOE_MMQ_TOKEN_WARPS) * (FLYWEIGHT_MOE_MMQ_ROW_FRAGS * 16); \
    const int warp_token =                                                     \
        (warp % FLYWEIGHT_MOE_MMQ_TOKEN_WARPS) * (FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS * 8); \
    const int quad = lane >> 2;                                                \
    const int slot = lane & 3;                                                 \
    float acc[FLYWEIGHT_MOE_MMQ_ROW_FRAGS][FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS][4]; \
    _Pragma("unroll")                                                          \
    for (int rf = 0; rf < FLYWEIGHT_MOE_MMQ_ROW_FRAGS; ++rf)                   \
        _Pragma("unroll")                                                      \
        for (int tf = 0; tf < FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS; ++tf)        \
            _Pragma("unroll")                                                  \
            for (int i = 0; i < 4; ++i) acc[rf][tf][i] = 0.0f;                 \
    for (int base = 0; base < groups_per_row; base += FLYWEIGHT_MMQ_GROUPS) {  \
        __syncthreads();                                                       \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MOE_MMQ_ROWS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) { \
            const int r = i / FLYWEIGHT_MMQ_GROUPS;                            \
            const int g = i - r * FLYWEIGHT_MMQ_GROUPS;                        \
            float low = 0.0f, high = 0.0f, off_low = 0.0f, off_high = 0.0f;    \
            int* const decoded = (int*)&w_units[r][g * 2];                     \
            if (row_base + r < output_size && base + g < groups_per_row) {     \
                decode_fn(packed + (long long)(row_base + r)                   \
                              * blocks_per_row * stride,                       \
                          base + g, decoded, &low, &high,                      \
                          &off_low, &off_high);                                \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 8; ++k) decoded[k] = 0;                    \
            }                                                                  \
            w_low[r][g] = low;                                                 \
            w_high[r][g] = high;                                               \
            w_off_low[r][g] = off_low;                                         \
            w_off_high[r][g] = off_high;                                       \
        }                                                                      \
        /* The only other difference from the plain kernel: a slot's token is */ \
        /* whatever route the block table put there, and a padded slot stages */ \
        /* zeros so its MMA contributes nothing.                              */ \
        for (int i = threadIdx.x;                                              \
             i < (FLYWEIGHT_MOE_MMQ_TOKEN_WARPS * FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS * 8) * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) { \
            const int t = i / FLYWEIGHT_MMQ_GROUPS;                            \
            const int g = i - t * FLYWEIGHT_MMQ_GROUPS;                        \
            const int route = sorted_routes[slot_base + t];                    \
            if (route >= 0 && base + g < groups_per_row) {                     \
                const long long token = top_k > 0                              \
                    ? (long long)(route / top_k) : (long long)(slot_base + t); \
                const int4* source = (const int4*)(                            \
                    vectors + token * input_size                               \
                    + (long long)(base + g) * 32);                             \
                const int4 first = source[0], second = source[1];              \
                a_units[t][g * 2] = first;                                     \
                a_units[t][g * 2 + 1] = second;                                \
                int sum_low = 0, sum_high = 0;                                 \
                sum_low = __dp4a(0x01010101, first.x, sum_low);                \
                sum_low = __dp4a(0x01010101, first.y, sum_low);                \
                sum_low = __dp4a(0x01010101, first.z, sum_low);                \
                sum_low = __dp4a(0x01010101, first.w, sum_low);                \
                sum_high = __dp4a(0x01010101, second.x, sum_high);             \
                sum_high = __dp4a(0x01010101, second.y, sum_high);             \
                sum_high = __dp4a(0x01010101, second.z, sum_high);             \
                sum_high = __dp4a(0x01010101, second.w, sum_high);             \
                a_sum_low[t][g] = (short)sum_low;                              \
                a_sum_high[t][g] = (short)sum_high;                            \
                a_scale[t][g] = vector_scales[token * scale_stride + base + g]; \
            } else {                                                           \
                a_units[t][g * 2] = make_int4(0, 0, 0, 0);                     \
                a_units[t][g * 2 + 1] = make_int4(0, 0, 0, 0);                 \
                a_scale[t][g] = __float2half(0.0f);                            \
                a_sum_low[t][g] = 0;                                           \
                a_sum_high[t][g] = 0;                                          \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
        _Pragma("unroll")                                                      \
        for (int g = 0; g < FLYWEIGHT_MMQ_GROUPS; ++g) {                       \
            int a_low[FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS];                     \
            int a_high[FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS];                    \
            float a_s0[FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS];                    \
            float a_s1[FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS];                    \
            float a_l0[FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS];                    \
            float a_l1[FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS];                    \
            float a_h0[FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS];                    \
            float a_h1[FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS];                    \
            _Pragma("unroll")                                                  \
            for (int tf = 0; tf < FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS; ++tf) {  \
                const int tb = warp_token + tf * 8;                            \
                a_low[tf] = ((const int*)&a_units[tb + quad][g * 2])[slot];    \
                a_high[tf] =                                                   \
                    ((const int*)&a_units[tb + quad][g * 2 + 1])[slot];        \
                a_s0[tf] = __half2float(a_scale[tb + slot * 2][g]);            \
                a_s1[tf] = __half2float(a_scale[tb + slot * 2 + 1][g]);        \
                a_l0[tf] = (float)a_sum_low[tb + slot * 2][g];                 \
                a_l1[tf] = (float)a_sum_low[tb + slot * 2 + 1][g];             \
                a_h0[tf] = (float)a_sum_high[tb + slot * 2][g];                \
                a_h1[tf] = (float)a_sum_high[tb + slot * 2 + 1][g];            \
            }                                                                  \
            _Pragma("unroll")                                                  \
            for (int rf = 0; rf < FLYWEIGHT_MOE_MMQ_ROW_FRAGS; ++rf) {         \
                const int rb = warp_row + rf * 16;                             \
                int frag_low[2], frag_high[2];                                 \
                ldmatrix_x2_b16(                                               \
                    frag_low, &w_units[rb + (lane & 15)][g * 2]);              \
                ldmatrix_x2_b16(                                               \
                    frag_high, &w_units[rb + (lane & 15)][g * 2 + 1]);         \
                const float wl0 = w_low[rb + quad][g];                         \
                const float wl1 = w_low[rb + quad + 8][g];                     \
                const float wh0 = w_high[rb + quad][g];                        \
                const float wh1 = w_high[rb + quad + 8][g];                    \
                const float ol0 = w_off_low[rb + quad][g];                     \
                const float ol1 = w_off_low[rb + quad + 8][g];                 \
                const float oh0 = w_off_high[rb + quad][g];                    \
                const float oh1 = w_off_high[rb + quad + 8][g];                \
                _Pragma("unroll")                                              \
                for (int tf = 0; tf < FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS; ++tf) { \
                    int low_dot[4] = {0, 0, 0, 0};                             \
                    int high_dot[4] = {0, 0, 0, 0};                            \
                    mma_m16n8k16_s8(low_dot, frag_low, a_low[tf]);             \
                    mma_m16n8k16_s8(high_dot, frag_high, a_high[tf]);          \
                    _Pragma("unroll")                                          \
                    for (int item = 0; item < 4; ++item) {                     \
                        const float wl = (item < 2) ? wl0 : wl1;               \
                        const float wh = (item < 2) ? wh0 : wh1;               \
                        const float ol = (item < 2) ? ol0 : ol1;               \
                        const float oh = (item < 2) ? oh0 : oh1;               \
                        const float as = (item & 1) ? a_s1[tf] : a_s0[tf];     \
                        const float sl = (item & 1) ? a_l1[tf] : a_l0[tf];     \
                        const float sh = (item & 1) ? a_h1[tf] : a_h0[tf];     \
                        /* The narrow _MIN kernel's expression, term for term. */ \
                        acc[rf][tf][item] += ((float)low_dot[item] * wl        \
                                      - sl * ol                                \
                                      + (float)high_dot[item] * wh             \
                                      - sh * oh)                               \
                            * as;                                              \
                    }                                                          \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    /* Padded slots store 0.0 rather than being skipped, so the elementwise   */ \
    /* SwiGLU and the scatter behind it need no branch and no sentinel.       */ \
    _Pragma("unroll")                                                          \
    for (int rf = 0; rf < FLYWEIGHT_MOE_MMQ_ROW_FRAGS; ++rf)                   \
        _Pragma("unroll")                                                      \
        for (int tf = 0; tf < FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS; ++tf)        \
            _Pragma("unroll")                                                  \
            for (int item = 0; item < 4; ++item) {                             \
                const int r = row_base + warp_row + rf * 16                    \
                    + ((item < 2) ? quad : quad + 8);                          \
                const int t = warp_token + tf * 8 + slot * 2 + (item & 1);     \
                if (r < output_size)                                           \
                    outputs[(long long)(slot_base + t) * output_size + r] =    \
                        sorted_routes[slot_base + t] >= 0                      \
                            ? acc[rf][tf][item] * expert_scale : 0.0f;                        \
            }                                                                  \
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// FLYWEIGHT_Q8_MMQ for the asymmetric K-quants; see FLYWEIGHT_Q8_MATVEC_ROWS_MIN
// for why the minimum needs the activation sums.
//
// The sums are staged once per (token, group) beside the activations rather
// than recomputed per output row, which is the advantage this shape has over
// the row kernel: 64 tokens share one pass, so the correction costs two shared
// arrays and two fused multiply-adds per accumulator, against a tensor-core
// MMA per fragment.
#define FLYWEIGHT_Q8_MMQ_MIN(name, decode_fn, stride)                            \
extern "C" __global__ void name(                                               \
    const unsigned char* packed, const signed char* vectors,                   \
    const __half* vector_scales, float* outputs,                               \
    const int input_size, const int output_size,                               \
    const int rows_total, const int scale_stride                               \
) {                                                                            \
    const int row_base = blockIdx.x * FLYWEIGHT_MMQ_MIN_ROWS;                        \
    if (row_base >= output_size) return;                                       \
    const int token_base = blockIdx.y * FLYWEIGHT_MMQ_MIN_TOKENS;                \
    if (token_base >= rows_total) return;                                      \
    const int rows = min(FLYWEIGHT_MMQ_MIN_TOKENS, rows_total - token_base);     \
    vectors += (long long)token_base * input_size;                             \
    vector_scales += (long long)token_base * scale_stride;                     \
    outputs += (long long)token_base * output_size;                            \
    const int blocks_per_row = input_size >> 8;                                \
    const int groups_per_row = blocks_per_row << 3;                            \
    __shared__ int w_words[FLYWEIGHT_MMQ_MIN_ROWS][FLYWEIGHT_MMQ_GROUPS][9];           \
    __shared__ float w_low[FLYWEIGHT_MMQ_MIN_ROWS][FLYWEIGHT_MMQ_GROUPS];              \
    __shared__ float w_high[FLYWEIGHT_MMQ_MIN_ROWS][FLYWEIGHT_MMQ_GROUPS];             \
    __shared__ float w_off_low[FLYWEIGHT_MMQ_MIN_ROWS][FLYWEIGHT_MMQ_GROUPS];          \
    __shared__ float w_off_high[FLYWEIGHT_MMQ_MIN_ROWS][FLYWEIGHT_MMQ_GROUPS];         \
    __shared__ int a_words[FLYWEIGHT_MMQ_MIN_TOKENS][FLYWEIGHT_MMQ_GROUPS][9];         \
    __shared__ float a_scale[FLYWEIGHT_MMQ_MIN_TOKENS][FLYWEIGHT_MMQ_GROUPS];          \
    __shared__ float a_sum_low[FLYWEIGHT_MMQ_MIN_TOKENS][FLYWEIGHT_MMQ_GROUPS];        \
    __shared__ float a_sum_high[FLYWEIGHT_MMQ_MIN_TOKENS][FLYWEIGHT_MMQ_GROUPS];       \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    const int warp_row = (warp / FLYWEIGHT_MMQ_MIN_TOKEN_WARPS) * 16;                \
    const int warp_token = (warp % FLYWEIGHT_MMQ_MIN_TOKEN_WARPS) * 8;               \
    const int quad = lane >> 2;                                                \
    const int slot = lane & 3;                                                 \
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                   \
    for (int base = 0; base < groups_per_row; base += FLYWEIGHT_MMQ_GROUPS) {    \
        __syncthreads();                                                       \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MMQ_MIN_ROWS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {     \
            const int r = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - r * FLYWEIGHT_MMQ_GROUPS;                          \
            float low = 0.0f, high = 0.0f, off_low = 0.0f, off_high = 0.0f;    \
            if (row_base + r < output_size && base + g < groups_per_row) {     \
                decode_fn(packed + (long long)(row_base + r)                   \
                              * blocks_per_row * stride,                       \
                          base + g, w_words[r][g], &low, &high,                \
                          &off_low, &off_high);                                \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 8; ++k) w_words[r][g][k] = 0;              \
            }                                                                  \
            w_low[r][g] = low;                                                 \
            w_high[r][g] = high;                                               \
            w_off_low[r][g] = off_low;                                         \
            w_off_high[r][g] = off_high;                                       \
        }                                                                      \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MMQ_MIN_TOKENS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {   \
            const int t = i / FLYWEIGHT_MMQ_GROUPS;                              \
            const int g = i - t * FLYWEIGHT_MMQ_GROUPS;                          \
            if (t < rows && base + g < groups_per_row) {                       \
                const int4* source = (const int4*)(                            \
                    vectors + (long long)t * input_size                        \
                    + (long long)(base + g) * 32);                             \
                const int4 first = source[0], second = source[1];              \
                a_words[t][g][0] = first.x;  a_words[t][g][1] = first.y;       \
                a_words[t][g][2] = first.z;  a_words[t][g][3] = first.w;       \
                a_words[t][g][4] = second.x; a_words[t][g][5] = second.y;      \
                a_words[t][g][6] = second.z; a_words[t][g][7] = second.w;      \
                int sum_low = 0, sum_high = 0;                                 \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 4; ++k) {                                  \
                    sum_low = __dp4a(0x01010101, a_words[t][g][k], sum_low);   \
                    sum_high =                                                 \
                        __dp4a(0x01010101, a_words[t][g][4 + k], sum_high);    \
                }                                                              \
                a_sum_low[t][g] = (float)sum_low;                              \
                a_sum_high[t][g] = (float)sum_high;                            \
                a_scale[t][g] = __half2float(                                  \
                    vector_scales[(long long)t * scale_stride + base + g]);    \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 8; ++k) a_words[t][g][k] = 0;              \
                a_scale[t][g] = 0.0f;                                          \
                a_sum_low[t][g] = 0.0f;                                        \
                a_sum_high[t][g] = 0.0f;                                       \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
        _Pragma("unroll")                                                      \
        for (int g = 0; g < FLYWEIGHT_MMQ_GROUPS; ++g) {                         \
            int fragment[2];                                                   \
            int low_dot[4] = {0, 0, 0, 0};                                     \
            int high_dot[4] = {0, 0, 0, 0};                                    \
            fragment[0] = w_words[warp_row + quad][g][slot];                   \
            fragment[1] = w_words[warp_row + quad + 8][g][slot];               \
            mma_m16n8k16_s8(                                                   \
                low_dot, fragment, a_words[warp_token + quad][g][slot]);       \
            fragment[0] = w_words[warp_row + quad][g][4 + slot];               \
            fragment[1] = w_words[warp_row + quad + 8][g][4 + slot];           \
            mma_m16n8k16_s8(                                                   \
                high_dot, fragment, a_words[warp_token + quad][g][4 + slot]);  \
            _Pragma("unroll")                                                  \
            for (int item = 0; item < 4; ++item) {                             \
                const int r = warp_row + ((item < 2) ? quad : quad + 8);       \
                const int t = warp_token + slot * 2 + (item & 1);              \
                acc[item] += ((float)low_dot[item] * w_low[r][g]               \
                              - a_sum_low[t][g] * w_off_low[r][g]              \
                              + (float)high_dot[item] * w_high[r][g]           \
                              - a_sum_high[t][g] * w_off_high[r][g])           \
                    * a_scale[t][g];                                           \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    _Pragma("unroll")                                                          \
    for (int item = 0; item < 4; ++item) {                                     \
        const int r = row_base + warp_row + ((item < 2) ? quad : quad + 8);    \
        const int t = warp_token + slot * 2 + (item & 1);                      \
        if (r < output_size && t < rows)                                       \
            outputs[(long long)t * output_size + r] = acc[item];               \
    }                                                                          \
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// The MMQ tile for RDNA3 (gfx11) matrix cores.
//
// The kernels above issue mma.m16n8k16 through inline PTX, which hipRTC never
// sees: on ROCm their emulation compiles and the host keeps them off the hot
// path. RDNA3's int8 WMMA is a different instruction with a different fragment
// layout, so rather than rebuild the PTX fragments lane by lane, these twins
// keep the MMQ kernels' staging (same decoders, same 16-byte units) and only
// read it the way WMMA wants it. Wave32, v_wmma_i32_16x16x16_iu8, lane l:
//   A (16x16, M x K): row l & 15, all 16 K bytes            -> one int4
//   B (16x16, K x N): column l & 15, all 16 K bytes         -> one int4
//   D (16x16):        rows 2r + (l >> 4), column l & 15     -> d[0..7]
// Lanes 16-31 repeat lanes 0-15's operands. A staged unit is one k16 half of
// one (row, group), so each operand is a single 16-byte shared load.
//
// Tokens are the M side and weight rows the N side. That puts one weight row
// in each lane's output column, so the per-row scales (two, or four with the
// sub-block minimum) are one load per lane, and the eight per-token scales a
// lane needs come from one array; it also makes lanes 0-15 store sixteen
// consecutive outputs of one token. When a format's two k16 halves share
// their scale (`same`: one scale per 32, as in Q4_K or Q8_0), the second
// WMMA accumulates onto the first and the float epilogue runs once per group.
//
// RDNA4 has WMMA too, with a different operand layout (no lane repetition,
// eight K bytes per lane); it keeps the dp4a kernels until it has its own.
#if defined(FLYWEIGHT_HIP) && defined(__GFX11__)
#ifndef FLYWEIGHT_WMMA_ROW_WARPS
#define FLYWEIGHT_WMMA_ROW_WARPS 4
#endif
#ifndef FLYWEIGHT_WMMA_TOKEN_WARPS
#define FLYWEIGHT_WMMA_TOKEN_WARPS 2
#endif
#ifndef FLYWEIGHT_WMMA_ROW_FRAGS
#define FLYWEIGHT_WMMA_ROW_FRAGS 2
#endif
#ifndef FLYWEIGHT_WMMA_TOKEN_FRAGS
#define FLYWEIGHT_WMMA_TOKEN_FRAGS 2
#endif
#define FLYWEIGHT_WMMA_THREADS \
    (FLYWEIGHT_WMMA_ROW_WARPS * FLYWEIGHT_WMMA_TOKEN_WARPS * 32)
#define FLYWEIGHT_WMMA_ROWS \
    (FLYWEIGHT_WMMA_ROW_WARPS * FLYWEIGHT_WMMA_ROW_FRAGS * 16)
#define FLYWEIGHT_WMMA_TOKENS \
    (FLYWEIGHT_WMMA_TOKEN_WARPS * FLYWEIGHT_WMMA_TOKEN_FRAGS * 16)

typedef int flyweight_wmma_v4i __attribute__((ext_vector_type(4)));
typedef int flyweight_wmma_v8i __attribute__((ext_vector_type(8)));

__device__ __forceinline__ flyweight_wmma_v8i flyweight_wmma_s8(
    const int4& a, const int4& b, flyweight_wmma_v8i c) {
    const flyweight_wmma_v4i av = {a.x, a.y, a.z, a.w};
    const flyweight_wmma_v4i bv = {b.x, b.y, b.z, b.w};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av, true, bv, c, false);
}

// `minimum` formats (Q2_K, Q4_K, Q5_K) also decode a per-half offset that the
// activation sums correct for, exactly as FLYWEIGHT_Q8_MMQ_MIN does; the sums
// are folded with the activation scale at staging time.
template <bool minimum, bool same, typename Decode>
__device__ __forceinline__ void flyweight_q8_wmma(
    Decode decode, const int stride,
    const unsigned char* packed, const signed char* vectors,
    const __half* vector_scales, float* outputs,
    const int input_size, const int output_size,
    const int rows_total, const int scale_stride) {
    constexpr int ROWS = FLYWEIGHT_WMMA_ROWS;
    constexpr int TOKENS = FLYWEIGHT_WMMA_TOKENS;
    constexpr int GROUPS = FLYWEIGHT_MMQ_GROUPS;
    constexpr int UNITS = FLYWEIGHT_MMQ_ROW_UNITS;
    constexpr int RF = FLYWEIGHT_WMMA_ROW_FRAGS;
    constexpr int TF = FLYWEIGHT_WMMA_TOKEN_FRAGS;
    constexpr int HALVES = same ? 1 : 2;
    const int row_base = blockIdx.x * ROWS;
    if (row_base >= output_size) return;
    const int token_base = blockIdx.y * TOKENS;
    if (token_base >= rows_total) return;
    const int rows = min(TOKENS, rows_total - token_base);
    vectors += (long long)token_base * input_size;
    vector_scales += (long long)token_base * scale_stride;
    outputs += (long long)token_base * output_size;
    const int blocks_per_row = input_size >> 8;
    const int groups_per_row = blocks_per_row << 3;
    __shared__ int4 w_units[ROWS][UNITS];
    __shared__ float w_scale[HALVES][ROWS][GROUPS];
    __shared__ float w_offset[minimum ? HALVES : 1][ROWS][GROUPS];
    __shared__ int4 a_units[TOKENS][UNITS];
    __shared__ float a_scale[TOKENS][GROUPS];
    // Activation sum times activation scale, per half (or both halves).
    __shared__ float a_correction[minimum ? HALVES : 1][TOKENS][GROUPS];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warp_row = (warp % FLYWEIGHT_WMMA_ROW_WARPS) * (RF * 16);
    const int warp_token = (warp / FLYWEIGHT_WMMA_ROW_WARPS) * (TF * 16);
    const int column = lane & 15;
    const int upper = lane >> 4;
    float acc[TF][RF][8];
    #pragma unroll
    for (int tf = 0; tf < TF; ++tf)
        #pragma unroll
        for (int rf = 0; rf < RF; ++rf)
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[tf][rf][r] = 0.0f;
    for (int base = 0; base < groups_per_row; base += GROUPS) {
        __syncthreads();
        for (int i = threadIdx.x; i < ROWS * GROUPS; i += blockDim.x) {
            const int r = i / GROUPS;
            const int g = i - r * GROUPS;
            float low = 0.0f, high = 0.0f, off_low = 0.0f, off_high = 0.0f;
            int* const decoded = (int*)&w_units[r][g * 2];
            if (row_base + r < output_size && base + g < groups_per_row) {
                decode(packed + (long long)(row_base + r) * blocks_per_row * stride,
                       base + g, decoded, &low, &high, &off_low, &off_high);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) decoded[k] = 0;
            }
            w_scale[0][r][g] = low;
            if (!same) w_scale[HALVES - 1][r][g] = high;
            if (minimum) {
                w_offset[0][r][g] = off_low;
                if (!same) w_offset[HALVES - 1][r][g] = off_high;
            }
        }
        for (int i = threadIdx.x; i < TOKENS * GROUPS; i += blockDim.x) {
            const int t = i / GROUPS;
            const int g = i - t * GROUPS;
            if (t < rows && base + g < groups_per_row) {
                const int4* source = (const int4*)(
                    vectors + (long long)t * input_size + (long long)(base + g) * 32);
                const int4 first = source[0], second = source[1];
                a_units[t][g * 2] = first;
                a_units[t][g * 2 + 1] = second;
                const float scale = __half2float(
                    vector_scales[(long long)t * scale_stride + base + g]);
                a_scale[t][g] = scale;
                if (minimum) {
                    int sum_low = 0, sum_high = 0;
                    sum_low = __dp4a(0x01010101, first.x, sum_low);
                    sum_low = __dp4a(0x01010101, first.y, sum_low);
                    sum_low = __dp4a(0x01010101, first.z, sum_low);
                    sum_low = __dp4a(0x01010101, first.w, sum_low);
                    sum_high = __dp4a(0x01010101, second.x, sum_high);
                    sum_high = __dp4a(0x01010101, second.y, sum_high);
                    sum_high = __dp4a(0x01010101, second.z, sum_high);
                    sum_high = __dp4a(0x01010101, second.w, sum_high);
                    if (same) {
                        a_correction[0][t][g] = (float)(sum_low + sum_high) * scale;
                    } else {
                        a_correction[0][t][g] = (float)sum_low * scale;
                        a_correction[HALVES - 1][t][g] = (float)sum_high * scale;
                    }
                }
            } else {
                a_units[t][g * 2] = make_int4(0, 0, 0, 0);
                a_units[t][g * 2 + 1] = make_int4(0, 0, 0, 0);
                a_scale[t][g] = 0.0f;
                if (minimum) {
                    a_correction[0][t][g] = 0.0f;
                    a_correction[HALVES - 1][t][g] = 0.0f;
                }
            }
        }
        __syncthreads();
        // Not unrolled: with every group's operands in flight the compiler
        // hoists all their shared loads and spills past 256 VGPRs.
        #pragma unroll 1
        for (int g = 0; g < GROUPS; ++g) {
            #pragma unroll
            for (int tf = 0; tf < TF; ++tf) {
                const int tb = warp_token + tf * 16;
                const int4 a_low = a_units[tb + column][g * 2];
                const int4 a_high = a_units[tb + column][g * 2 + 1];
                float as[8], c0[8], c1[8];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int t = tb + 2 * r + upper;
                    as[r] = a_scale[t][g];
                    if (minimum) {
                        c0[r] = a_correction[0][t][g];
                        if (!same) c1[r] = a_correction[HALVES - 1][t][g];
                    }
                }
                #pragma unroll
                for (int rf = 0; rf < RF; ++rf) {
                    const int row = warp_row + rf * 16 + column;
                    const int4 b_low = w_units[row][g * 2];
                    const int4 b_high = w_units[row][g * 2 + 1];
                    const flyweight_wmma_v8i zero = {0, 0, 0, 0, 0, 0, 0, 0};
                    const float wl = w_scale[0][row][g];
                    if (same) {
                        flyweight_wmma_v8i dot = flyweight_wmma_s8(a_low, b_low, zero);
                        dot = flyweight_wmma_s8(a_high, b_high, dot);
                        const float wo = minimum ? w_offset[0][row][g] : 0.0f;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            float value = (float)dot[r] * wl * as[r];
                            if (minimum) value -= wo * c0[r];
                            acc[tf][rf][r] += value;
                        }
                    } else {
                        const flyweight_wmma_v8i low_dot = flyweight_wmma_s8(a_low, b_low, zero);
                        const flyweight_wmma_v8i high_dot = flyweight_wmma_s8(a_high, b_high, zero);
                        const float wh = w_scale[HALVES - 1][row][g];
                        const float wol = minimum ? w_offset[0][row][g] : 0.0f;
                        const float woh = minimum ? w_offset[HALVES - 1][row][g] : 0.0f;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            float value = ((float)low_dot[r] * wl + (float)high_dot[r] * wh) * as[r];
                            if (minimum) value -= wol * c0[r] + woh * c1[r];
                            acc[tf][rf][r] += value;
                        }
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int tf = 0; tf < TF; ++tf)
        #pragma unroll
        for (int rf = 0; rf < RF; ++rf) {
            const int r_out = row_base + warp_row + rf * 16 + column;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int t = warp_token + tf * 16 + 2 * r + upper;
                if (r_out < output_size && t < rows)
                    outputs[(long long)t * output_size + r_out] = acc[tf][rf][r];
            }
        }
}

#define FLYWEIGHT_Q8_WMMA_KERNEL(name, minimum, same, stride, call)               \
extern "C" __global__ __launch_bounds__(FLYWEIGHT_WMMA_THREADS)                \
void name(                                                                     \
    const unsigned char* packed, const signed char* vectors,                   \
    const __half* vector_scales, float* outputs,                               \
    const int input_size, const int output_size,                               \
    const int rows_total, const int scale_stride) {                            \
    flyweight_q8_wmma<minimum, same>(                                          \
        [](const unsigned char* row, int group, int* words, float* low,        \
           float* high, float* off_low, float* off_high) { call; },            \
        stride, packed, vectors, vector_scales, outputs, input_size,           \
        output_size, rows_total, scale_stride);                                \
}
// Two-scale decoders (low, high). `same` when both halves carry one scale.
#define FLYWEIGHT_Q8_WMMA(name, decode_fn, stride, same)                       \
    FLYWEIGHT_Q8_WMMA_KERNEL(name, false, same, stride,                        \
        (void)off_low; (void)off_high; decode_fn(row, group, words, low, high))
// Decoders that also return the sub-block minimum (the _MIN families).
#define FLYWEIGHT_Q8_WMMA_MIN(name, decode_fn, stride, same)                   \
    FLYWEIGHT_Q8_WMMA_KERNEL(name, true, same, stride,                         \
        decode_fn(row, group, words, low, high, off_low, off_high))
#else
#define FLYWEIGHT_Q8_WMMA(name, decode_fn, stride, same)
#define FLYWEIGHT_Q8_WMMA_MIN(name, decode_fn, stride, same)
#endif
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// FLYWEIGHT_Q8_MMQ_MIN driven by a block table -- the routed form for the
// asymmetric K-quants.
//
// Q4_K, Q5_K and Q2_K are what most MoE checkpoints in the wild actually ship,
// and they cannot use FLYWEIGHT_Q8_MMQ_ROUTED: their weights carry a per-group
// minimum that has to be cancelled with the activation's own sum, which is the
// four extra staged arrays here. So the routed treatment applies twice, once
// per macro. The staging loop is the only thing that changes, exactly as in the
// plain form: blockIdx.y picks a route-block, its expert comes from
// block_experts, and a slot's token is sorted_routes[slot] / top_k.
//
// 64 rows x 32 tokens, 16 warps, ~19.5 KB of shared. The token dimension is 32
// to match flyweight::v2::moe::kMmqBlockSize; the rows follow from keeping the
// same 512 threads the unrouted _MIN uses. No block_shift/group_shift
// parameters here, unlike the plain routed macro: every format that needs the
// minimum correction is 256-element super-blocked, so there is nothing to vary.
#define FLYWEIGHT_MOE_MMQ_MIN_ROW_WARPS 4
#define FLYWEIGHT_MOE_MMQ_MIN_TOKEN_WARPS 4
#define FLYWEIGHT_MOE_MMQ_MIN_ROWS (FLYWEIGHT_MOE_MMQ_MIN_ROW_WARPS * 16)
#define FLYWEIGHT_MOE_MMQ_MIN_TOKENS (FLYWEIGHT_MOE_MMQ_MIN_TOKEN_WARPS * 8)
#define FLYWEIGHT_Q8_MMQ_MIN_ROUTED(name, decode_fn, stride) \
extern "C" __global__ void name(                                                                     \
    const unsigned long long* expert_ptrs, const int* block_experts,           \
    const int* sorted_routes, const signed char* vectors,                      \
    const __half* vector_scales, float* outputs,                               \
    const int input_size, const int output_size,                               \
    const int top_k, const int scale_stride, const int blocks,                \
    const float* expert_scales                                                 \
) {                                                                            \
    const int row_base = blockIdx.x * FLYWEIGHT_MOE_MMQ_MIN_ROWS;              \
    const int route_block = blockIdx.y;                                        \
    if (row_base >= output_size || route_block >= blocks) return;              \
    /* One factor per expert (NVFP4's weight_scale_2); null means 1.   */\
    const float expert_scale = expert_scales                                \
        ? expert_scales[block_experts[route_block]] : 1.0f;                \
    const int slot_base = route_block * (FLYWEIGHT_MOE_MMQ_MIN_TOKENS * 1); \
    const unsigned char* packed =                                              \
        (const unsigned char*)expert_ptrs[block_experts[route_block]];         \
    const int blocks_per_row = input_size >> 8;                                \
    const int groups_per_row = blocks_per_row << 3;                            \
    __shared__ int w_words[FLYWEIGHT_MOE_MMQ_MIN_ROWS][FLYWEIGHT_MMQ_GROUPS][9]; \
    __shared__ float w_low[FLYWEIGHT_MOE_MMQ_MIN_ROWS][FLYWEIGHT_MMQ_GROUPS];  \
    __shared__ float w_high[FLYWEIGHT_MOE_MMQ_MIN_ROWS][FLYWEIGHT_MMQ_GROUPS]; \
    __shared__ float w_off_low[FLYWEIGHT_MOE_MMQ_MIN_ROWS][FLYWEIGHT_MMQ_GROUPS]; \
    __shared__ float w_off_high[FLYWEIGHT_MOE_MMQ_MIN_ROWS][FLYWEIGHT_MMQ_GROUPS]; \
    __shared__ int a_words[FLYWEIGHT_MOE_MMQ_MIN_TOKENS * 1][FLYWEIGHT_MMQ_GROUPS][9]; \
    __shared__ float a_scale[FLYWEIGHT_MOE_MMQ_MIN_TOKENS * 1][FLYWEIGHT_MMQ_GROUPS]; \
    __shared__ float a_sum_low[FLYWEIGHT_MOE_MMQ_MIN_TOKENS * 1][FLYWEIGHT_MMQ_GROUPS]; \
    __shared__ float a_sum_high[FLYWEIGHT_MOE_MMQ_MIN_TOKENS * 1][FLYWEIGHT_MMQ_GROUPS]; \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    const int warp_row = (warp / FLYWEIGHT_MOE_MMQ_MIN_TOKEN_WARPS) * 16;      \
    const int warp_token =                                                     \
        (warp % FLYWEIGHT_MOE_MMQ_MIN_TOKEN_WARPS) * (1 * 8);        \
    const int quad = lane >> 2;                                                \
    const int slot = lane & 3;                                                 \
    float acc[1][4];                                                 \
    _Pragma("unroll")                                                          \
    for (int tf = 0; tf < 1; ++tf)                                   \
        _Pragma("unroll")                                                      \
        for (int item = 0; item < 4; ++item) acc[tf][item] = 0.0f;             \
    for (int base = 0; base < groups_per_row; base += FLYWEIGHT_MMQ_GROUPS) {  \
        __syncthreads();                                                       \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MOE_MMQ_MIN_ROWS * FLYWEIGHT_MMQ_GROUPS;            \
             i += blockDim.x) {                                                \
            const int r = i / FLYWEIGHT_MMQ_GROUPS;                            \
            const int g = i - r * FLYWEIGHT_MMQ_GROUPS;                        \
            float low = 0.0f, high = 0.0f, off_low = 0.0f, off_high = 0.0f;    \
            if (row_base + r < output_size && base + g < groups_per_row) {     \
                decode_fn(packed + (long long)(row_base + r)                   \
                              * blocks_per_row * stride,                       \
                          base + g, w_words[r][g], &low, &high,                \
                          &off_low, &off_high);                                \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 8; ++k) w_words[r][g][k] = 0;              \
            }                                                                  \
            w_low[r][g] = low;                                                 \
            w_high[r][g] = high;                                               \
            w_off_low[r][g] = off_low;                                         \
            w_off_high[r][g] = off_high;                                       \
        }                                                                      \
        for (int i = threadIdx.x;                                              \
             i < FLYWEIGHT_MOE_MMQ_MIN_TOKENS * 1 * FLYWEIGHT_MMQ_GROUPS; \
             i += blockDim.x) {                                                \
            const int t = i / FLYWEIGHT_MMQ_GROUPS;                            \
            const int g = i - t * FLYWEIGHT_MMQ_GROUPS;                        \
            const int route = sorted_routes[slot_base + t];                    \
            if (route >= 0 && base + g < groups_per_row) {                     \
                const long long token = top_k > 0                              \
                    ? (long long)(route / top_k) : (long long)(slot_base + t); \
                const int4* source = (const int4*)(                            \
                    vectors + token * input_size                               \
                    + (long long)(base + g) * 32);                             \
                const int4 first = source[0], second = source[1];              \
                a_words[t][g][0] = first.x;  a_words[t][g][1] = first.y;       \
                a_words[t][g][2] = first.z;  a_words[t][g][3] = first.w;       \
                a_words[t][g][4] = second.x; a_words[t][g][5] = second.y;      \
                a_words[t][g][6] = second.z; a_words[t][g][7] = second.w;      \
                int sum_low = 0, sum_high = 0;                                 \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 4; ++k) {                                  \
                    sum_low = __dp4a(0x01010101, a_words[t][g][k], sum_low);   \
                    sum_high =                                                 \
                        __dp4a(0x01010101, a_words[t][g][4 + k], sum_high);    \
                }                                                              \
                a_sum_low[t][g] = (float)sum_low;                              \
                a_sum_high[t][g] = (float)sum_high;                            \
                a_scale[t][g] = __half2float(                                  \
                    vector_scales[token * scale_stride + base + g]);           \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 8; ++k) a_words[t][g][k] = 0;              \
                a_scale[t][g] = 0.0f;                                          \
                a_sum_low[t][g] = 0.0f;                                        \
                a_sum_high[t][g] = 0.0f;                                       \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
        _Pragma("unroll")                                                      \
        for (int g = 0; g < FLYWEIGHT_MMQ_GROUPS; ++g) {                       \
            /* The weight fragments and their scales are read once per group  */ \
            /* and reused for every token fragment the warp owns.             */ \
            int frag_low[2], frag_high[2];                                     \
            frag_low[0] = w_words[warp_row + quad][g][slot];                   \
            frag_low[1] = w_words[warp_row + quad + 8][g][slot];               \
            frag_high[0] = w_words[warp_row + quad][g][4 + slot];              \
            frag_high[1] = w_words[warp_row + quad + 8][g][4 + slot];          \
            const float wl0 = w_low[warp_row + quad][g];                       \
            const float wl1 = w_low[warp_row + quad + 8][g];                   \
            const float wh0 = w_high[warp_row + quad][g];                      \
            const float wh1 = w_high[warp_row + quad + 8][g];                  \
            const float ol0 = w_off_low[warp_row + quad][g];                   \
            const float ol1 = w_off_low[warp_row + quad + 8][g];               \
            const float oh0 = w_off_high[warp_row + quad][g];                  \
            const float oh1 = w_off_high[warp_row + quad + 8][g];              \
            _Pragma("unroll")                                                  \
            for (int tf = 0; tf < 1; ++tf) {                         \
                const int tb = warp_token + tf * 8;                            \
                int low_dot[4] = {0, 0, 0, 0};                                 \
                int high_dot[4] = {0, 0, 0, 0};                                \
                mma_m16n8k16_s8(                                               \
                    low_dot, frag_low, a_words[tb + quad][g][slot]);           \
                mma_m16n8k16_s8(                                               \
                    high_dot, frag_high, a_words[tb + quad][g][4 + slot]);     \
                _Pragma("unroll")                                              \
                for (int item = 0; item < 4; ++item) {                         \
                    const int t = tb + slot * 2 + (item & 1);                  \
                    const float wl = (item < 2) ? wl0 : wl1;                   \
                    const float wh = (item < 2) ? wh0 : wh1;                   \
                    const float ol = (item < 2) ? ol0 : ol1;                   \
                    const float oh = (item < 2) ? oh0 : oh1;                   \
                    acc[tf][item] += ((float)low_dot[item] * wl                \
                                  - a_sum_low[t][g] * ol                       \
                                  + (float)high_dot[item] * wh                 \
                                  - a_sum_high[t][g] * oh)                     \
                        * a_scale[t][g];                                       \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    _Pragma("unroll")                                                          \
    for (int tf = 0; tf < 1; ++tf)                                   \
        _Pragma("unroll")                                                      \
        for (int item = 0; item < 4; ++item) {                                 \
            const int r = row_base + warp_row + ((item < 2) ? quad : quad + 8); \
            const int t = warp_token + tf * 8 + slot * 2 + (item & 1);         \
            if (r < output_size)                                               \
                outputs[(long long)(slot_base + t) * output_size + r] =        \
                    sorted_routes[slot_base + t] >= 0 ? acc[tf][item] * expert_scale : 0.0f;  \
        }                                                                      \
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// One warp per output row, eight rows per block, argmax fused in. The LM head
// is ~250k rows of only ~160 groups each, so a block per row would spend most
// of its time in the cross-warp reduction; a warp per row keeps the reduction
// in registers. Same packed (ordered-float << 32 | ~row) result as the
// per-element LM-head kernels.
#define FLYWEIGHT_Q8_LM_HEAD(name, group_fn, stride)                             \
extern "C" __global__ void name(                                               \
    const unsigned char* packed, const signed char* vector,                    \
    const __half* vector_scales, unsigned long long* winners,                  \
    const int input_size, const int output_size                                \
) {                                                                            \
    __shared__ unsigned long long warp_best[8];                                \
    const int lane = threadIdx.x & 31;                                         \
    const int warp = threadIdx.x >> 5;                                         \
    const int row = blockIdx.x * 8 + warp;                                     \
    if (lane == 0) warp_best[warp] = 0ull;                                     \
    __syncthreads();                                                           \
    if (row < output_size) {                                                   \
        const int groups_per_row = input_size >> 5;                            \
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(        const unsigned char* row_data =                                        \
            q8_weight_row(packed, row, input_size, stride);                    \
        float partial = 0.0f;                                                  \
        for (int g = lane; g < groups_per_row; g += 32)                        \
            partial += group_fn(row_data, vector, vector_scales, g);           \
        for (int offset = 16; offset > 0; offset >>= 1)                        \
            partial += __shfl_down_sync(0xffffffffu, partial, offset);         \
        if (lane == 0) {                                                       \
            const unsigned int bits = __float_as_uint(partial);                \
            const unsigned int ordered =                                       \
                bits ^ (((int)bits < 0) ? 0xffffffffu : 0x80000000u);          \
            warp_best[warp] = ((unsigned long long)ordered << 32)              \
                | (unsigned int)(0xffffffffu - (unsigned int)row);             \
        }                                                                      \
    }                                                                          \
    __syncthreads();                                                           \
    if (threadIdx.x == 0) {                                                    \
        unsigned long long best = warp_best[0];                                \
        for (int i = 1; i < 8; ++i) best = max(best, warp_best[i]);            \
        atomicMax(winners, best);                                              \
    }                                                                          \
}


// Q5_K against a Q8-blocked activation. A 32-value Q8 block lines up exactly
// with one Q5_K sub-block, so a single (scale, min) pair covers it and the
// affine reconstruction needs just the weight dot and the activation sum. The
// 5th bit comes from the shared qh array and ORs straight into the nibble.
__device__ __forceinline__ float q5k_q8_group(
    const unsigned char* row_data,
    const signed char* vector,
    const __half* vector_scales,
    const int linear_group
) {
    float partial = 0.0f;

        const int block = linear_group >> 3;
        const int sub_block = linear_group & 7;
        const int group = sub_block >> 1;
        const int sub = sub_block & 1;
        const unsigned char* base = row_data + block * 176;
        const unsigned char* quants = base + 48 + group * 32;
        const unsigned char* highs = base + 16;
        const int shift = sub * 4;
        const int bit_shift = 2 * group + sub;
        const signed char* activations = vector + linear_group * 32;

        // 176-byte super-blocks with qs at +48 and qh at +16: everything here
        // is 16-byte aligned, so weights, high bits and activations all load as
        // int4. See the Q4_K kernel for why the load count is what matters.
        const int4* quant_vectors = (const int4*)quants;
        const int4* high_vectors = (const int4*)highs;
        const int4* activation_vectors = (const int4*)activations;
        int dot = 0, total = 0;
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int4 packed_quads = quant_vectors[part];
            const int4 high_quads = high_vectors[part];
            const int4 activation_quads = activation_vectors[part];
            const int words[4] = {packed_quads.x, packed_quads.y,
                                  packed_quads.z, packed_quads.w};
            const int highs4[4] = {high_quads.x, high_quads.y,
                                   high_quads.z, high_quads.w};
            const int acts[4] = {activation_quads.x, activation_quads.y,
                                 activation_quads.z, activation_quads.w};
            #pragma unroll
            for (int quad = 0; quad < 4; ++quad) {
                const unsigned int weights =
                    (((unsigned int)words[quad] >> shift) & 0x0f0f0f0fu)
                    | ((((unsigned int)highs4[quad] >> bit_shift)
                        & 0x01010101u) << 4);
                dot = __dp4a((int)weights, acts[quad], dot);
                total = __dp4a(0x01010101, acts[quad], total);
            }
        }
        const float d = __half2float(*((const __half*)base));
        const float dmin = __half2float(*((const __half*)(base + 2)));
        int scale, minimum;
        q5k_scale_min(base + 4, sub_block, &scale, &minimum);
        partial += __half2float(vector_scales[linear_group])
            * (d * (float)scale * (float)dot
               - dmin * (float)minimum * (float)total);
    return partial;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(FLYWEIGHT_Q8_MATVEC(q5k_q8_matvec_transposed_warp, q5k_q8_group, 176)
FLYWEIGHT_Q8_LM_HEAD(q5k_q8_lm_head_argmax_warp, q5k_q8_group, 176)

// q5k_q8_group with the dot lifted out. Same sub-block geometry as Q4_K, plus
// the fifth bit from the qh plane.
__device__ __forceinline__ void q5k_q8_decode(
    const unsigned char* row_data, const int linear_group, int* words,
    float* scale_low, float* scale_high,
    float* offset_low, float* offset_high) {
    const int block = linear_group >> 3;
    const int sub_block = linear_group & 7;
    const int group = sub_block >> 1;
    const int sub = sub_block & 1;
    const unsigned char* base = row_data + block * 176;
    int scale, minimum;
    q5k_scale_min(base + 4, sub_block, &scale, &minimum);
    const unsigned char* quants = base + 48 + group * 32;
    const unsigned char* highs = base + 16;
    const int shift = sub * 4;
    const int bit_shift = 2 * group + sub;
    const int4* quant_vectors = (const int4*)quants;
    const int4* high_vectors = (const int4*)highs;
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int4 packed_quads = quant_vectors[part];
        const int4 high_quads = high_vectors[part];
        const int quads[4] = {packed_quads.x, packed_quads.y,
                              packed_quads.z, packed_quads.w};
        const int high4[4] = {high_quads.x, high_quads.y,
                              high_quads.z, high_quads.w};
        #pragma unroll
        for (int step = 0; step < 4; ++step)
            words[part * 4 + step] = (int)(
                (((unsigned int)quads[step] >> shift) & 0x0f0f0f0fu)
                | ((((unsigned int)high4[step] >> bit_shift) & 0x01010101u)
                   << 4));
    }
    const float d = __half2float(*((const __half*)base));
    const float dmin = __half2float(*((const __half*)(base + 2)));
    *scale_low = *scale_high = d * (float)scale;
    *offset_low = *offset_high = dmin * (float)minimum;
}

FLYWEIGHT_Q8_MATVEC_ROWS_MIN(q5k_q8_matvec_transposed_rows, q5k_q8_decode, 176)
FLYWEIGHT_Q8_LM_HEAD_ROWS_MIN(q5k_q8_lm_head_argmax_warp, q5k_q8_decode, 176)
FLYWEIGHT_Q8_MMQ_MIN(q5k_q8_mmq, q5k_q8_decode, 176)
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(FLYWEIGHT_Q8_MMQ_ONE_MIN(q5k_q8_mmq_one, q5k_q8_decode, 176)
FLYWEIGHT_Q8_WMMA_MIN(q5k_q8_mmq_wmma, q5k_q8_decode, 176, true)
FLYWEIGHT_Q8_MMQ_MIN_ROUTED(q5k_q8_mmq_routed, q5k_q8_decode, 176)
FLYWEIGHT_Q8_MMQ_MIN_ROUTED_WIDE(q5k_q8_mmq_routed_w, q5k_q8_decode, 176)


// One Q5_K row per warp. The generic value-at-a-time kernel reloads the block
// scales and recomputes the block/within divisions for all eight values owned
// by a lane. Decode those values together, as the Q6_K path does below.
__device__ __forceinline__ float q5k_row_dot_warp(
    const unsigned char* packed, const float* vector,
    int row, int input_size, int lane
) {
    const int blocks = input_size >> 8;
    const unsigned char* row_data =
        packed + (long long)row * blocks * 176;
    float partial = 0.0f;
    for (int block = 0; block < blocks; ++block) {
        const unsigned char* base = row_data + block * 176;
        const float d = __half2float(*((const __half*)base));
        const float dmin = __half2float(*((const __half*)(base + 2)));
        const unsigned char* scales = base + 4;
        int lane_scale = 0, lane_minimum = 0;
        if (lane < 8)
            q5k_scale_min(scales, lane, &lane_scale, &lane_minimum);
        const unsigned char high = base[16 + lane];
        const int input_base = block << 8;
        #pragma unroll
        for (int group = 0; group < 4; ++group) {
            const unsigned char low = base[48 + group * 32 + lane];
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int index = group * 2 + sub;
                const int scale = __shfl_sync(
                    0xffffffffu, lane_scale, index);
                const int minimum = __shfl_sync(
                    0xffffffffu, lane_minimum, index);
                const int quant =
                    (sub == 0 ? (low & 15) : (low >> 4))
                    | (((high >> index) & 1) << 4);
                partial = fmaf(
                    d * (float)(scale * quant)
                        - dmin * (float)minimum,
                    vector[input_base + group * 64 + sub * 32 + lane],
                    partial);
            }
        }
    }
    return partial;
}

extern "C" __global__
void q5k_matvec_transposed(
    const unsigned char* packed, const float* vector, float* output,
    const int input_size, const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x)
        partial += q5k_value(packed, row * input_size + input) * vector[input];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

extern "C" __global__
void q5k_swiglu_transposed(
    const unsigned char* gate_packed,
    const unsigned char* up_packed,
    const float* vector,
    float* activated,
    const int input_size,
    const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float gate = 0.0f;
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const float value = vector[input];
        const int absolute = row * input_size + input;
        gate += q5k_value(gate_packed, absolute) * value;
        up += q5k_value(up_packed, absolute) * value;
    }
    gate = block_reduce_sum(gate);
    up = block_reduce_sum(up);
    if (threadIdx.x == 0)
        activated[row] = (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Four weights per step instead of one. q5k_value redid the whole superblock
// preamble for EVERY weight -- the d/dmin half loads, the 6-bit scale/min
// unpack, and three single-byte fetches -- so a 32-weight sub-block paid for
// its metadata 32 times and every quantized byte arrived on its own load. That
// is what put this kernel at 14% of device bandwidth while being 45% of the
// GPU's decode token (see plans/paged-kv-cache.md phase 1b's profile).
//
// Hoisting the preamble to once per four weights and taking the nibble and
// high-bit planes as words leaves the per-weight arithmetic identical -- `ds`
// is the same product `d * scale` the scalar path formed, so each weight
// decodes to the same float. Only the ORDER the products accumulate in
// changes, which moves results at ulp scale; the gate for this is greedy
// token identity, not bit identity.
__device__ __forceinline__ float q5k_quad(
    const unsigned char* base, int rem, int si, const float* vec
) {
    const float d = __half2float(*(const __half*)base);
    const float dmin = __half2float(*((const __half*)(base + 2)));
    int scale, minimum;
    q5k_scale_min(base + 4, si, &scale, &minimum);
    const float ds = d * (float)scale;
    const float dm = dmin * (float)minimum;
    const int group = rem >> 6;
    const int sub = (rem >> 5) & 1;
    const int j = rem & 31;
    const unsigned int ql =
        *(const unsigned int*)(base + 48 + (group << 5) + j);
    const unsigned int qh = *(const unsigned int*)(base + 16 + j);
    float sum = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const unsigned int lo = (ql >> (b << 3)) & 0xffu;
        const unsigned int hb = (qh >> (b << 3)) & 0xffu;
        const int nib = sub ? (int)(lo >> 4) : (int)(lo & 15u);
        const int quant = nib + 16 * (int)((hb >> si) & 1u);
        sum += (ds * (float)quant - dm) * vec[b];
    }
    return sum;
}

extern "C" __global__
void q5k_grouped_swiglu(
    const unsigned long long* gate_ptrs,
    const unsigned long long* up_ptrs,
    const float* vector,
    float* activated,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int row = blockIdx.x;
    const int expert = blockIdx.y;
    if (row >= output_size || expert >= experts) return;
    const unsigned char* gate_packed =
        (const unsigned char*)gate_ptrs[expert];
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[expert];
    float gate = 0.0f;
    float up = 0.0f;
    // One 32-bit nibble word per step. The absolute index is formed exactly as
    // the scalar path formed it, so no assumption is added about input_size
    // landing on a superblock boundary.
    for (int input = threadIdx.x << 2; input < input_size;
         input += blockDim.x << 2) {
        const long long absolute = (long long)row * input_size + input;
        const long long block = absolute >> 8;
        const int rem = (int)(absolute & 255);
        const int si = ((rem >> 6) << 1) | ((rem >> 5) & 1);
        const float* vec = vector + input;
        gate += q5k_quad(gate_packed + block * 176, rem, si, vec);
        up += q5k_quad(up_packed + block * 176, rem, si, vec);
    }
    gate = block_reduce_sum(gate);
    up = block_reduce_sum(up);
    if (threadIdx.x == 0)
        activated[expert * output_size + row] =
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(

extern "C" __global__
void q5k_grouped_swiglu_rows(
    const unsigned long long* gate_ptrs,
    const unsigned long long* up_ptrs,
    const int* counts,
    const float* vectors,
    float* activated,
    const int input_size,
    const int output_size,
    const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int rank = route - token * top_k;
    if (row >= output_size || token >= rows || rank >= counts[token]) return;
    const unsigned char* gate_packed =
        (const unsigned char*)gate_ptrs[route];
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[route];
    const float* vector = vectors + token * input_size;
    float gate = 0.0f;
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const float value = vector[input];
        const int absolute = row * input_size + input;
        gate += q5k_value(gate_packed, absolute) * value;
        up += q5k_value(up_packed, absolute) * value;
    }
    gate = block_reduce_sum(gate);
    up = block_reduce_sum(up);
    if (threadIdx.x == 0)
        activated[route * output_size + row] =
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}

extern "C" __global__
void q5k_grouped_relu2(
    const unsigned long long* up_ptrs,
    const float* vector,
    float* activated,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int row = blockIdx.x;
    const int expert = blockIdx.y;
    if (row >= output_size || expert >= experts) return;
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[expert];
    float up = 0.0f;
    for (int input = threadIdx.x << 2; input < input_size;
         input += blockDim.x << 2) {
        const long long absolute = (long long)row * input_size + input;
        const long long block = absolute >> 8;
        const int rem = (int)(absolute & 255);
        const int si = ((rem >> 6) << 1) | ((rem >> 5) & 1);
        const float* vec = vector + input;
        up += q5k_quad(up_packed + block * 176, rem, si, vec);
    }
    up = block_reduce_sum(up);
    if (threadIdx.x == 0) {
        const float val = fmaxf(0.0f, up);
        activated[expert * output_size + row] = val * val;
    }
}

extern "C" __global__
void q5k_grouped_relu2_rows(
    const unsigned long long* up_ptrs,
    const int* counts,
    const float* vectors,
    float* activated,
    const int input_size,
    const int output_size,
    const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int rank = route - token * top_k;
    if (row >= output_size || token >= rows || rank >= counts[token]) return;
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[route];
    const float* vector = vectors + token * input_size;
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const float value = vector[input];
        const int absolute = row * input_size + input;
        up += q5k_value(up_packed, absolute) * value;
    }
    up = block_reduce_sum(up);
    if (threadIdx.x == 0) {
        const float val = fmaxf(0.0f, up);
        activated[route * output_size + row] = val * val;
    }
}

extern "C" __global__
void q5k_grouped_accumulate(
    const unsigned long long* down_ptrs,
    const float* activated,
    float* output,
    const float* weights,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    // The scalar form rebuilt the superblock preamble once per expert PER
    // WEIGHT, the expert loop sitting inside the element loop. Stepping four
    // weights at a time hoists it, and the route weight factors out over the
    // quad rather than multiplying every element.
    for (int input = threadIdx.x << 2; input < input_size;
         input += blockDim.x << 2) {
        const long long absolute = (long long)row * input_size + input;
        const long long block = absolute >> 8;
        const int rem = (int)(absolute & 255);
        const int si = ((rem >> 6) << 1) | ((rem >> 5) & 1);
        float combined = 0.0f;
        for (int expert = 0; expert < experts; ++expert) {
            const unsigned char* packed =
                (const unsigned char*)down_ptrs[expert] + block * 176;
            combined += weights[expert] * q5k_quad(
                packed, rem, si,
                activated + (long long)expert * input_size + input);
        }
        partial += combined;
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] += partial;
}

extern "C" __global__
void q5k_grouped_accumulate_rows(
    const unsigned long long* down_ptrs,
    const float* activated,
    float* output,
    const float* weights,
    const int* counts,
    const int input_size,
    const int output_size,
    const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int token = blockIdx.y;
    if (row >= output_size || token >= rows) return;
    const int base = token * top_k;
    const int count = counts[token];
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        float combined = 0.0f;
        for (int rank = 0; rank < count; ++rank) {
            const int route = base + rank;
            const unsigned char* packed =
                (const unsigned char*)down_ptrs[route];
            combined += weights[route]
                * q5k_value(packed, row * input_size + input)
                * activated[route * input_size + input];
        }
        partial += combined;
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[token * output_size + row] += partial;
}



// Warp-per-row LM-head argmax for the weight types that lacked one. The
// dispatch used to fall through to the Q8_0 kernel for anything it did not
// recognize, which decodes the head as garbage and pins the argmax to a
// constant token.
#define FLYWEIGHT_LM_HEAD_ARGMAX(name, decode)                                    \
extern "C" __global__                                                           \
void name(                                                                      \
    const unsigned char* packed,                                                \
    const float* vector,                                                        \
    unsigned long long* winners,                                                \
    const int input_size,                                                       \
    const int output_size                                                       \
) {                                                                             \
    __shared__ unsigned long long warp_best[8];                                 \
    const int lane = threadIdx.x & 31;                                          \
    const int warp = threadIdx.x >> 5;                                          \
    const int row = blockIdx.x * 8 + warp;                                      \
    if (lane == 0) warp_best[warp] = 0ull;                                      \
    __syncthreads();                                                            \
    if (row < output_size) {                                                    \
        float partial = 0.0f;                                                   \
        for (int input = lane; input < input_size; input += 32)                 \
            partial += decode(packed, row * input_size + input) * vector[input];\
        for (int offset = 16; offset > 0; offset >>= 1)                         \
            partial += __shfl_down_sync(0xffffffff, partial, offset);           \
        if (lane == 0) {                                                        \
            const unsigned int bits = __float_as_uint(partial);                 \
            const unsigned int ordered = bits ^ (                               \
                ((int)bits < 0) ? 0xffffffffu : 0x80000000u                     \
            );                                                                  \
            warp_best[warp] =                                                   \
                ((unsigned long long)ordered << 32)                             \
                | (unsigned int)(0xffffffffu - (unsigned int)row);              \
        }                                                                       \
    }                                                                           \
    __syncthreads();                                                            \
    if (threadIdx.x == 0) {                                                     \
        unsigned long long best = warp_best[0];                                 \
        for (int i = 1; i < 8; ++i) best = max(best, warp_best[i]);             \
        atomicMax(winners, best);                                               \
    }                                                                           \
}

__device__ __forceinline__ float f32_head_value(
    const unsigned char* packed, int absolute
) {
    return ((const float*)packed)[absolute];
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(// IQ2_XXS codebook. Each grid entry is eight bytes packed into a uint64 so a
// lookup is a single load; the sign table maps a 7-bit selector to eight
// sign bits. Both come from the llama.cpp reference tables.
// The IQ codebooks are indexed divergently -- every lane decodes a different
// grid entry -- which is the pathological case for __constant__ memory: the
// constant cache broadcasts one address per cycle and serialises up to 32 ways.
// In global memory these tables are a few KB, stay pinned in L1/L2 and service
// a fully divergent warp in one pass. Measured on the reference SM120 laptop
// this is worth ~5x on the IQ2_XXS matvec and ~11x on IQ3_XXS.
__device__ const unsigned long long kIq2xxsGrid[256] = {
    578721382704613384ULL, 578721382704613419ULL, 578721382704617753ULL, 578721382704622344ULL,
    578721382704622379ULL, 578721382705727513ULL, 578721382705731848ULL, 578721382706907144ULL,
    578721382706907179ULL, 578721382706916104ULL, 578721382706916139ULL, 578721382989826073ULL,
    578721382989830408ULL, 578721382990940168ULL, 578721382990949128ULL, 578721382992119833ULL,
    578721382992124168ULL, 578721383291815944ULL, 578721383291815979ULL, 578721383291824939ULL,
    578721383294109739ULL, 578721455719057433ULL, 578721455719061768ULL, 578721455720171528ULL,
    578721455720175897ULL, 578721456004270088ULL, 578721456306264328ULL, 578721456307383048ULL,
    578721533028468744ULL, 578721533028468779ULL, 578721533030762539ULL, 578721533615671339ULL,
    578740074402285593ULL, 578740074402289928ULL, 578740074403399688ULL, 578740074404579353ULL,
    578740074404583688ULL, 578740074687498248ULL, 578740074687498283ULL, 578740074687507208ULL,
    578740074689792008ULL, 578740074989488153ULL, 578740074989492488ULL, 578740074990602248ULL,
    578740074991786248ULL, 578740147416729608ULL, 578740147416729643ULL, 578740147416738568ULL,
    578740147419023368ULL, 578740147701946667ULL, 578740147704245017ULL, 578740148003932168ULL,
    578740148005046297ULL, 578740224726149913ULL, 578740224727255048ULL, 578740225011353608ULL,
    578740225313347848ULL, 578740225315641608ULL, 578759865611585544ULL, 578759865611589913ULL,
    578759865611594504ULL, 578759865612704008ULL, 578759865613888264ULL, 578759865896798233ULL,
    578759865896802568ULL, 578759865897912328ULL, 578759865897912363ULL, 578759866198797064ULL,
    578759938626033928ULL, 578759938911242248ULL, 578760015935440939ULL, 578760015936559368ULL,
    583506457308694553ULL, 583506457308698888ULL, 583506457309808648ULL, 583506457310988313ULL,
    583506457593907208ULL, 583506457596200968ULL, 583506457895901448ULL, 583506457897011208ULL,
    583506457897015577ULL, 583506530323138568ULL, 583506530323147528ULL, 583506530325432328ULL,
    583506530609465352ULL, 583506530609474347ULL, 583506530910341128ULL, 583506607634848008ULL,
    583506607917766937ULL, 583525149006366728ULL, 583525149006375688ULL, 583525149008660488ULL,
    583525149008664857ULL, 583525149291588377ULL, 583525149593569288ULL, 583525222021933832ULL,
    583525222308317227ULL, 583525299330222088ULL, 583525299331340587ULL, 583544940215666713ULL,
    583544940215671048ULL, 583544940216780808ULL, 583544940500879368ULL, 583544940802869273ULL,
    583545013230110728ULL, 583545013230115097ULL, 583545013819607048ULL, 583545090825848857ULL,
    588573006889486344ULL, 588573006889486379ULL, 588573006889495339ULL, 588573007174703368ULL,
    588573007176992793ULL, 588573007476688904ULL, 588573007476688939ULL, 588573079906233113ULL,
    588573080189152008ULL, 588573157213341704ULL, 588573157213341739ULL, 588591698587158553ULL,
    588591698587162888ULL, 588591698588272648ULL, 588591698872371208ULL, 588591698873489707ULL,
    588591771601602568ULL, 588591771886815257ULL, 588591771889113352ULL, 588591849499330568ULL,
    588611489796467464ULL, 588611489798752264ULL, 588611490384779528ULL, 588611640405530888ULL,
    1803700481349388313ULL, 1803700481349392648ULL, 1803700481350502408ULL, 1803700481350511368ULL,
    1803700481351682073ULL, 1803700481351686408ULL, 1803700481634600968ULL, 1803700481634609928ULL,
    1803700481635719467ULL, 1803700481636894728ULL, 1803700481936590873ULL, 1803700481936595208ULL,
    1803700481937704968ULL, 1803700554363832328ULL, 1803700554366126088ULL, 1803700554651338777ULL,
    1803700554951034888ULL, 1803700554951039257ULL, 1803700631673243673ULL, 1803700631674357768ULL,
    1803700631958465288ULL, 1803700631959574827ULL, 1803700631960759048ULL, 1803719173047060488ULL,
    1803719173047069448ULL, 1803719173049354248ULL, 1803719173634263048ULL, 1803719173635386137ULL,
    1803719246062618667ULL, 1803719246063802632ULL, 1803719323370915848ULL, 1803738964256360473ULL,
    1803738964256364808ULL, 1803738964257474568ULL, 1803738964541573128ULL, 1803738964541577497ULL,
    1803739037270804488ULL, 1803739037557140232ULL, 1803739037558310937ULL, 1803739037858007083ULL,
    1803739114865432857ULL, 1803739115168532488ULL, 1808485555953469448ULL, 1808485555953478408ULL,
    1808485555954583577ULL, 1808485555954592537ULL, 1808485555955763208ULL, 1808485556540672008ULL,
    1808485556540680968ULL, 1808485628967917832ULL, 1808485629253126187ULL, 1808485629557414152ULL,
    1808485706865641497ULL, 1808504248239458312ULL, 1808504248239458347ULL, 1808504320665594667ULL,
    1808504397974997017ULL, 1808504398261328136ULL, 1808524038860441608ULL, 1808524038861555737ULL,
    1808524038861564697ULL, 1808524039147952392ULL, 1808524112160098312ULL, 1808524189184305928ULL,
    1813552105534265608ULL, 1813552105535375368ULL, 1813552105819473928ULL, 1813552105821776648ULL,
    1813552178548705288ULL, 1813552178835036441ULL, 1813552255859239688ULL, 1813552256145623048ULL,
    1813570797231933448ULL, 1813570797231937817ULL, 1813570870247491592ULL, 1813570870247491627ULL,
    1813570870833584392ULL, 1813590588726446123ULL, 3100737174032091144ULL, 3100737174032091179ULL,
    3100737174032100139ULL, 3100737174317303833ULL, 3100737174619293739ULL, 3100737247046539528ULL,
    3100737247047658248ULL, 3100737247331747848ULL, 3100737324357060633ULL, 3100755865729763353ULL,
    3100755865729767688ULL, 3100755865730877448ULL, 3100755865730881817ULL, 3100755866014976008ULL,
    3100755866017269768ULL, 3100755938744207368ULL, 3100755939029424427ULL, 3100755939332528392ULL,
    3100756016053627673ULL, 3100756016338831368ULL, 3100756016341125128ULL, 3100775656939063339ULL,
    3100775729953511688ULL, 3100775807264032793ULL, 3105522248636176648ULL, 3105522248637286408ULL,
    3105522248638470408ULL, 3105522248921384968ULL, 3105522249225668633ULL, 3105522321651734827ULL,
    3105522322237818888ULL, 3105522399245244697ULL, 3105540940333844488ULL, 3105540940336138283ULL,
    3105540940619061512ULL, 3105541013634615321ULL, 3105560732130347033ULL, 3105560804559882248ULL,
    3110588798216964139ULL, 3110588798503290888ULL, 3110588798804171033ULL, 3110588871231417113ULL,
    3110588948540819464ULL, 3110607489915759368ULL, 3110627281410263048ULL, 3110627354138384648ULL,
};
__device__ const unsigned char kIq2xxsSigns[128] = {
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
    48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
    80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
    96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

__device__ __forceinline__ unsigned int iq2xxs_unpack_signs(
    const unsigned char selector
) {
    // The eighth sign is the parity of the seven stored signs. Broadcasting
    // the byte lets the packed comparison intrinsics form four byte masks at
    // once, matching the representation consumed by DP4A.
    const unsigned int parity = __popc((unsigned int)selector) & 1;
    return (unsigned int)(selector ^ (parity << 7)) * 0x01010101u;
}

__device__ __forceinline__ float iq2xxs_value(
    const unsigned char* packed, int absolute
) {
    // 66 bytes per 256 values: d(2) then eight 32-element groups of two uint32.
    // The low word holds four grid indices, the high word four 7-bit sign
    // selectors plus a 4-bit scale in its top nibble.
    const int block = absolute / 256;
    const int within = absolute & 255;
    const unsigned char* base = packed + block * 66;
    const float d = __half2float(*((const __half*)base));
    const int group = within / 32;
    const int rest = within & 31;
    const int quad = rest / 8;
    const int element = rest & 7;
    unsigned int low, high;
    memcpy(&low, base + 2 + group * 8, 4);
    memcpy(&high, base + 2 + group * 8 + 4, 4);
    const float scale = d * (0.5f + (float)(high >> 28)) * 0.25f;
    const unsigned char signs = kIq2xxsSigns[(high >> (7 * quad)) & 127];
    const unsigned long long pattern = kIq2xxsGrid[(low >> (8 * quad)) & 255];
    const float value = (float)((unsigned char)(pattern >> (8 * element)));
    return ((signs >> element) & 1) ? -scale * value : scale * value;
}

extern "C" __global__
void iq2xxs_matvec_transposed(
    const unsigned char* packed,
    const float* vector,
    float* output,
    const int input_size,
    const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x)
        partial += iq2xxs_value(packed, row * input_size + input) * vector[input];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

// Decode IQ2_XXS against a vector quantized in independent 32-value Q8
// blocks.  IQ2's codebook magnitudes fit in signed bytes, so the 32 products
// in one weight group reduce to eight DP4A instructions instead of 32
// floating-point weight reconstructions and multiplies.
__device__ __forceinline__ float iq2xxs_q8_group(
    const unsigned char* row_data,
    const signed char* vector,
    const __half* vector_scales,
    const int linear_group
) {
    float partial = 0.0f;

        const int block = linear_group >> 3;
        const int group = linear_group & 7;
        const unsigned char* base = row_data + block * 66;
        unsigned int low, high;
        memcpy(&low, base + 2 + group * 8, 4);
        memcpy(&high, base + 2 + group * 8 + 4, 4);

        // A 66-byte super-block leaves qs 2-byte aligned, so the codebook
        // indices stay on 32-bit loads, but the 32-byte aligned activation
        // block loads as two int4 instead of eight scalars.
        const int4* activation_vectors =
            (const int4*)(vector + linear_group * 32);
        const int4 activation_low = activation_vectors[0];
        const int4 activation_high = activation_vectors[1];
        const int acts[8] = {
            activation_low.x, activation_low.y,
            activation_low.z, activation_low.w,
            activation_high.x, activation_high.y,
            activation_high.z, activation_high.w};

        int dot = 0;
        #pragma unroll
        for (int quad = 0; quad < 4; ++quad) {
            const unsigned int signs =
                iq2xxs_unpack_signs((high >> (7 * quad)) & 127);
            const unsigned long long pattern =
                kIq2xxsGrid[(low >> (8 * quad)) & 255];
            const int masks_first = __vcmpne4(
                signs & 0x08040201u, 0);
            const int masks_second = __vcmpne4(
                signs & 0x80402010u, 0);
            const int weights_first = __vsub4(
                (int)(unsigned int)pattern ^ masks_first, masks_first);
            const int weights_second = __vsub4(
                (int)(unsigned int)(pattern >> 32) ^ masks_second,
                masks_second);
            dot = __dp4a(weights_first, acts[quad * 2], dot);
            dot = __dp4a(weights_second, acts[quad * 2 + 1], dot);
        }
        const int scale = (int)(high >> 27) | 1;
        partial += (float)(dot * scale) * 0.125f
            * __half2float(*((const __half*)base))
            * __half2float(vector_scales[linear_group]);
    return partial;
}

FLYWEIGHT_Q8_MATVEC(iq2xxs_q8_matvec_transposed_warp, iq2xxs_q8_group, 66)
FLYWEIGHT_Q8_LM_HEAD(iq2xxs_q8_lm_head_argmax_warp, iq2xxs_q8_group, 66)
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Batched twin of iq2xxs_q8_group. One scale covers the whole 32-value group
// here, so both halves get it.
__device__ __forceinline__ void iq2xxs_q8_decode(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high) {
    const int block = linear_group >> 3;
    const int group = linear_group & 7;
    const unsigned char* base = row_data + block * 66;
    unsigned int low, high;
    memcpy(&low, base + 2 + group * 8, 4);
    memcpy(&high, base + 2 + group * 8 + 4, 4);
    #pragma unroll
    for (int quad = 0; quad < 4; ++quad) {
        const unsigned int signs =
            iq2xxs_unpack_signs((high >> (7 * quad)) & 127);
        const unsigned long long pattern =
            kIq2xxsGrid[(low >> (8 * quad)) & 255];
        const int masks_first = __vcmpne4(signs & 0x08040201u, 0);
        const int masks_second = __vcmpne4(signs & 0x80402010u, 0);
        words[quad * 2] = __vsub4(
            (int)(unsigned int)pattern ^ masks_first, masks_first);
        words[quad * 2 + 1] = __vsub4(
            (int)(unsigned int)(pattern >> 32) ^ masks_second, masks_second);
    }
    const float scale = (float)((int)(high >> 27) | 1) * 0.125f
        * __half2float(*((const __half*)base));
    *scale_low = scale;
    *scale_high = scale;
}


FLYWEIGHT_Q8_MATVEC_ROWS(iq2xxs_q8_matvec_transposed_rows, iq2xxs_q8_decode, 66)
FLYWEIGHT_Q8_LM_HEAD_ROWS(iq2xxs_q8_lm_head_argmax_warp, iq2xxs_q8_decode, 66)
FLYWEIGHT_Q8_MATMUL_TILED(iq2xxs_q8_matmul_tiled, iq2xxs_q8_decode, 66)
FLYWEIGHT_Q8_MMQ_ROUTED(iq2xxs_q8_mmq_routed, iq2xxs_q8_decode, 66, 8, 3)
FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(iq2xxs_q8_mmq_routed_w, iq2xxs_q8_decode, 66, 8, 3, FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS)


// Decode Q4_K against a vector quantized in independent 32-value Q8 blocks.
// A Q4_K sub-block is exactly 32 values and its reconstruction is affine --
// d*scale*quant - dmin*minimum -- so the whole sub-block dot collapses to
// sum(quant*activation) and sum(activation), eight DP4A pairs, instead of 32
// nibble extractions each repeating the superblock header and scale unpack.
// The Q8 blocks are 32 values too, so block index and sub-block index coincide.
__device__ __forceinline__ float q4k_q8_group(
    const unsigned char* row_data,
    const signed char* vector,
    const __half* vector_scales,
    const int linear_group
) {
    float partial = 0.0f;

        const int block = linear_group >> 3;
        const int sub_block = linear_group & 7;
        const unsigned char* base = row_data + block * 144;

        int scale, minimum;
        q5k_scale_min(base + 4, sub_block, &scale, &minimum);

        // Sub-block j lives in the 32 bytes at qs + (j/2)*32, low nibble for
        // even j and high nibble for odd j -- the same mapping q4k_value
        // recomputes per element.
        const unsigned char* quants = base + 16 + (sub_block >> 1) * 32;
        const int shift = (sub_block & 1) * 4;
        const signed char* activations = vector + linear_group * 32;

        // 16-byte loads: a Q4_K super-block is 144 bytes and qs starts at +16,
        // so both the weight quads and the (32-byte aligned) activation block
        // land on int4 boundaries. This is what separates a bandwidth-bound
        // matvec from a load-issue-bound one -- four loads per group, not
        // sixteen.
        const int4* quant_vectors = (const int4*)quants;
        const int4* activation_vectors = (const int4*)activations;
        int dot = 0, total = 0;
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int4 packed_quads = quant_vectors[part];
            const int4 activation_quads = activation_vectors[part];
            const int words[4] = {packed_quads.x, packed_quads.y,
                                  packed_quads.z, packed_quads.w};
            const int acts[4] = {activation_quads.x, activation_quads.y,
                                 activation_quads.z, activation_quads.w};
            #pragma unroll
            for (int quad = 0; quad < 4; ++quad) {
                const int weights =
                    (int)(((unsigned int)words[quad] >> shift) & 0x0f0f0f0fu);
                dot = __dp4a(weights, acts[quad], dot);
                total = __dp4a(0x01010101, acts[quad], total);
            }
        }
        const float d = __half2float(*((const __half*)base));
        const float dmin = __half2float(*((const __half*)(base + 2)));
        partial += __half2float(vector_scales[linear_group])
            * (d * (float)scale * (float)dot
               - dmin * (float)minimum * (float)total);
    return partial;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(FLYWEIGHT_Q8_MATVEC(q4k_q8_matvec_transposed_warp, q4k_q8_group, 144)
FLYWEIGHT_Q8_LM_HEAD(q4k_q8_lm_head_argmax_warp, q4k_q8_group, 144)

// q4k_q8_group with the dot lifted out, for the batched prompt kernels. A
// 32-value group is exactly one Q4_K sub-block, so both halves share the
// scale and the minimum.
__device__ __forceinline__ void q4k_q8_decode(
    const unsigned char* row_data, const int linear_group, int* words,
    float* scale_low, float* scale_high,
    float* offset_low, float* offset_high) {
    const int block = linear_group >> 3;
    const int sub_block = linear_group & 7;
    const unsigned char* base = row_data + block * 144;
    int scale, minimum;
    q5k_scale_min(base + 4, sub_block, &scale, &minimum);
    const unsigned char* quants = base + 16 + (sub_block >> 1) * 32;
    const int shift = (sub_block & 1) * 4;
    const int4* quant_vectors = (const int4*)quants;
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int4 packed_quads = quant_vectors[part];
        const int quads[4] = {packed_quads.x, packed_quads.y,
                              packed_quads.z, packed_quads.w};
        #pragma unroll
        for (int step = 0; step < 4; ++step)
            words[part * 4 + step] =
                (int)(((unsigned int)quads[step] >> shift) & 0x0f0f0f0fu);
    }
    const float d = __half2float(*((const __half*)base));
    const float dmin = __half2float(*((const __half*)(base + 2)));
    *scale_low = *scale_high = d * (float)scale;
    *offset_low = *offset_high = dmin * (float)minimum;
}

FLYWEIGHT_Q8_MATVEC_ROWS_MIN(q4k_q8_matvec_transposed_rows, q4k_q8_decode, 144)
FLYWEIGHT_Q8_LM_HEAD_ROWS_MIN(q4k_q8_lm_head_argmax_warp, q4k_q8_decode, 144)
FLYWEIGHT_Q8_MMQ_MIN(q4k_q8_mmq, q4k_q8_decode, 144)
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(FLYWEIGHT_Q8_MMQ_ONE_MIN(q4k_q8_mmq_one, q4k_q8_decode, 144)
FLYWEIGHT_Q8_WMMA_MIN(q4k_q8_mmq_wmma, q4k_q8_decode, 144, true)
FLYWEIGHT_Q8_MMQ_MIN_ROUTED(q4k_q8_mmq_routed, q4k_q8_decode, 144)
FLYWEIGHT_Q8_MMQ_MIN_ROUTED_WIDE(q4k_q8_mmq_routed_w, q4k_q8_decode, 144)


__device__ const unsigned int kIq3xxsGrid[256] = {
    67372036u, 67372052u, 67372068u, 67374092u, 67374108u, 67374142u, 67376132u, 67376148u,
    67378188u, 67380244u, 67386908u, 67386924u, 67896332u, 67896348u, 67898372u, 67898388u,
    67900428u, 67900460u, 67902468u, 67902484u, 67904524u, 67906596u, 67911172u, 68420612u,
    68420628u, 68420644u, 68422668u, 68424708u, 68424724u, 68426764u, 68426780u, 68426814u,
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(    68430860u, 68430910u, 68435500u, 68944908u, 68944958u, 68946948u, 68946964u, 68949036u,
    68959748u, 69471260u, 69475390u, 69477412u, 69479486u, 69484060u, 69484076u, 69993484u,
    69993534u, 69999636u, 70003732u, 70523948u, 70530084u, 71175172u, 71175204u, 71175220u,
    71181340u, 71185420u, 201589772u, 201589788u, 201591812u, 201591828u, 201593868u, 201593884u,
    201595908u, 201595924u, 201595940u, 201598014u, 201600004u, 202114052u, 202114068u, 202116108u,
    202118148u, 202118164u, 202638348u, 202638364u, 202640388u, 202640404u, 202642444u, 202644484u,
    202653204u, 203162628u, 203162644u, 203166724u, 203168780u, 203170868u, 203174964u, 203686924u,
    203686956u, 203697156u, 204215300u, 204215332u, 204219444u, 204226060u, 204735532u, 205394964u,
    205399044u, 335807492u, 335807508u, 335809548u, 335809564u, 335811588u, 335811604u, 335811636u,
    335813644u, 335815700u, 336331788u, 336331804u, 336331820u, 336333828u, 336333844u, 336335884u,
    336337924u, 336344092u, 336344126u, 336346628u, 336856068u, 336856084u, 336858124u, 336858174u,
    336860164u, 336860180u, 336862270u, 336864260u, 336866348u, 337380364u, 337382404u, 337382436u,
    337395204u, 337395236u, 337910828u, 337914908u, 338428956u, 338433086u, 338437132u, 338443812u,
    339608588u, 339608604u, 339610676u, 339616812u, 470025228u, 470027268u, 470027284u, 470029324u,
    470029340u, 470035460u, 470037548u, 470040084u, 470549508u, 470549524u, 470553604u, 470555660u,
    470557732u, 470557748u, 471073804u, 471073820u, 471075844u, 471077932u, 471084052u, 471088660u,
    471600140u, 471604252u, 472128516u, 472130622u, 472137236u, 472646660u, 472646708u, 472650772u,
    472656940u, 473173028u, 473177140u, 473183260u, 473832476u, 473838596u, 604242980u, 604245054u,
    604249132u, 604249150u, 604253212u, 604253246u, 604782116u, 605295620u, 605297726u, 605299716u,
    605303812u, 605303860u, 605815870u, 605824044u, 606340132u, 606350348u, 606352420u, 606868524u,
    606872604u, 606879236u, 608044076u, 608046084u, 608046100u, 608050180u, 738462740u, 738468876u,
    738475524u, 738984964u, 738985012u, 738989108u, 738995244u, 739511332u, 739515412u, 739524116u,
    740033556u, 740043804u, 740559876u, 740561948u, 740561982u, 740572692u, 741082132u, 741088268u,
    741616644u, 742265892u, 742269972u, 872682532u, 872686628u, 872686644u, 872690724u, 873206796u,
    873214988u, 873729086u, 873739300u, 874257412u, 874257460u, 874783780u, 875299884u, 875310100u,
    875830300u, 876479516u, 876483596u, 1040450588u, 1040450604u, 1040450622u, 1040452612u, 1040456724u,
    1040460820u, 1040978996u, 1040983044u, 1041501204u, 1041507372u, 1041509396u, 1042023428u, 1042025516u,
    1042029596u, 1042035716u, 1042551820u, 1042555916u, 1043072004u, 1043072020u, 1043076132u, 1043602436u,
};

// Decode IQ3_XXS against a Q8-blocked activation. Structurally the same as the
// IQ2_XXS kernel: one 32-value group is eight qs bytes plus a 4-byte aux word
// carrying the group scale and four 7-bit sign selectors. Each quad indexes two
// codebook entries -- four values wide here rather than eight -- so the eight
// products collapse to two DP4A instructions on sign-corrected bytes.
__device__ __forceinline__ float iq3xxs_q8_group(
    const unsigned char* row_data,
    const signed char* vector,
    const __half* vector_scales,
    const int linear_group
) {
    float partial = 0.0f;

        const int block = linear_group >> 3;
        const int group = linear_group & 7;
        const unsigned char* base = row_data + block * 98;
        const unsigned char* quants = base + 2 + group * 8;
        unsigned int aux;
        memcpy(&aux, base + 66 + group * 4, 4);

        // A 98-byte super-block leaves qs 2-byte aligned, so the codebook
        // indices stay on byte loads; the activation block is 32-byte aligned.
        const int4* activation_vectors =
            (const int4*)(vector + linear_group * 32);
        const int4 activation_low = activation_vectors[0];
        const int4 activation_high = activation_vectors[1];
        const int acts[8] = {
            activation_low.x, activation_low.y,
            activation_low.z, activation_low.w,
            activation_high.x, activation_high.y,
            activation_high.z, activation_high.w};

        int dot = 0;
        #pragma unroll
        for (int quad = 0; quad < 4; ++quad) {
            const unsigned int signs =
                (unsigned int)kIq2xxsSigns[(aux >> (7 * quad)) & 127]
                * 0x01010101u;
            const unsigned int pattern_first =
                kIq3xxsGrid[quants[quad * 2]];
            const unsigned int pattern_second =
                kIq3xxsGrid[quants[quad * 2 + 1]];
            const int masks_first = __vcmpne4(signs & 0x08040201u, 0);
            const int masks_second = __vcmpne4(signs & 0x80402010u, 0);
            const int weights_first =
                __vsub4((int)pattern_first ^ masks_first, masks_first);
            const int weights_second =
                __vsub4((int)pattern_second ^ masks_second, masks_second);
            dot = __dp4a(weights_first, acts[quad * 2], dot);
            dot = __dp4a(weights_second, acts[quad * 2 + 1], dot);
        }
        const float scale = __half2float(*((const __half*)base))
            * (0.5f + (float)(aux >> 28)) * 0.5f;
        partial += (float)dot * scale
            * __half2float(vector_scales[linear_group]);
    return partial;
}

FLYWEIGHT_Q8_MATVEC(iq3xxs_q8_matvec_transposed_warp, iq3xxs_q8_group, 98)
FLYWEIGHT_Q8_LM_HEAD(iq3xxs_q8_lm_head_argmax_warp, iq3xxs_q8_group, 98)
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Batched twin of iq3xxs_q8_group. One scale covers the whole 32-value group
// here, so both halves get it.
__device__ __forceinline__ void iq3xxs_q8_decode(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high) {
    const int block = linear_group >> 3;
    const int group = linear_group & 7;
    const unsigned char* base = row_data + block * 98;
    const unsigned char* quants = base + 2 + group * 8;
    unsigned int aux;
    memcpy(&aux, base + 66 + group * 4, 4);
    #pragma unroll
    for (int quad = 0; quad < 4; ++quad) {
        const unsigned int signs =
            (unsigned int)kIq2xxsSigns[(aux >> (7 * quad)) & 127] * 0x01010101u;
        const unsigned int pattern_first = kIq3xxsGrid[quants[quad * 2]];
        const unsigned int pattern_second = kIq3xxsGrid[quants[quad * 2 + 1]];
        const int masks_first = __vcmpne4(signs & 0x08040201u, 0);
        const int masks_second = __vcmpne4(signs & 0x80402010u, 0);
        words[quad * 2] =
            __vsub4((int)pattern_first ^ masks_first, masks_first);
        words[quad * 2 + 1] =
            __vsub4((int)pattern_second ^ masks_second, masks_second);
    }
    const float scale = __half2float(*((const __half*)base))
        * (0.5f + (float)(aux >> 28)) * 0.5f;
    *scale_low = scale;
    *scale_high = scale;
}

FLYWEIGHT_Q8_MATVEC_ROWS(iq3xxs_q8_matvec_transposed_rows, iq3xxs_q8_decode, 98)
FLYWEIGHT_Q8_LM_HEAD_ROWS(iq3xxs_q8_lm_head_argmax_warp, iq3xxs_q8_decode, 98)
FLYWEIGHT_Q8_MATMUL_TILED(iq3xxs_q8_matmul_tiled, iq3xxs_q8_decode, 98)
FLYWEIGHT_Q8_MMQ_ROUTED(iq3xxs_q8_mmq_routed, iq3xxs_q8_decode, 98, 8, 3)
FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(iq3xxs_q8_mmq_routed_w, iq3xxs_q8_decode, 98, 8, 3, FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS)



__device__ __forceinline__ float iq3xxs_value(
    const unsigned char* packed, int absolute
) {
    // 98 bytes per 256 values: d(2) qs[64] scales[32]. Scale and signs are laid
    // out as in IQ2_XXS, but grid entries are four values wide so each 8-output
    // quad reads two consecutive qs bytes.
    const int block = absolute / 256;
    const int within = absolute & 255;
    const unsigned char* base = packed + block * 98;
    const float d = __half2float(*((const __half*)base));
    const int group = within / 32;
    const int rest = within & 31;
    const int quad = rest / 8;
    const int element = rest & 7;
    unsigned int aux;
    memcpy(&aux, base + 2 + 64 + group * 4, 4);
    const float scale = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    const unsigned char signs = kIq2xxsSigns[(aux >> (7 * quad)) & 127];
    const unsigned int pattern =
        kIq3xxsGrid[base[2 + group * 8 + quad * 2 + (element >> 2)]];
    const float value = (float)((pattern >> (8 * (element & 3))) & 0xffu);
    return ((signs >> element) & 1) ? -scale * value : scale * value;
}

extern "C" __global__
void iq3xxs_matvec_transposed(
    const unsigned char* packed,
    const float* vector,
    float* output,
    const int input_size,
    const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x)
        partial += iq3xxs_value(packed, row * input_size + input) * vector[input];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

__device__ const unsigned long long kIq2sGrid[1024] = {
    578721382704613384ULL, 578721382704613419ULL, 578721382704617753ULL, 578721382704622344ULL,
    578721382704622379ULL, 578721382705727513ULL, 578721382705731848ULL, 578721382705731883ULL,
    578721382705736473ULL, 578721382706907144ULL, 578721382706907179ULL, 578721382706911513ULL,
    578721382706916104ULL, 578721382989826073ULL, 578721382989830408ULL, 578721382989830443ULL,
    578721382989835033ULL, 578721382990940168ULL, 578721382990940203ULL, 578721382990944537ULL,
    578721382990949128ULL, 578721382992119833ULL, 578721382992124168ULL, 578721382992124203ULL,
    578721382992128793ULL, 578721383291815944ULL, 578721383291815979ULL, 578721383291820313ULL,
    578721383291824904ULL, 578721383292930073ULL, 578721383292934408ULL, 578721383294109704ULL,
    578721383294114073ULL, 578721383294118699ULL, 578721455719057433ULL, 578721455719061768ULL,
    578721455719061803ULL, 578721455719066393ULL, 578721455720171528ULL, 578721455720171563ULL,
    578721455720175897ULL, 578721455720180488ULL, 578721455721351193ULL, 578721455721355528ULL,
    578721456004270088ULL, 578721456004270123ULL, 578721456004274457ULL, 578721456004279048ULL,
    578721456005384217ULL, 578721456005388552ULL, 578721456005388587ULL, 578721456005393177ULL,
    578721456006563848ULL, 578721456006568217ULL, 578721456006572808ULL, 578721456306259993ULL,
    578721456306264328ULL, 578721456307374088ULL, 578721456307374123ULL, 578721456307378457ULL,
    578721456308553753ULL, 578721456308558088ULL, 578721533028468744ULL, 578721533028468779ULL,
    578721533028473113ULL, 578721533028477704ULL, 578721533029582873ULL, 578721533029587208ULL,
    578721533030762504ULL, 578721533030771499ULL, 578721533313681433ULL, 578721533313685768ULL,
    578721533313685803ULL, 578721533313690393ULL, 578721533314795528ULL, 578721533314799897ULL,
    578721533615671304ULL, 578721533615675673ULL, 578721533615680299ULL, 578721533616789768ULL,
    578721533617965099ULL, 578740074402285593ULL, 578740074402289928ULL, 578740074402289963ULL,
    578740074402294553ULL, 578740074403399688ULL, 578740074403399723ULL, 578740074403404057ULL,
    578740074403408648ULL, 578740074404579353ULL, 578740074404583688ULL, 578740074404583723ULL,
    578740074404588313ULL, 578740074687498248ULL, 578740074687498283ULL, 578740074687502617ULL,
    578740074687507208ULL, 578740074687507243ULL, 578740074688612377ULL, 578740074688616712ULL,
    578740074688616747ULL, 578740074688621337ULL, 578740074689792008ULL, 578740074689792043ULL,
    578740074689796377ULL, 578740074989488153ULL, 578740074989492488ULL, 578740074989492523ULL,
    578740074989497113ULL, 578740074990602248ULL, 578740074990606617ULL, 578740074990611208ULL,
    578740074991781913ULL, 578740074991786248ULL, 578740147416729608ULL, 578740147416729643ULL,
    578740147416733977ULL, 578740147416738568ULL, 578740147416738603ULL, 578740147417843737ULL,
    578740147417848072ULL, 578740147417848107ULL, 578740147417852697ULL, 578740147419023368ULL,
    578740147419027737ULL, 578740147419032328ULL, 578740147701942297ULL, 578740147701946632ULL,
    578740147701946667ULL, 578740147701951257ULL, 578740147703056392ULL, 578740147703056427ULL,
    578740147703060761ULL, 578740147703065352ULL, 578740147704236057ULL, 578740147704240392ULL,
    578740148003932168ULL, 578740148003932203ULL, 578740148003936537ULL, 578740148003941128ULL,
    578740148005046297ULL, 578740148005050632ULL, 578740148006225928ULL, 578740224726140953ULL,
    578740224726145288ULL, 578740224726145323ULL, 578740224726149913ULL, 578740224727255048ULL,
    578740224727259417ULL, 578740225011353608ULL, 578740225011357977ULL, 578740225011362568ULL,
    578740225012467737ULL, 578740225012472072ULL, 578740225013647368ULL, 578740225313343513ULL,
    578740225313347848ULL, 578740225314457608ULL, 578759865611585544ULL, 578759865611585579ULL,
    578759865611589913ULL, 578759865611594504ULL, 578759865612699673ULL, 578759865612704008ULL,
    578759865612704043ULL, 578759865612708633ULL, 578759865613879304ULL, 578759865613883673ULL,
    578759865613888299ULL, 578759865896798233ULL, 578759865896802568ULL, 578759865896802603ULL,
    578759865896807193ULL, 578759865897912328ULL, 578759865897912363ULL, 578759865897916697ULL,
    578759865897921288ULL, 578759865899091993ULL, 578759865899096328ULL, 578759866198788104ULL,
    578759866198792473ULL, 578759866199906568ULL, 578759866201090859ULL, 578759938626029593ULL,
    578759938626033928ULL, 578759938627143688ULL, 578759938627143723ULL, 578759938627148057ULL,
    578759938627152648ULL, 578759938628323353ULL, 578759938911242248ULL, 578759938911246617ULL,
    578759938911251208ULL, 578759938912356377ULL, 578759938912360712ULL, 578759938913536008ULL,
    578759939213232153ULL, 578759939214346248ULL, 578760015935440904ULL, 578760015936555033ULL,
    578760015936559368ULL, 578760015937734699ULL, 578760015937743624ULL, 578760015937743659ULL,
    578760016221767688ULL, 578760016523766553ULL, 583506457308694553ULL, 583506457308698888ULL,
    583506457308698923ULL, 583506457308703513ULL, 583506457309808648ULL, 583506457309808683ULL,
    583506457309813017ULL, 583506457309817608ULL, 583506457310988313ULL, 583506457310992648ULL,
    583506457310992683ULL, 583506457593907208ULL, 583506457593907243ULL, 583506457593911577ULL,
    583506457593916168ULL, 583506457595021337ULL, 583506457595025672ULL, 583506457595025707ULL,
    583506457595030297ULL, 583506457596200968ULL, 583506457596201003ULL, 583506457596205337ULL,
    583506457596209928ULL, 583506457895897113ULL, 583506457895901448ULL, 583506457895901483ULL,
    583506457897011208ULL, 583506457897015577ULL, 583506457897020168ULL, 583506457898190873ULL,
    583506457898195208ULL, 583506530323138568ULL, 583506530323138603ULL, 583506530323142937ULL,
    583506530323147528ULL, 583506530323147563ULL, 583506530324252697ULL, 583506530324257032ULL,
    583506530324257067ULL, 583506530324261657ULL, 583506530325432328ULL, 583506530325432363ULL,
    583506530325436697ULL, 583506530325441288ULL, 583506530608351257ULL, 583506530608355592ULL,
    583506530608355627ULL, 583506530608360217ULL, 583506530609465352ULL, 583506530609465387ULL,
    583506530609469721ULL, 583506530609474312ULL, 583506530610645017ULL, 583506530610649352ULL,
    583506530910341128ULL, 583506530910341163ULL, 583506530910345497ULL, 583506530910350088ULL,
    583506530911455257ULL, 583506530911459592ULL, 583506607632549913ULL, 583506607632554248ULL,
    583506607632558873ULL, 583506607633664008ULL, 583506607633668377ULL, 583506607634843673ULL,
    583506607634848008ULL, 583506607917762568ULL, 583506607917766937ULL, 583506607918876697ULL,
    583506607918881032ULL, 583506608219752473ULL, 583506608219756808ULL, 583506608220866568ULL,
    583525149006366728ULL, 583525149006366763ULL, 583525149006371097ULL, 583525149006375688ULL,
    583525149007480857ULL, 583525149007485192ULL, 583525149007485227ULL, 583525149007489817ULL,
    583525149008660488ULL, 583525149008664857ULL, 583525149008669448ULL, 583525149291579417ULL,
    583525149291583752ULL, 583525149291583787ULL, 583525149291588377ULL, 583525149292693512ULL,
    583525149292693547ULL, 583525149292697881ULL, 583525149292702472ULL, 583525149293873177ULL,
    583525149293877512ULL, 583525149593569288ULL, 583525149593569323ULL, 583525149593573657ULL,
    583525149593578248ULL, 583525149594683417ULL, 583525149594687752ULL, 583525149595863048ULL,
    583525222020810777ULL, 583525222020815112ULL, 583525222020815147ULL, 583525222020819737ULL,
    583525222021924872ULL, 583525222021924907ULL, 583525222021929241ULL, 583525222021933832ULL,
    583525222023104537ULL, 583525222023108872ULL, 583525222306023432ULL, 583525222306023467ULL,
    583525222306027801ULL, 583525222306032392ULL, 583525222307137561ULL, 583525222307141896ULL,
    583525222308317192ULL, 583525222608013337ULL, 583525222608017672ULL, 583525222609127432ULL,
    583525299330222088ULL, 583525299330226457ULL, 583525299330231048ULL, 583525299331336217ULL,
    583525299331340552ULL, 583525299332515848ULL, 583525299615434777ULL, 583525299615439112ULL,
    583525299616548872ULL, 583525299917424648ULL, 583525299919727403ULL, 583544940215666713ULL,
    583544940215671048ULL, 583544940215671083ULL, 583544940215675673ULL, 583544940216780808ULL,
    583544940216785177ULL, 583544940216789768ULL, 583544940217960473ULL, 583544940500879368ULL,
    583544940500879403ULL, 583544940500883737ULL, 583544940500888328ULL, 583544940501993497ULL,
    583544940501997832ULL, 583544940503173128ULL, 583544940802869273ULL, 583544940802873608ULL,
    583545013230110728ULL, 583545013230110763ULL, 583545013230115097ULL, 583545013230119688ULL,
    583545013231224857ULL, 583545013231229192ULL, 583545013232404488ULL, 583545013515323417ULL,
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(    583545013515327752ULL, 583545013516437512ULL, 583545013517626137ULL, 583545013819607083ULL,
    583545090539526408ULL, 583545090540636168ULL, 583545090824734728ULL, 583545090825853227ULL,
    588573006889486344ULL, 588573006889486379ULL, 588573006889490713ULL, 588573006889495304ULL,
    588573006890600473ULL, 588573006890604808ULL, 588573006890604843ULL, 588573006890609433ULL,
    588573006891780104ULL, 588573006891784473ULL, 588573006891789099ULL, 588573007174699033ULL,
    588573007174703368ULL, 588573007175813128ULL, 588573007175813163ULL, 588573007175817497ULL,
    588573007176997128ULL, 588573007476688904ULL, 588573007476697899ULL, 588573007477807368ULL,
    588573007478991659ULL, 588573079903930393ULL, 588573079903934728ULL, 588573079905044488ULL,
    588573079905044523ULL, 588573079905048857ULL, 588573079906224153ULL, 588573080189143048ULL,
    588573080189143083ULL, 588573080189147417ULL, 588573080190257177ULL, 588573080190261512ULL,
    588573080191436808ULL, 588573080491132953ULL, 588573080491137288ULL, 588573080492247048ULL,
    588573157213341704ULL, 588573157213350699ULL, 588573157215635499ULL, 588573157215644424ULL,
    588573157215644459ULL, 588573157498558728ULL, 588573157499668488ULL, 588573157800553224ULL,
    588573157800553259ULL, 588573157802846984ULL, 588591698587158553ULL, 588591698587162888ULL,
    588591698587162923ULL, 588591698587167513ULL, 588591698588272648ULL, 588591698588277017ULL,
    588591698588281608ULL, 588591698589452313ULL, 588591698589456648ULL, 588591698872371208ULL,
    588591698872371243ULL, 588591698872375577ULL, 588591698872380168ULL, 588591698873485337ULL,
    588591698873489672ULL, 588591698874664968ULL, 588591699174361113ULL, 588591699174365448ULL,
    588591699175475208ULL, 588591771601602568ULL, 588591771601606937ULL, 588591771601611528ULL,
    588591771602716697ULL, 588591771602721032ULL, 588591771603896328ULL, 588591771886815257ULL,
    588591771886819592ULL, 588591771887929352ULL, 588591771889113387ULL, 588591772188805128ULL,
    588591848911013913ULL, 588591848911018248ULL, 588591848912128008ULL, 588591849196226568ULL,
    588591849197349657ULL, 588611489796458504ULL, 588611489796462873ULL, 588611489797572633ULL,
    588611489797576968ULL, 588611490081671193ULL, 588611490081675528ULL, 588611490082785288ULL,
    588611490383670059ULL, 588611490385963819ULL, 588611562810902553ULL, 588611562810906888ULL,
    588611562812016648ULL, 588611563399223577ULL, 588611640120322859ULL, 588611640122607659ULL,
    588611640407824648ULL, 588611640707525384ULL, 588611640707525419ULL, 1803700481349388313ULL,
    1803700481349392648ULL, 1803700481349392683ULL, 1803700481349397273ULL, 1803700481350502408ULL,
    1803700481350502443ULL, 1803700481350506777ULL, 1803700481350511368ULL, 1803700481350511403ULL,
    1803700481351682073ULL, 1803700481351686408ULL, 1803700481351686443ULL, 1803700481634600968ULL,
    1803700481634601003ULL, 1803700481634605337ULL, 1803700481634609928ULL, 1803700481634609963ULL,
    1803700481635715097ULL, 1803700481635719432ULL, 1803700481635719467ULL, 1803700481635724057ULL,
    1803700481636894728ULL, 1803700481636894763ULL, 1803700481636899097ULL, 1803700481936590873ULL,
    1803700481936595208ULL, 1803700481937704968ULL, 1803700481937709337ULL, 1803700481937713928ULL,
    1803700481938884633ULL, 1803700481938888968ULL, 1803700554363832328ULL, 1803700554363832363ULL,
    1803700554363836697ULL, 1803700554363841288ULL, 1803700554364946457ULL, 1803700554364950792ULL,
    1803700554364950827ULL, 1803700554364955417ULL, 1803700554366126088ULL, 1803700554366126123ULL,
    1803700554366130457ULL, 1803700554649045017ULL, 1803700554649049352ULL, 1803700554649049387ULL,
    1803700554649053977ULL, 1803700554650159112ULL, 1803700554650159147ULL, 1803700554650163481ULL,
    1803700554650168072ULL, 1803700554651338777ULL, 1803700554651343112ULL, 1803700554951034888ULL,
    1803700554951034923ULL, 1803700554951039257ULL, 1803700554951043848ULL, 1803700554952149017ULL,
    1803700554952153352ULL, 1803700554953328648ULL, 1803700631673243673ULL, 1803700631673248008ULL,
    1803700631674357768ULL, 1803700631674357803ULL, 1803700631674362137ULL, 1803700631674366728ULL,
    1803700631675541768ULL, 1803700631958456328ULL, 1803700631958460697ULL, 1803700631958465288ULL,
    1803700631959570457ULL, 1803700631959574792ULL, 1803700631960750088ULL, 1803700632260446233ULL,
    1803700632260450568ULL, 1803719173047060488ULL, 1803719173047060523ULL, 1803719173047064857ULL,
    1803719173047069448ULL, 1803719173047069483ULL, 1803719173048174617ULL, 1803719173048178952ULL,
    1803719173048178987ULL, 1803719173048183577ULL, 1803719173049354248ULL, 1803719173049354283ULL,
    1803719173049358617ULL, 1803719173049363208ULL, 1803719173332273177ULL, 1803719173332277512ULL,
    1803719173332277547ULL, 1803719173332282137ULL, 1803719173333387272ULL, 1803719173333387307ULL,
    1803719173333391641ULL, 1803719173333396232ULL, 1803719173334566937ULL, 1803719173334571272ULL,
    1803719173634263048ULL, 1803719173634263083ULL, 1803719173634267417ULL, 1803719173634272008ULL,
    1803719173635377177ULL, 1803719173635381512ULL, 1803719173636556808ULL, 1803719246061504537ULL,
    1803719246061508872ULL, 1803719246061508907ULL, 1803719246061513497ULL, 1803719246062618632ULL,
    1803719246062618667ULL, 1803719246062623001ULL, 1803719246062627592ULL, 1803719246063798297ULL,
    1803719246063802632ULL, 1803719246346717192ULL, 1803719246346717227ULL, 1803719246346721561ULL,
    1803719246346726152ULL, 1803719246347831321ULL, 1803719246347835656ULL, 1803719246349010952ULL,
    1803719246349019947ULL, 1803719246648707097ULL, 1803719246648711432ULL, 1803719246649821192ULL,
    1803719323370915848ULL, 1803719323370915883ULL, 1803719323370920217ULL, 1803719323370924808ULL,
    1803719323372029977ULL, 1803719323372034312ULL, 1803719323373209608ULL, 1803719323656128537ULL,
    1803719323656132872ULL, 1803719323657242632ULL, 1803719323958118408ULL, 1803719323960416537ULL,
    1803738964256360473ULL, 1803738964256364808ULL, 1803738964256369433ULL, 1803738964257474568ULL,
    1803738964257474603ULL, 1803738964257478937ULL, 1803738964257483528ULL, 1803738964258654233ULL,
    1803738964258658568ULL, 1803738964541573128ULL, 1803738964541573163ULL, 1803738964541577497ULL,
    1803738964541582088ULL, 1803738964542687257ULL, 1803738964542691592ULL, 1803738964543866888ULL,
    1803738964843567368ULL, 1803738964844677128ULL, 1803739037270804488ULL, 1803739037270804523ULL,
    1803739037270808857ULL, 1803739037270813448ULL, 1803739037271918617ULL, 1803739037271922952ULL,
    1803739037273098248ULL, 1803739037556017177ULL, 1803739037556021512ULL, 1803739037557131272ULL,
    1803739037858007048ULL, 1803739037859125547ULL, 1803739114580215833ULL, 1803739114580220168ULL,
    1803739114581329928ULL, 1803739114865428488ULL, 1808485555953469448ULL, 1808485555953469483ULL,
    1808485555953473817ULL, 1808485555953478408ULL, 1808485555954583577ULL, 1808485555954587912ULL,
    1808485555954587947ULL, 1808485555954592537ULL, 1808485555955763208ULL, 1808485555955763243ULL,
    1808485555955767577ULL, 1808485555955772168ULL, 1808485556238682137ULL, 1808485556238686472ULL,
    1808485556238686507ULL, 1808485556238691097ULL, 1808485556239796232ULL, 1808485556239796267ULL,
    1808485556239800601ULL, 1808485556239805192ULL, 1808485556240975897ULL, 1808485556240980232ULL,
    1808485556540672008ULL, 1808485556540672043ULL, 1808485556540676377ULL, 1808485556540680968ULL,
    1808485556541786137ULL, 1808485556541790472ULL, 1808485628967913497ULL, 1808485628967917832ULL,
    1808485628967917867ULL, 1808485628967922457ULL, 1808485628969027592ULL, 1808485628969027627ULL,
    1808485628969031961ULL, 1808485628969036552ULL, 1808485628970207257ULL, 1808485628970211592ULL,
    1808485629253126152ULL, 1808485629253126187ULL, 1808485629253130521ULL, 1808485629253135112ULL,
    1808485629254240281ULL, 1808485629254244616ULL, 1808485629255419912ULL, 1808485629555116057ULL,
    1808485629555120392ULL, 1808485629556230152ULL, 1808485706277324808ULL, 1808485706277329177ULL,
    1808485706277333768ULL, 1808485706278438937ULL, 1808485706278443272ULL, 1808485706279618568ULL,
    1808485706562537497ULL, 1808485706562541832ULL, 1808485706563651592ULL, 1808485706564840217ULL,
    1808485706864527368ULL, 1808504247651141657ULL, 1808504247651145992ULL, 1808504247651146027ULL,
    1808504247651150617ULL, 1808504247652255752ULL, 1808504247652255787ULL, 1808504247652260121ULL,
    1808504247652264712ULL, 1808504247653435417ULL, 1808504247653439752ULL, 1808504247936354312ULL,
    1808504247936354347ULL, 1808504247936358681ULL, 1808504247936363272ULL, 1808504247937468441ULL,
    1808504247937472776ULL, 1808504247938648072ULL, 1808504248238344217ULL, 1808504248238348552ULL,
    1808504248239458312ULL, 1808504320665585672ULL, 1808504320665585707ULL, 1808504320665590041ULL,
    1808504320665594632ULL, 1808504320666699801ULL, 1808504320666704136ULL, 1808504320667879432ULL,
    1808504320950798361ULL, 1808504320950802696ULL, 1808504320951912456ULL, 1808504321252788232ULL,
    1808504397974997017ULL, 1808504397975001352ULL, 1808504397976111112ULL, 1808504397977295147ULL,
    1808504398260209672ULL, 1808524038860441608ULL, 1808524038860441643ULL, 1808524038860445977ULL,
    1808524038860450568ULL, 1808524038861555737ULL, 1808524038861560072ULL, 1808524038862735368ULL,
    1808524039145654297ULL, 1808524039145658632ULL, 1808524039146768392ULL, 1808524039146777387ULL,
    1808524039447644168ULL, 1808524111874885657ULL, 1808524111874889992ULL, 1808524111875999752ULL,
    1808524112160098312ULL, 1808524189184296968ULL, 1808524189185420057ULL, 1808524189771503897ULL,
    1808524189773802248ULL, 1813552105534261273ULL, 1813552105534265608ULL, 1813552105534265643ULL,
    1813552105535375368ULL, 1813552105535375403ULL, 1813552105535379737ULL, 1813552105535384328ULL,
    1813552105536555033ULL, 1813552105536559368ULL, 1813552105819473928ULL, 1813552105819478297ULL,
    1813552105819482888ULL, 1813552105820588057ULL, 1813552105820592392ULL, 1813552105821767688ULL,
    1813552106121468168ULL, 1813552106122577928ULL, 1813552178548705288ULL, 1813552178548705323ULL,
    1813552178548709657ULL, 1813552178548714248ULL, 1813552178549819417ULL, 1813552178549823752ULL,
    1813552178550999048ULL, 1813552178833917977ULL, 1813552178833922312ULL, 1813552178835032072ULL,
    1813552179135907848ULL, 1813552179137030937ULL, 1813552255858120968ULL, 1813552255859230728ULL,
    1813552256143329288ULL, 1813552256144447787ULL, 1813552256447612953ULL, 1813570797231933448ULL,
    1813570797231937817ULL, 1813570797231942408ULL, 1813570797233047577ULL, 1813570797233051912ULL,
    1813570797234227208ULL, 1813570797517146137ULL, 1813570797517150472ULL, 1813570797518260232ULL,
    1813570797819136008ULL, 1813570870246377497ULL, 1813570870246381832ULL, 1813570870247491592ULL,
    1813570870531590152ULL, 1813570870531599147ULL, 1813570870533892872ULL, 1813570870834694187ULL,
    1813570947555788808ULL, 1813570948144109832ULL, 1813590588441233433ULL, 1813590588441237768ULL,
    1813590588442347528ULL, 1813590588728744217ULL, 1813590589029559048ULL, 1813590661455677448ULL,
    1813590661457980203ULL, 1813590739050301483ULL, 1813590739354585113ULL, 3100737174032091144ULL,
    3100737174032091179ULL, 3100737174032095513ULL, 3100737174032100104ULL, 3100737174033205273ULL,
    3100737174033209608ULL, 3100737174033214233ULL, 3100737174034384904ULL, 3100737174034389273ULL,
    3100737174317303833ULL, 3100737174317308168ULL, 3100737174318417928ULL, 3100737174318417963ULL,
    3100737174318422297ULL, 3100737174318426888ULL, 3100737174319597593ULL, 3100737174619293704ULL,
    3100737174619298073ULL, 3100737174620407833ULL, 3100737174620412168ULL, 3100737247046535193ULL,
    3100737247046539528ULL, 3100737247046544153ULL, 3100737247047649288ULL, 3100737247047649323ULL,
    3100737247047653657ULL, 3100737247047658248ULL, 3100737247048828953ULL, 3100737247048833288ULL,
    3100737247331747848ULL, 3100737247331747883ULL, 3100737247331752217ULL, 3100737247331756808ULL,
    3100737247332861977ULL, 3100737247332866312ULL, 3100737247633737753ULL, 3100737247633742088ULL,
    3100737247634851848ULL, 3100737247636040473ULL, 3100737324355946504ULL, 3100737324355950873ULL,
    3100737324355955499ULL, 3100737324357060633ULL, 3100737324357064968ULL, 3100737324641159193ULL,
    3100737324641163528ULL, 3100737324642273288ULL, 3100755865729763353ULL, 3100755865729767688ULL,
    3100755865729767723ULL, 3100755865729772313ULL, 3100755865730877448ULL, 3100755865730877483ULL,
    3100755865730881817ULL, 3100755865730886408ULL, 3100755865732057113ULL, 3100755866014976008ULL,
    3100755866014976043ULL, 3100755866014980377ULL, 3100755866014984968ULL, 3100755866016090137ULL,
    3100755866016094472ULL, 3100755866017269768ULL, 3100755866316965913ULL, 3100755866316970248ULL,
    3100755866318080008ULL, 3100755938744207368ULL, 3100755938744207403ULL, 3100755938744211737ULL,
    3100755938744216328ULL, 3100755938745321497ULL, 3100755938745325832ULL, 3100755938746501128ULL,
    3100755939029420057ULL, 3100755939029424392ULL, 3100755939030534152ULL, 3100755939331409928ULL,
    3100755939331418923ULL, 3100756016053618713ULL, 3100756016053623048ULL, 3100756016054732808ULL,
    3100756016055921433ULL, 3100756016338831368ULL, 3100775656939063304ULL, 3100775656939067673ULL,
    3100775656940177433ULL, 3100775656940181768ULL, 3100775657224275993ULL, 3100775657224280328ULL,
    3100775657225390088ULL, 3100775657528559659ULL, 3100775729953507353ULL, 3100775729953511688ULL,
    3100775730238720008ULL, 3100775730241018137ULL, 3100775807265212459ULL, 3100775807549254408ULL,
    3100775807549254443ULL, 3100775807850121259ULL, 3100775807852415019ULL, 3105522248636172313ULL,
    3105522248636176648ULL, 3105522248636181273ULL, 3105522248637286408ULL, 3105522248637286443ULL,
    3105522248637290777ULL, 3105522248637295368ULL, 3105522248638470408ULL, 3105522248921384968ULL,
    3105522248921385003ULL, 3105522248921389337ULL, 3105522248921393928ULL, 3105522248922499097ULL,
    3105522248922503432ULL, 3105522248923678728ULL, 3105522249223374873ULL, 3105522249223379208ULL,
    3105522249224488968ULL, 3105522321650616328ULL, 3105522321650620697ULL, 3105522321651730457ULL,
    3105522321651734792ULL, 3105522321935829017ULL, 3105522321935833352ULL, 3105522321936943112ULL,
    3105522321936952107ULL, 3105522398960027673ULL, 3105522398960032008ULL, 3105522398961141768ULL,
    3105522399245240328ULL, 3105522399549528363ULL, 3105540940333844488ULL, 3105540940333844523ULL,
    3105540940333848857ULL, 3105540940333853448ULL, 3105540940334958617ULL, 3105540940334962952ULL,
    3105540940336138248ULL, 3105540940619057177ULL, 3105540940619061512ULL, 3105540940620171272ULL,
    3105540940921047048ULL, 3105540940922165547ULL, 3105541013348288537ULL, 3105541013348292872ULL,
    3105541013349402632ULL, 3105541013633501192ULL, 3105541013936614152ULL, 3105541013937784857ULL,
    3105541090657699848ULL, 3105541090942916907ULL, 3105541090945210632ULL, 3105560731543144473ULL,
    3105560731543148808ULL, 3105560731544258568ULL, 3105560731545442603ULL, 3105560731828357128ULL,
    3105560732132649753ULL, 3105560804557588488ULL, 3105560804842810137ULL, 3105560804843915307ULL,
    3105560882455316488ULL, 3110588798216964104ULL, 3110588798216968473ULL, 3110588798216973099ULL,
    3110588798218082568ULL, 3110588798219257899ULL, 3110588798219266859ULL, 3110588798502176793ULL,
    3110588798502181128ULL, 3110588798503290888ULL, 3110588798806460459ULL, 3110588798806469419ULL,
    3110588871516620808ULL, 3110588871518918937ULL, 3110588948540819499ULL, 3110588948540828459ULL,
    3110588948543113259ULL, 3110588948543122184ULL, 3110588948543122219ULL, 3110588949128022059ULL,
    3110588949128030984ULL, 3110588949128031019ULL, 3110588949130324744ULL, 3110607489914636313ULL,
    3110607489914640648ULL, 3110607489915750408ULL, 3110607490199848968ULL, 3110607490501847833ULL,
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(    3110607490504136968ULL, 3110607562929080328ULL, 3110607562930203417ULL, 3110607640524818457ULL,
    3110627281123945259ULL, 3110627281126238984ULL, 3110627281713432619ULL, 3110627354424711432ULL,
    3110627354725587243ULL, 3110627431447800584ULL, 3110627431447800619ULL, 3110627431450085384ULL,
    3110627431450085419ULL, 3110627431450094344ULL, 3110627432035003144ULL, 3110627432037296939ULL,
};
__device__ const unsigned int kIq3sGrid[512] = {
    16843009u, 16843011u, 16843013u, 16843019u, 16843023u, 16843521u, 16843523u, 16843525u,
    16843529u, 16843533u, 16844033u, 16844035u, 16844043u, 16844551u, 16845057u, 16845061u,
    16845067u, 16845071u, 16845571u, 16845575u, 16846081u, 16846085u, 16846595u, 16846601u,
    16846607u, 16974081u, 16974083u, 16974085u, 16974089u, 16974593u, 16974595u, 16974603u,
    16975105u, 16975111u, 16975119u, 16975619u, 16975627u, 16976137u, 16977155u, 16977163u,
    16977669u, 17105153u, 17105155u, 17105163u, 17105167u, 17105665u, 17105671u, 17105677u,
    17106179u, 17106187u, 17106689u, 17106697u, 17107205u, 17107211u, 17107215u, 17107715u,
    17107719u, 17108737u, 17108743u, 17236231u, 17236739u, 17236747u, 17237249u, 17237253u,
    17237763u, 17237767u, 17237773u, 17238281u, 17238785u, 17238789u, 17239311u, 17239811u,
    17239819u, 17367297u, 17367815u, 17367823u, 17368323u, 17368329u, 17368837u, 17369345u,
    17369351u, 17369859u, 17370881u, 17498373u, 17498377u, 17499393u, 17499397u, 17499405u,
    17499911u, 17500419u, 17500427u, 17500431u, 17501453u, 17501959u, 17629453u, 17629955u,
    17629959u, 17630979u, 17632005u, 17633027u, 17760513u, 17760517u, 17760521u, 17761537u,
    17761541u, 17761549u, 17762055u, 17763073u, 17763081u, 50397441u, 50397443u, 50397445u,
    50397449u, 50397953u, 50397955u, 50397959u, 50397963u, 50397967u, 50398465u, 50398469u,
    50398979u, 50398985u, 50398989u, 50400009u, 50400013u, 50400515u, 50401029u, 50528513u,
    50528515u, 50528519u, 50528525u, 50529025u, 50529033u, 50529539u, 50530049u, 50530055u,
    50530563u, 50531073u, 50531077u, 50532097u, 50532109u, 50659585u, 50660101u, 50660107u,
    50660111u, 50660609u, 50660617u, 50661125u, 50661633u, 50661639u, 50662155u, 50662657u,
    50663173u, 50790659u, 50790665u, 50790671u, 50791169u, 50791175u, 50791683u, 50791695u,
    50792193u, 50792201u, 50792707u, 50793733u, 50794241u, 50921735u, 50921739u, 50922245u,
    50922249u, 50923267u, 50923271u, 50923781u, 50923789u, 50924289u, 50924297u, 51052803u,
    51053313u, 51053319u, 51053827u, 51054337u, 51054341u, 51055363u, 51184897u, 51184905u,
    51184911u, 51185929u, 51185933u, 51314947u, 51314951u, 51315457u, 51315461u, 51315971u,
    51316491u, 51316995u, 51318021u, 51318529u, 83951873u, 83951875u, 83951879u, 83951883u,
    83951887u, 83952385u, 83952389u, 83952393u, 83952397u, 83952899u, 83952903u, 83952911u,
    83953409u, 83953413u, 83953923u, 83953927u, 83953931u, 83954433u, 83954437u, 83954959u,
    83955457u, 83955463u, 83955467u, 84082945u, 84082949u, 84083457u, 84083463u, 84083471u,
    84083973u, 84083979u, 84084483u, 84084489u, 84084997u, 84085507u, 84214019u, 84214025u,
    84214031u, 84215043u, 84215047u, 84215553u, 84215567u, 84216067u, 84216583u, 84216591u,
    84217603u, 84217609u, 84345089u, 84345093u, 84345099u, 84345603u, 84346117u, 84346121u,
    84346627u, 84346631u, 84347141u, 84347649u, 84348173u, 84476163u, 84476175u, 84477185u,
    84477191u, 84477701u, 84477707u, 84478211u, 84479749u, 84479755u, 84607241u, 84607747u,
    84608261u, 84608783u, 84609281u, 84609799u, 84610817u, 84738305u, 84738309u, 84738319u,
    84739331u, 84740875u, 84741379u, 84869387u, 84869891u, 84870413u, 84870913u, 84871431u,
    84871937u, 117506309u, 117506819u, 117506823u, 117506827u, 117506831u, 117507333u, 117507843u,
    117507847u, 117507851u, 117508357u, 117508361u, 117508367u, 117508867u, 117509383u, 117509891u,
    117637379u, 117637383u, 117637387u, 117637897u, 117638403u, 117638407u, 117639425u, 117640449u,
    117640965u, 117640973u, 117768449u, 117768965u, 117769473u, 117769989u, 117769993u, 117771009u,
    117899523u, 117900033u, 117900041u, 117900547u, 117900551u, 117900559u, 117901057u, 117901571u,
    117901575u, 117901583u, 117902091u, 117903111u, 118030599u, 118031107u, 118031117u, 118031621u,
    118032131u, 118033157u, 118033665u, 118033673u, 118161667u, 118162177u, 118162181u, 118162699u,
    118163205u, 118163721u, 118164237u, 118165255u, 118293261u, 118294787u, 118423811u, 118423815u,
    118424833u, 118424837u, 118425355u, 151060737u, 151060745u, 151061253u, 151061761u, 151061769u,
    151061775u, 151062277u, 151062787u, 151063297u, 151064321u, 151191813u, 151191823u, 151192323u,
    151192327u, 151192837u, 151193345u, 151193355u, 151193863u, 151194371u, 151194379u, 151322883u,
    151322887u, 151323393u, 151323403u, 151323907u, 151324423u, 151324929u, 151325455u, 151325957u,
    151326465u, 151453961u, 151454467u, 151454471u, 151454977u, 151454981u, 151455491u, 151455499u,
    151585025u, 151585029u, 151586057u, 151586575u, 151587073u, 151588611u, 151716107u, 151716111u,
    151717123u, 151719173u, 151847687u, 151848713u, 151850241u, 151978753u, 151978763u, 151979777u,
    151980295u, 151980803u, 184615173u, 184615681u, 184615689u, 184616197u, 184617217u, 184617225u,
    184617231u, 184617733u, 184618253u, 184618761u, 184746243u, 184746247u, 184746251u, 184746757u,
    184747267u, 184747781u, 184749829u, 184877313u, 184877827u, 184878343u, 184878849u, 184878861u,
    184879879u, 185008389u, 185008399u, 185008897u, 185009423u, 185010441u, 185010947u, 185011467u,
    185011975u, 185139459u, 185139465u, 185140481u, 185140997u, 185141517u, 185271045u, 185271565u,
    185273091u, 185273095u, 185403653u, 185532677u, 185532681u, 185533701u, 218170115u, 218170119u,
    218170123u, 218171139u, 218171143u, 218172673u, 218300673u, 218301697u, 218301711u, 218303753u,
    218432261u, 218433289u, 218433797u, 218434315u, 218434821u, 218435329u, 218562817u, 218563337u,
    218563843u, 218564865u, 218694923u, 218695943u, 218696965u, 218824961u, 218824967u, 218826505u,
    218828033u, 218956043u, 218958081u, 219087619u, 219087623u, 251724033u, 251724041u, 251724047u,
    251725057u, 251725061u, 251725581u, 251726081u, 251726601u, 251727109u, 251855109u, 251855619u,
    251856137u, 251857159u, 251857163u, 251986179u, 251986185u, 251986689u, 251986701u, 251987203u,
    251987713u, 251988739u, 252117253u, 252118789u, 252118795u, 252119815u, 252248323u, 252248331u,
    252248839u, 252249345u, 252250881u, 252380421u, 252381445u, 252510469u, 252512003u, 252641537u,
};

__device__ __forceinline__ float iq2s_value(
    const unsigned char* packed, int absolute
) {
    // 82 bytes per 256 values: d(2) qs[32] signs[32] qh[8] scales[8]. Signs are
    // stored literally here, and qh supplies two extra grid index bits.
    const int block = absolute / 256;
    const int within = absolute & 255;
    const unsigned char* base = packed + block * 82;
    const float d = __half2float(*((const __half*)base));
    const int group = within / 16;
    const int rest = within & 15;
    const int half = rest / 8;
    const int element = rest & 7;
    const int index = group * 2 + half;
    const unsigned char* quants = base + 2;
    const unsigned char* signs = base + 34;
    const unsigned char* high = base + 66;
    const unsigned char* scales = base + 74;
    const int entry =
        quants[index] | (((high[index >> 2] >> (2 * (index & 3))) & 3) << 8);
    const int scale = (scales[group >> 1] >> (4 * (group & 1))) & 15;
    const float db = d * (0.5f + (float)scale) * 0.25f;
    const float value = (float)((kIq2sGrid[entry] >> (8 * element)) & 0xffULL);
    return ((signs[index] >> element) & 1) ? -db * value : db * value;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(// IQ2_S against a vector quantized in independent 32-value Q8 blocks: the
// DP4A twin of iq2xxs_q8_group above. The codebook magnitudes fit in signed
// bytes, so the 32 products of one Q8 block collapse into eight __dp4a
// instructions instead of 32 weight reconstructions.
//
// Two things differ from IQ2_XXS. The grid index takes two high bits from qh,
// and the signs are stored literally rather than through the 7-bit sign
// codebook -- broadcasting the sign byte across all four lanes reproduces
// exactly the mask layout the shared __vcmpne4 trick expects.
//
// The subtlety is the scale. A Q8 block spans 32 values, which is two of
// IQ2_S's 16-value scale groups, so the two halves have to accumulate
// separately and take their own nibble of the scale byte. Folding them into
// one dot product would apply one half's scale to all 32 weights.
__device__ __forceinline__ float iq2s_q8_group(
    const unsigned char* row_data,
    const signed char* vector,
    const __half* vector_scales,
    const int linear_group
) {
    const int block = linear_group >> 3;
    const int group = linear_group & 7;
    const unsigned char* base = row_data + block * 82;
    const unsigned char* quants = base + 2;
    const unsigned char* signs = base + 34;
    const unsigned char* high = base + 66;
    const unsigned char* scales = base + 74;

    // 82 bytes leaves the activation block 32-byte aligned, so it loads as two
    // int4 rather than eight scalars.
    const int4* activation_vectors = (const int4*)(vector + linear_group * 32);
    const int4 activation_low = activation_vectors[0];
    const int4 activation_high = activation_vectors[1];
    const int acts[8] = {
        activation_low.x, activation_low.y,
        activation_low.z, activation_low.w,
        activation_high.x, activation_high.y,
        activation_high.z, activation_high.w};

    // The four grid indices this block covers share one qh byte and one scale
    // byte, both selected by the group alone.
    const int first_index = group * 4;
    const unsigned int qh_byte = high[group];
    const unsigned int scale_byte = scales[group];

    int dot_low = 0, dot_high = 0;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int index = first_index + step;
        const int entry =
            quants[index] | (int)(((qh_byte >> (2 * step)) & 3u) << 8);
        const unsigned long long pattern = kIq2sGrid[entry];
        const unsigned int sign_word = (unsigned int)signs[index] * 0x01010101u;
        const int masks_first = __vcmpne4(sign_word & 0x08040201u, 0);
        const int masks_second = __vcmpne4(sign_word & 0x80402010u, 0);
        const int weights_first = __vsub4(
            (int)(unsigned int)pattern ^ masks_first, masks_first);
        const int weights_second = __vsub4(
            (int)(unsigned int)(pattern >> 32) ^ masks_second, masks_second);
        int dot = 0;
        dot = __dp4a(weights_first, acts[step * 2], dot);
        dot = __dp4a(weights_second, acts[step * 2 + 1], dot);
        if (step < 2) dot_low += dot; else dot_high += dot;
    }
    const float scale_low = 0.5f + (float)(scale_byte & 15u);
    const float scale_high = 0.5f + (float)((scale_byte >> 4) & 15u);
    return ((float)dot_low * scale_low + (float)dot_high * scale_high) * 0.25f
        * __half2float(*((const __half*)base))
        * __half2float(vector_scales[linear_group]);
}

FLYWEIGHT_Q8_MATVEC(iq2s_q8_matvec_transposed_warp, iq2s_q8_group, 82)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Batched twin of iq2s_q8_group: decodes the group without applying the scales,
// which the caller needs held back because the two 16-value halves take
// different nibbles of the scale byte.
__device__ __forceinline__ void iq2s_q8_decode(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high) {
    const int block = linear_group >> 3;
    const int group = linear_group & 7;
    const unsigned char* base = row_data + block * 82;
    const unsigned char* quants = base + 2;
    const unsigned char* signs = base + 34;
    const unsigned char* high = base + 66;
    const unsigned char* scales = base + 74;
    const int first_index = group * 4;
    const unsigned int qh_byte = high[group];
    const unsigned int scale_byte = scales[group];
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int index = first_index + step;
        const int entry =
            quants[index] | (int)(((qh_byte >> (2 * step)) & 3u) << 8);
        const unsigned long long pattern = kIq2sGrid[entry];
        const unsigned int sign_word = (unsigned int)signs[index] * 0x01010101u;
        const int masks_first = __vcmpne4(sign_word & 0x08040201u, 0);
        const int masks_second = __vcmpne4(sign_word & 0x80402010u, 0);
        words[step * 2] = __vsub4(
            (int)(unsigned int)pattern ^ masks_first, masks_first);
        words[step * 2 + 1] = __vsub4(
            (int)(unsigned int)(pattern >> 32) ^ masks_second, masks_second);
    }
    const float block_scale = __half2float(*((const __half*)base)) * 0.25f;
    *scale_low = (0.5f + (float)(scale_byte & 15u)) * block_scale;
    *scale_high = (0.5f + (float)((scale_byte >> 4) & 15u)) * block_scale;
}

FLYWEIGHT_Q8_MATVEC_ROWS(iq2s_q8_matvec_transposed_rows, iq2s_q8_decode, 82)
FLYWEIGHT_Q8_MATMUL_TILED(iq2s_q8_matmul_tiled, iq2s_q8_decode, 82)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
FLYWEIGHT_Q8_MMQ_ROUTED(iq2s_q8_mmq_routed, iq2s_q8_decode, 82, 8, 3)
FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(iq2s_q8_mmq_routed_w, iq2s_q8_decode, 82, 8, 3, FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
__device__ __forceinline__ float iq3s_value(
    const unsigned char* packed, int absolute
) {
    // 110 bytes per 256 values: d(2) qs[64] qh[8] signs[32] scales[4]. One high
    // index bit per entry comes from qh; the scale is an odd multiplier.
    const int block = absolute / 256;
    const int within = absolute & 255;
    const unsigned char* base = packed + block * 110;
    const float d = __half2float(*((const __half*)base));
    const unsigned char* quants = base + 2;
    const unsigned char* high = base + 66;
    const unsigned char* signs = base + 74;
    const unsigned char* scales = base + 106;
    const int index = within / 4;
    const int element = within & 3;
    const int entry = quants[index] | (((high[index >> 3] >> (index & 7)) & 1) << 8);
    const int group = within / 32;
    const int quad = (within % 32) / 8;
    const int bit = within & 7;
    const int scale = (scales[group >> 1] >> (4 * (group & 1))) & 15;
    const float db = d * (float)(1 + 2 * scale);
    const float value = (float)((kIq3sGrid[entry] >> (8 * element)) & 0xffu);
    return ((signs[group * 4 + quad] >> bit) & 1) ? -db * value : db * value;
}

extern "C" __global__
void iq2s_matvec_transposed(
    const unsigned char* packed, const float* vector, float* output,
    const int input_size, const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x)
        partial += iq2s_value(packed, row * input_size + input) * vector[input];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

extern "C" __global__
void iq3s_matvec_transposed(
    const unsigned char* packed, const float* vector, float* output,
    const int input_size, const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x)
        partial += iq3s_value(packed, row * input_size + input) * vector[input];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

// Decode IQ3_S against a vector quantized in independent 32-value Q8 blocks.
// Same eight grid entries as iq3s_q8_decode below, with the dot folded in: the
// 32 products become eight DP4A instead of 32 f32 weight reconstructions.
//
// Without this, type 21 was the one codebook format in the table with no Q8
// group matvec, so every IQ3_S dense projection fell through to
// iq3s_matvec_transposed_warp -- a per-element decode that recomputes the
// super-block pointers, the grid entry and the sign bit for each of the row's
// values. On the 27B hybrid checkpoint, whose 47 ssm_out projections carry this
// type, that path measured 93 GB/s against 502 for the IQ4_XS group kernel on
// the same shape: ~6.4 ms of a 33 ms token spent decoding 9% of the weights.
__device__ __forceinline__ float iq3s_q8_group(
    const unsigned char* row_data,
    const signed char* vector,
    const __half* vector_scales,
    const int linear_group
) {
    const int block = linear_group >> 3;
    const int group = linear_group & 7;
    const unsigned char* base = row_data + block * 110;
    const unsigned char* quants = base + 2;
    const unsigned char* high = base + 66;
    const unsigned char* signs = base + 74;
    const unsigned char* scales = base + 106;
    const unsigned int qh_byte = high[group];
    const int first_index = group * 8;

    // A 110-byte super-block leaves qs 2-byte aligned, so the codebook indices
    // stay on byte loads; the activation block is 32-byte aligned and loads as
    // two int4 instead of eight scalars.
    const int4* activation_vectors = (const int4*)(vector + linear_group * 32);
    const int4 activation_low = activation_vectors[0];
    const int4 activation_high = activation_vectors[1];
    const int acts[8] = {
        activation_low.x, activation_low.y,
        activation_low.z, activation_low.w,
        activation_high.x, activation_high.y,
        activation_high.z, activation_high.w};

    int dot = 0;
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int index = first_index + step;
        const int entry = quants[index] | (int)(((qh_byte >> step) & 1u) << 8);
        const unsigned int sign_word =
            (unsigned int)signs[group * 4 + (step >> 1)] * 0x01010101u;
        const int masks = __vcmpne4(
            sign_word & ((step & 1) ? 0x80402010u : 0x08040201u), 0);
        const int weights = __vsub4((int)kIq3sGrid[entry] ^ masks, masks);
        dot = __dp4a(weights, acts[step], dot);
    }
    const float scale = __half2float(*((const __half*)base))
        * (float)(1 + 2 * ((scales[group >> 1] >> (4 * (group & 1))) & 15));
    return (float)dot * scale * __half2float(vector_scales[linear_group]);
}

FLYWEIGHT_Q8_MATVEC(iq3s_q8_matvec_transposed_warp, iq3s_q8_group, 110)
FLYWEIGHT_Q8_LM_HEAD(iq3s_q8_lm_head_argmax_warp, iq3s_q8_group, 110)

// Batched decode for IQ3_S: a 32-value group is eight 4-value grid entries,
// each negated bytewise by its half of a sign byte. Unlike IQ2_S the 4-bit odd
// scale covers the whole group, so both returned halves carry the same value;
// the grid magnitudes top out at 15, so the negation stays inside int8.
__device__ __forceinline__ void iq3s_q8_decode(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high) {
    const int block = linear_group >> 3;
    const int group = linear_group & 7;
    const unsigned char* base = row_data + block * 110;
    const unsigned char* quants = base + 2;
    const unsigned char* high = base + 66;
    const unsigned char* signs = base + 74;
    const unsigned char* scales = base + 106;
    const unsigned int qh_byte = high[group];
    const int first_index = group * 8;
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int index = first_index + step;
        const int entry = quants[index] | (int)(((qh_byte >> step) & 1u) << 8);
        const unsigned int sign_word =
            (unsigned int)signs[group * 4 + (step >> 1)] * 0x01010101u;
        const int masks = __vcmpne4(
            sign_word & ((step & 1) ? 0x80402010u : 0x08040201u), 0);
        words[step] = __vsub4((int)kIq3sGrid[entry] ^ masks, masks);
    }
    const float scale = __half2float(*((const __half*)base))
        * (float)(1 + 2 * ((scales[group >> 1] >> (4 * (group & 1))) & 15));
    *scale_low = scale;
    *scale_high = scale;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
FLYWEIGHT_Q8_MATVEC_ROWS(iq3s_q8_matvec_transposed_rows, iq3s_q8_decode, 110)
FLYWEIGHT_Q8_LM_HEAD_ROWS(iq3s_q8_lm_head_argmax_warp, iq3s_q8_decode, 110)
FLYWEIGHT_Q8_MATMUL_TILED(iq3s_q8_matmul_tiled, iq3s_q8_decode, 110)
FLYWEIGHT_Q8_MMQ_ONE(iq3s_q8_mmq, iq3s_q8_decode, 110)
FLYWEIGHT_Q8_WMMA(iq3s_q8_mmq_wmma, iq3s_q8_decode, 110, true)
FLYWEIGHT_Q8_MMQ_ROUTED(iq3s_q8_mmq_routed, iq3s_q8_decode, 110, 8, 3)
FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(iq3s_q8_mmq_routed_w, iq3s_q8_decode, 110, 8, 3, FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS)

__device__ const unsigned long long kIq2xsGrid[512] = {
    578721382704613384ULL, 578721382704613419ULL, 578721382704617753ULL, 578721382704622344ULL,
    578721382704622379ULL, 578721382705727513ULL, 578721382705731848ULL, 578721382705731883ULL,
    578721382705736473ULL, 578721382706907144ULL, 578721382706907179ULL, 578721382706911513ULL,
    578721382706916104ULL, 578721382989826073ULL, 578721382989830408ULL, 578721382989830443ULL,
    578721382989835033ULL, 578721382990940168ULL, 578721382990940203ULL, 578721382990944537ULL,
    578721382990949128ULL, 578721382992119833ULL, 578721382992124168ULL, 578721383291815944ULL,
    578721383291815979ULL, 578721383291820313ULL, 578721383291824904ULL, 578721383292930073ULL,
    578721383292934408ULL, 578721383292939033ULL, 578721383294109704ULL, 578721455719057433ULL,
    578721455719061768ULL, 578721455719061803ULL, 578721455719066393ULL, 578721455720171528ULL,
    578721455720171563ULL, 578721455720175897ULL, 578721455720180488ULL, 578721455720180523ULL,
    578721455721351193ULL, 578721455721355528ULL, 578721456004270088ULL, 578721456004270123ULL,
    578721456004274457ULL, 578721456004279048ULL, 578721456005384217ULL, 578721456005388552ULL,
    578721456006563848ULL, 578721456006572808ULL, 578721456306259993ULL, 578721456306264328ULL,
    578721456307374088ULL, 578721533028468744ULL, 578721533028468779ULL, 578721533028473113ULL,
    578721533028477704ULL, 578721533029582873ULL, 578721533029587208ULL, 578721533030762504ULL,
    578721533313681433ULL, 578721533313685768ULL, 578721533314795528ULL, 578721533314799897ULL,
    578721533615671304ULL, 578721533615680299ULL, 578740074402285593ULL, 578740074402289928ULL,
    578740074402289963ULL, 578740074402294553ULL, 578740074403399688ULL, 578740074403399723ULL,
    578740074403404057ULL, 578740074403408648ULL, 578740074404579353ULL, 578740074404583688ULL,
    578740074687498248ULL, 578740074687498283ULL, 578740074687502617ULL, 578740074687507208ULL,
    578740074688612377ULL, 578740074688616712ULL, 578740074688616747ULL, 578740074689792008ULL,
    578740074989488153ULL, 578740074989492488ULL, 578740074990602248ULL, 578740147416729608ULL,
    578740147416729643ULL, 578740147416733977ULL, 578740147416738568ULL, 578740147417843737ULL,
    578740147417848072ULL, 578740147419023368ULL, 578740147701942297ULL, 578740147701946632ULL,
    578740147703056392ULL, 578740147704236057ULL, 578740148003932168ULL, 578740224726140953ULL,
    578740224726145288ULL, 578740224727255048ULL, 578740224728439083ULL, 578740225011353608ULL,
    578740225011353643ULL, 578740225313347848ULL, 578759865611585544ULL, 578759865611585579ULL,
    578759865611589913ULL, 578759865611594504ULL, 578759865611594539ULL, 578759865612699673ULL,
    578759865612704008ULL, 578759865613879304ULL, 578759865613883673ULL, 578759865896798233ULL,
    578759865896802568ULL, 578759865897912328ULL, 578759865897921288ULL, 578759866198788104ULL,
    578759866201081864ULL, 578759866201090859ULL, 578759938626029593ULL, 578759938626033928ULL,
    578759938627143688ULL, 578759938911242248ULL, 578759939213232153ULL, 578759939213241113ULL,
    578760015935440904ULL, 578760015937734664ULL, 578760015937743624ULL, 578760016523761963ULL,
    578760016524937224ULL, 583506457308694553ULL, 583506457308698888ULL, 583506457308698923ULL,
    583506457308703513ULL, 583506457309808648ULL, 583506457309808683ULL, 583506457309813017ULL,
    583506457309817608ULL, 583506457310988313ULL, 583506457310992648ULL, 583506457593907208ULL,
    583506457593907243ULL, 583506457593911577ULL, 583506457593916168ULL, 583506457595021337ULL,
    583506457595025672ULL, 583506457596200968ULL, 583506457596209963ULL, 583506457895897113ULL,
    583506457895901448ULL, 583506457897011208ULL, 583506530323138568ULL, 583506530323138603ULL,
    583506530323142937ULL, 583506530323147528ULL, 583506530324252697ULL, 583506530324257032ULL,
    583506530325432328ULL, 583506530608351257ULL, 583506530608355592ULL, 583506530609465352ULL,
    583506530910341128ULL, 583506530911459592ULL, 583506530911459627ULL, 583506607632549913ULL,
    583506607632554248ULL, 583506607632554283ULL, 583506607633664008ULL, 583506607917762568ULL,
    583506607920056328ULL, 583525149006366728ULL, 583525149006366763ULL, 583525149006371097ULL,
    583525149006375688ULL, 583525149007480857ULL, 583525149007485192ULL, 583525149008660488ULL,
    583525149291579417ULL, 583525149291583752ULL, 583525149291588377ULL, 583525149292693512ULL,
    583525149293877512ULL, 583525149593569288ULL, 583525222020810777ULL, 583525222020815112ULL,
    583525222021924872ULL, 583525222306023432ULL, 583525299330222088ULL, 583525299331340552ULL,
    583525299615443737ULL, 583544940215666713ULL, 583544940215671048ULL, 583544940216780808ULL,
    583544940216780843ULL, 583544940500879368ULL, 583544940501997832ULL, 583544940802873643ULL,
    583545013230110728ULL, 583545013230115097ULL, 583545013517621547ULL, 583545090825848857ULL,
    583545091129027353ULL, 588573006889486344ULL, 588573006889486379ULL, 588573006889490713ULL,
    588573006889495304ULL, 588573006889495339ULL, 588573006890600473ULL, 588573006890604808ULL,
    588573006891780104ULL, 588573007174699033ULL, 588573007174703368ULL, 588573007175813128ULL,
    588573007476688904ULL, 588573007478982664ULL, 588573079903930393ULL, 588573079903934728ULL,
    588573079905044488ULL, 588573080189143048ULL, 588573080189152008ULL, 588573080191441177ULL,
    588573157213341704ULL, 588573157215635499ULL, 588573157800544264ULL, 588573157802846984ULL,
    588591698587158553ULL, 588591698587162888ULL, 588591698588272648ULL, 588591698589461273ULL,
    588591698872371208ULL, 588591771601602568ULL, 588591771886815257ULL, 588591771887929387ULL,
    588591772189928217ULL, 588591848911013913ULL, 588591848912137003ULL, 588591849500514603ULL,
    588611489796458504ULL, 588611489796467464ULL, 588611489796467499ULL, 588611489798752264ULL,
    588611490082789657ULL, 588611490383670024ULL, 588611490385954859ULL, 588611563098417928ULL,
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(    588611563399219208ULL, 588611640120322824ULL, 588611640122607624ULL, 588611640707516459ULL,
    588611640707525384ULL, 588611640707525419ULL, 1803700481349388313ULL, 1803700481349392648ULL,
    1803700481349392683ULL, 1803700481349397273ULL, 1803700481350502408ULL, 1803700481350502443ULL,
    1803700481350506777ULL, 1803700481350511368ULL, 1803700481351682073ULL, 1803700481351686408ULL,
    1803700481634600968ULL, 1803700481634601003ULL, 1803700481634605337ULL, 1803700481634609928ULL,
    1803700481634609963ULL, 1803700481635715097ULL, 1803700481635719432ULL, 1803700481636894728ULL,
    1803700481636899097ULL, 1803700481936590873ULL, 1803700481936595208ULL, 1803700481937704968ULL,
    1803700554363832328ULL, 1803700554363832363ULL, 1803700554363836697ULL, 1803700554363841288ULL,
    1803700554364946457ULL, 1803700554364950792ULL, 1803700554366126088ULL, 1803700554649045017ULL,
    1803700554649049352ULL, 1803700554650159112ULL, 1803700554951034888ULL, 1803700554951039257ULL,
    1803700554953328683ULL, 1803700631673243673ULL, 1803700631673248008ULL, 1803700631674357768ULL,
    1803700631674357803ULL, 1803700631675546393ULL, 1803700631958456328ULL, 1803719173047060488ULL,
    1803719173047060523ULL, 1803719173047064857ULL, 1803719173047069448ULL, 1803719173048174617ULL,
    1803719173048178952ULL, 1803719173048183577ULL, 1803719173049354248ULL, 1803719173332273177ULL,
    1803719173332277512ULL, 1803719173333387272ULL, 1803719173634263048ULL, 1803719173635381512ULL,
    1803719246061504537ULL, 1803719246061508872ULL, 1803719246062618632ULL, 1803719246063802632ULL,
    1803719246346717192ULL, 1803719246649830187ULL, 1803719323370915848ULL, 1803719323370924843ULL,
    1803719323656132872ULL, 1803719323657242632ULL, 1803738964256360473ULL, 1803738964256364808ULL,
    1803738964257474568ULL, 1803738964541573128ULL, 1803738964541577497ULL, 1803738964542691592ULL,
    1803738964543866923ULL, 1803739037270804488ULL, 1803739037271918617ULL, 1803739037556021512ULL,
    1803739037557131272ULL, 1803739037558319897ULL, 1803739114580220168ULL, 1808485555953469448ULL,
    1808485555953469483ULL, 1808485555953473817ULL, 1808485555953478408ULL, 1808485555954583577ULL,
    1808485555954587912ULL, 1808485555955763208ULL, 1808485555955772168ULL, 1808485556238682137ULL,
    1808485556238686472ULL, 1808485556239796232ULL, 1808485556540672008ULL, 1808485628967913497ULL,
    1808485628967917832ULL, 1808485628969027592ULL, 1808485628969031961ULL, 1808485629253126152ULL,
    1808485629253126187ULL, 1808485706277324808ULL, 1808485706562541832ULL, 1808485706866830123ULL,
    1808504247651141657ULL, 1808504247651145992ULL, 1808504247652255752ULL, 1808504247653435417ULL,
    1808504247936354312ULL, 1808504247938648072ULL, 1808504248238344217ULL, 1808504248240637977ULL,
    1808504320665585672ULL, 1808504320665594632ULL, 1808504321252788232ULL, 1808504321252797192ULL,
    1808504397977290777ULL, 1808504398262512392ULL, 1808504398564493337ULL, 1808524038860441608ULL,
    1808524038861560072ULL, 1808524039145654297ULL, 1808524039146768392ULL, 1808524039448767257ULL,
    1808524111876008747ULL, 1808524112160098312ULL, 1808524112160098347ULL, 1808524189771503897ULL,
    1813552105534261273ULL, 1813552105534265608ULL, 1813552105535375368ULL, 1813552105819473928ULL,
    1813552105820592392ULL, 1813552105821767723ULL, 1813552106121468203ULL, 1813552106123766553ULL,
    1813552178548705288ULL, 1813552255860414728ULL, 1813552256143338283ULL, 1813552256446433323ULL,
    1813570797231933448ULL, 1813570797233051947ULL, 1813570870247491592ULL, 1813570870531590152ULL,
    1813570870531594521ULL, 1813570870835878152ULL, 1813590588441233433ULL, 1813590588728748843ULL,
    1813590661457975577ULL, 1813590738765093163ULL, 1813590739051419912ULL, 1813590739052595243ULL,
    3100737174032091144ULL, 3100737174032091179ULL, 3100737174032095513ULL, 3100737174032100104ULL,
    3100737174033205273ULL, 3100737174033209608ULL, 3100737174034384904ULL, 3100737174034393899ULL,
    3100737174317303833ULL, 3100737174317308168ULL, 3100737174318417928ULL, 3100737174619293704ULL,
    3100737174619293739ULL, 3100737174621596424ULL, 3100737174621596459ULL, 3100737247046535193ULL,
    3100737247046539528ULL, 3100737247046539563ULL, 3100737247047649288ULL, 3100737247331747848ULL,
    3100737247332861977ULL, 3100737247332870937ULL, 3100737324355946504ULL, 3100737324358240264ULL,
    3100737324943149064ULL, 3100737324943149099ULL, 3100737324945442824ULL, 3100737324945451784ULL,
    3100755865729763353ULL, 3100755865729767688ULL, 3100755865730877448ULL, 3100755865730877483ULL,
    3100755865730881817ULL, 3100755866014976008ULL, 3100755866017269768ULL, 3100755866316974873ULL,
    3100755938744207368ULL, 3100755939029424392ULL, 3100755939333708057ULL, 3100756016054741768ULL,
    3100756016341134123ULL, 3100775656939063304ULL, 3100775656939072264ULL, 3100775656941361433ULL,
    3100775657225399083ULL, 3100775657526265864ULL, 3100775657526265899ULL, 3100775657528568584ULL,
    3100775729953511723ULL, 3100775807265212459ULL, 3100775807850121224ULL, 3100775807850130184ULL,
    3100775807851239723ULL, 3100775807852423944ULL, 3105522248636172313ULL, 3105522248636176648ULL,
    3105522248637286408ULL, 3105522248921384968ULL, 3105522248922503467ULL, 3105522249223379208ULL,
    3105522321650616328ULL, 3105522321652910123ULL, 3105522321938127112ULL, 3105522399246358827ULL,
    3105522399547239193ULL, 3105540940333844488ULL, 3105540940333848857ULL, 3105540940619061512ULL,
    3105540940620171272ULL, 3105540940620180232ULL, 3105541013350591257ULL, 3105541013936605192ULL,
    3105541013936605227ULL, 3105541090942912537ULL, 3105560731829471257ULL, 3105560732132645163ULL,
    3105560804842810137ULL, 3105560881868118297ULL, 3105560882154506248ULL, 3110588798216964104ULL,
    3110588798216964139ULL, 3110588798216973064ULL, 3110588798216973099ULL, 3110588798219257864ULL,
    3110588798219266859ULL, 3110588798806460424ULL, 3110588871517734937ULL, 3110588871517743897ULL,
    3110588871820908843ULL, 3110588948540819464ULL, 3110588948540819499ULL, 3110588948540828424ULL,
    3110588948543122219ULL, 3110588949128022024ULL, 3110588949130315784ULL, 3110607490199848968ULL,
    3110607490502957337ULL, 3110607640526002457ULL, 3110607640826817288ULL, 3110627281123945259ULL,
    3110627281126230024ULL, 3110627281126230059ULL, 3110627281126238984ULL, 3110627281713432584ULL,
    3110627281713441544ULL, 3110627354138384648ULL, 3110627354725587208ULL, 3110627354725587243ULL,
    3110627431450094344ULL, 3110627431450094379ULL, 3110627432036108313ULL, 3110627432037296939ULL,
};
__device__ const signed char kIq4nlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

__device__ __forceinline__ float iq2xs_value(
    const unsigned char* packed, int absolute
) {
    // 74 bytes per 256 values: d(2) qs[32] as uint16, scales[8]. Each uint16
    // carries a 9-bit grid index and a 7-bit sign selector.
    const int block = absolute / 256;
    const int within = absolute & 255;
    const unsigned char* base = packed + block * 74;
    const float d = __half2float(*((const __half*)base));
    const int index = within / 8;
    const int element = within & 7;
    unsigned short entry;
    memcpy(&entry, base + 2 + index * 2, 2);
    const int group = within / 16;
    const int scale = (base[66 + (group >> 1)] >> (4 * (group & 1))) & 15;
    const float db = d * (0.5f + (float)scale) * 0.25f;
    const unsigned char signs = kIq2xxsSigns[entry >> 9];
    const float value = (float)((kIq2xsGrid[entry & 511] >> (8 * element)) & 0xffULL);
    return ((signs >> element) & 1) ? -db * value : db * value;
}

__device__ __forceinline__ float iq4xs_value(
    const unsigned char* packed, int absolute
) {
    // 136 bytes per 256 values: d(2) scales_h(2) scales_l[4] qs[128]. Each
    // 4-bit code indexes the non-uniform IQ4_NL levels; each 32-value
    // sub-block has a 6-bit signed scale split across scales_l and scales_h.
    const int block = absolute / 256;
    const int within = absolute & 255;
    const unsigned char* base = packed + block * 136;
    const float d = __half2float(*((const __half*)base));
    unsigned short scales_high;
    memcpy(&scales_high, base + 2, 2);
    const int sub = within / 32;
    const int element = within & 31;
    const int low = (base[4 + (sub >> 1)] >> (4 * (sub & 1))) & 15;
    const int scale = (low | (((scales_high >> (2 * sub)) & 3) << 4)) - 32;
    const unsigned char byte = base[8 + sub * 16 + (element & 15)];
    const int code = element < 16 ? (byte & 15) : (byte >> 4);
    return d * (float)scale * (float)kIq4nlValues[code];
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// IQ4_XS against a Q8-quantized activation.
//
// This format lines up with Q8 better than any other codebook type here: its
// 6-bit scale covers exactly 32 values, which is exactly one Q8 block, so a
// group needs one scale on each side and no split into halves. What it cannot
// do is feed __dp4a raw -- the 4-bit codes are indices into the non-uniform
// IQ4_NL levels, not values -- so the codes go through kIq4nlValues first and
// the dot runs on the reconstructed int8.
//
// Byte j of a sub-block holds element j in its low nibble and element j+16 in
// its high one, which is why the two nibble halves land four words apart.
__device__ __forceinline__ float iq4xs_q8_group(
    const unsigned char* row_data,
    const signed char* vector,
    const __half* vector_scales,
    const int linear_group
) {
    const int block = linear_group >> 3;
    const int sub = linear_group & 7;
    const unsigned char* base = row_data + block * 136;
    unsigned int codes[4];
    memcpy(codes, base + 8 + sub * 16, 16);
    const signed char* activations = vector + linear_group * 32;
    const int4* activation_vectors = (const int4*)activations;
    const int4 activation_low = activation_vectors[0];
    const int4 activation_high = activation_vectors[1];
    const int acts[8] = {
        activation_low.x, activation_low.y, activation_low.z, activation_low.w,
        activation_high.x, activation_high.y, activation_high.z,
        activation_high.w};

    int dot = 0;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const unsigned int word = codes[step];
        const int low_weights =
            ((int)(unsigned char)kIq4nlValues[(word >> 0) & 15])
            | ((int)(unsigned char)kIq4nlValues[(word >> 8) & 15] << 8)
            | ((int)(unsigned char)kIq4nlValues[(word >> 16) & 15] << 16)
            | ((int)(unsigned char)kIq4nlValues[(word >> 24) & 15] << 24);
        const int high_weights =
            ((int)(unsigned char)kIq4nlValues[(word >> 4) & 15])
            | ((int)(unsigned char)kIq4nlValues[(word >> 12) & 15] << 8)
            | ((int)(unsigned char)kIq4nlValues[(word >> 20) & 15] << 16)
            | ((int)(unsigned char)kIq4nlValues[(word >> 28) & 15] << 24);
        dot = __dp4a(low_weights, acts[step], dot);
        dot = __dp4a(high_weights, acts[step + 4], dot);
    }

    unsigned short scales_high;
    memcpy(&scales_high, base + 2, 2);
    const int low = (base[4 + (sub >> 1)] >> (4 * (sub & 1))) & 15;
    const int scale = (low | (((scales_high >> (2 * sub)) & 3) << 4)) - 32;
    const float d = __half2float(*((const __half*)base));
    return __half2float(vector_scales[linear_group]) * d * (float)scale *
           (float)dot;
}

FLYWEIGHT_Q8_MATVEC(iq4xs_q8_matvec_transposed_warp, iq4xs_q8_group, 136)

// Batched twin. One scale for the whole group, so both halves get the same one.
__device__ __forceinline__ void iq4xs_q8_decode(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high) {
    const int block = linear_group >> 3;
    const int sub = linear_group & 7;
    const unsigned char* base = row_data + block * 136;
    unsigned int codes[4];
    memcpy(codes, base + 8 + sub * 16, 16);
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const unsigned int word = codes[step];
        words[step] =
            ((int)(unsigned char)kIq4nlValues[(word >> 0) & 15])
            | ((int)(unsigned char)kIq4nlValues[(word >> 8) & 15] << 8)
            | ((int)(unsigned char)kIq4nlValues[(word >> 16) & 15] << 16)
            | ((int)(unsigned char)kIq4nlValues[(word >> 24) & 15] << 24);
        words[step + 4] =
            ((int)(unsigned char)kIq4nlValues[(word >> 4) & 15])
            | ((int)(unsigned char)kIq4nlValues[(word >> 12) & 15] << 8)
            | ((int)(unsigned char)kIq4nlValues[(word >> 20) & 15] << 16)
            | ((int)(unsigned char)kIq4nlValues[(word >> 28) & 15] << 24);
    }
    unsigned short scales_high;
    memcpy(&scales_high, base + 2, 2);
    const int low = (base[4 + (sub >> 1)] >> (4 * (sub & 1))) & 15;
    const int scale = (low | (((scales_high >> (2 * sub)) & 3) << 4)) - 32;
    const float combined = __half2float(*((const __half*)base)) * (float)scale;
    *scale_low = combined;
    *scale_high = combined;
}

FLYWEIGHT_Q8_MATVEC_ROWS(iq4xs_q8_matvec_transposed_rows, iq4xs_q8_decode, 136)
FLYWEIGHT_Q8_MATMUL_TILED(iq4xs_q8_matmul_tiled, iq4xs_q8_decode, 136)
FLYWEIGHT_Q8_MMQ_ONE(iq4xs_q8_mmq, iq4xs_q8_decode, 136)
FLYWEIGHT_Q8_WMMA(iq4xs_q8_mmq_wmma, iq4xs_q8_decode, 136, true)
FLYWEIGHT_Q8_MMQ_ROUTED(iq4xs_q8_mmq_routed, iq4xs_q8_decode, 136, 8, 3)
FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(iq4xs_q8_mmq_routed_w, iq4xs_q8_decode, 136, 8, 3, FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS)

// IQ4_NL for the routed MMQ: 18 bytes per 32 values -- d(2) then sixteen
// nibble pairs -- so one block IS one group and the (5, 0) shifts apply. Byte j
// holds element j in its low nibble and element j+16 in its high one, the same
// split iq4xs_q8_group describes, which is why the halves land four words
// apart. Both k16 halves share the block scale, so low and high are equal.
//
// This is the format the expert down projection carries, and the reason it had
// no MMQ before is arithmetic, not layout: 640-wide rows are not a whole number
// of 256-element super-blocks. Nothing about the codes needed a new idea.
__device__ __forceinline__ void iq4nl_q8_decode(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high) {
    const unsigned char* base = row_data + linear_group * 18;
    unsigned int codes[4];
    memcpy(codes, base + 2, 16);
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const unsigned int word = codes[step];
        words[step] =
            ((int)(unsigned char)kIq4nlValues[(word >> 0) & 15])
            | ((int)(unsigned char)kIq4nlValues[(word >> 8) & 15] << 8)
            | ((int)(unsigned char)kIq4nlValues[(word >> 16) & 15] << 16)
            | ((int)(unsigned char)kIq4nlValues[(word >> 24) & 15] << 24);
        words[step + 4] =
            ((int)(unsigned char)kIq4nlValues[(word >> 4) & 15])
            | ((int)(unsigned char)kIq4nlValues[(word >> 12) & 15] << 8)
            | ((int)(unsigned char)kIq4nlValues[(word >> 20) & 15] << 16)
            | ((int)(unsigned char)kIq4nlValues[(word >> 28) & 15] << 24);
    }
    const float d = __half2float(*((const __half*)base));
    *scale_low = d;
    *scale_high = d;
}

// Dense twin of the decode above. One 18-byte block is one Q8 group, so the
// row stride the matvec macros take is 8*18 = 144 bytes per 256 values. The
// same nibble split as IQ4_XS: byte j holds element j and element j+16.
__device__ __forceinline__ float iq4nl_q8_group(
    const unsigned char* row_data,
    const signed char* vector,
    const __half* vector_scales,
    const int linear_group
) {
    const unsigned char* base = row_data + linear_group * 18;
    unsigned int codes[4];
    memcpy(codes, base + 2, 16);
    const signed char* activations = vector + linear_group * 32;
    const int4* activation_vectors = (const int4*)activations;
    const int4 activation_low = activation_vectors[0];
    const int4 activation_high = activation_vectors[1];
    const int acts[8] = {
        activation_low.x, activation_low.y, activation_low.z, activation_low.w,
        activation_high.x, activation_high.y, activation_high.z,
        activation_high.w};

    int dot = 0;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const unsigned int word = codes[step];
        const int low_weights =
            ((int)(unsigned char)kIq4nlValues[(word >> 0) & 15])
            | ((int)(unsigned char)kIq4nlValues[(word >> 8) & 15] << 8)
            | ((int)(unsigned char)kIq4nlValues[(word >> 16) & 15] << 16)
            | ((int)(unsigned char)kIq4nlValues[(word >> 24) & 15] << 24);
        const int high_weights =
            ((int)(unsigned char)kIq4nlValues[(word >> 4) & 15])
            | ((int)(unsigned char)kIq4nlValues[(word >> 12) & 15] << 8)
            | ((int)(unsigned char)kIq4nlValues[(word >> 20) & 15] << 16)
            | ((int)(unsigned char)kIq4nlValues[(word >> 28) & 15] << 24);
        dot = __dp4a(low_weights, acts[step], dot);
        dot = __dp4a(high_weights, acts[step + 4], dot);
    }
    const float d = __half2float(*((const __half*)base));
    return __half2float(vector_scales[linear_group]) * d * (float)dot;
}

// Stride 144 is eight flat blocks. q8_weight_row keeps a tail that is only a
// multiple of 32, which is the row width IQ4_NL exists for.
FLYWEIGHT_Q8_MATVEC(iq4nl_q8_matvec_transposed_warp, iq4nl_q8_group, 144)
FLYWEIGHT_Q8_MATVEC_ROWS(iq4nl_q8_matvec_transposed_rows, iq4nl_q8_decode, 144)
FLYWEIGHT_Q8_LM_HEAD_ROWS(iq4nl_q8_lm_head_argmax_warp, iq4nl_q8_decode, 144)
FLYWEIGHT_Q8_MATMUL_TILED(iq4nl_q8_matmul_tiled, iq4nl_q8_decode, 144)
FLYWEIGHT_Q8_MMQ_ONE(iq4nl_q8_mmq, iq4nl_q8_decode, 144)
FLYWEIGHT_Q8_WMMA(iq4nl_q8_mmq_wmma, iq4nl_q8_decode, 144, true)
FLYWEIGHT_Q8_LM_HEAD(iq4nl_q8_lm_head_argmax_warp, iq4nl_q8_group, 144)
FLYWEIGHT_Q8_MMQ_ROUTED(iq4nl_q8_mmq_routed, iq4nl_q8_decode, 18, 5, 0)
FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(iq4nl_q8_mmq_routed_w, iq4nl_q8_decode, 18, 5, 0, FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS)

// Q2_0 for the routed MMQ: the same 18-byte flat block as IQ4_NL, but 64
// two-bit codes instead of 32 nibbles, so one block is two Q8 groups and the
// (6, 1) shifts apply. Group g reads bytes 2+(g&1)*8 of block g>>1 -- four
// consecutive elements per byte, code q stored as the int8 (q-1). Both k16
// halves share the block scale. 640-wide down rows are exactly ten blocks.
__device__ __forceinline__ void q20_q8_decode(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high) {
    const unsigned char* base = row_data + (linear_group >> 1) * 18;
    const unsigned char* codes = base + 2 + (linear_group & 1) * 8;
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const unsigned char byte = codes[step];
        words[step] =
            ((int)(unsigned char)(((byte >> 0) & 3) - 1))
            | ((int)(unsigned char)(((byte >> 2) & 3) - 1) << 8)
            | ((int)(unsigned char)(((byte >> 4) & 3) - 1) << 16)
            | ((int)(unsigned char)(((byte >> 6) & 3) - 1) << 24);
    }
    const float d = __half2float(*((const __half*)base));
    *scale_low = d;
    *scale_high = d;
}

FLYWEIGHT_Q8_MMQ_ROUTED(q20_q8_mmq_routed, q20_q8_decode, 18, 6, 1)
FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(q20_q8_mmq_routed_w, q20_q8_decode, 18, 6, 1, FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(

extern "C" __global__
void iq2xs_matvec_transposed(
    const unsigned char* packed, const float* vector, float* output,
    const int input_size, const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x)
        partial += iq2xs_value(packed, row * input_size + input) * vector[input];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// IQ1_M shares IQ1_S's codebook: 2048 entries, each eight signed bytes packed
// into a 64-bit word. At 16 KiB this is too large for __constant__ memory and
// is indexed unpredictably (an 11-bit code per group of eight weights), so it
// lives in global memory and rides the L2 like the other IQ grids here.
__device__ const unsigned long long kIq1sGrid[2048] = {
    0xffffffffffffffffULL, 0xffffffffffffff01ULL, 0xffffffffffff0000ULL, 0xffffffffffff01ffULL,
    0xffffffffffff0101ULL, 0xffffffffff00ff00ULL, 0xffffffffff000000ULL, 0xffffffffff01ffffULL,
    0xffffffffff01ff01ULL, 0xffffffffff0101ffULL, 0xffffffffff010101ULL, 0xffffffff00ff0000ULL,
    0xffffffff0000ff00ULL, 0xffffffff000000ffULL, 0xffffffff00000001ULL, 0xffffffff00010000ULL,
    0xffffffff01ffffffULL, 0xffffffff01ffff01ULL, 0xffffffff01ff01ffULL, 0xffffffff01ff0101ULL,
    0xffffffff01000000ULL, 0xffffffff0101ffffULL, 0xffffffff0101ff01ULL, 0xffffffff010101ffULL,
    0xffffffff01010101ULL, 0xffffff00ffff00ffULL, 0xffffff00ffff0000ULL, 0xffffff00ff00ff00ULL,
    0xffffff00ff0000ffULL, 0xffffff00ff000001ULL, 0xffffff00ff000100ULL, 0xffffff00ff000101ULL,
    0xffffff00ff010000ULL, 0xffffff0000ffff00ULL, 0xffffff0000ff0001ULL, 0xffffff0000ff0100ULL,
    0xffffff000000ff01ULL, 0xffffff0000000000ULL, 0xffffff0000000101ULL, 0xffffff000001ff00ULL,
    0xffffff00000100ffULL, 0xffffff0000010001ULL, 0xffffff00000101ffULL, 0xffffff0001ff0000ULL,
    0xffffff000100ff00ULL, 0xffffff00010000ffULL, 0xffffff0001000001ULL, 0xffffff0001010000ULL,
    0xffffff01ffffffffULL, 0xffffff01ffffff01ULL, 0xffffff01ffff01ffULL, 0xffffff01ffff0101ULL,
    0xffffff01ff000000ULL, 0xffffff01ff01ffffULL, 0xffffff01ff01ff01ULL, 0xffffff01ff0101ffULL,
    0xffffff01ff010101ULL, 0xffffff0100ff0000ULL, 0xffffff010000ff00ULL, 0xffffff0100000100ULL,
    0xffffff01000100ffULL, 0xffffff0100010100ULL, 0xffffff0101ffffffULL, 0xffffff0101ffff01ULL,
    0xffffff0101ff01ffULL, 0xffffff0101ff0101ULL, 0xffffff010100ff00ULL, 0xffffff0101000000ULL,
    0xffffff0101000100ULL, 0xffffff010101ffffULL, 0xffffff010101ff01ULL, 0xffffff01010101ffULL,
    0xffffff0101010101ULL, 0xffff00ffff00ff00ULL, 0xffff00ffff0000ffULL, 0xffff00ffff000001ULL,
    0xffff00ffff010000ULL, 0xffff00ff00ffff00ULL, 0xffff00ff00ff0100ULL, 0xffff00ff00000000ULL,
    0xffff00ff00000101ULL, 0xffff00ff000100ffULL, 0xffff00ff00010000ULL, 0xffff00ff0100ff00ULL,
    0xffff00ff01000100ULL, 0xffff00ff01010000ULL, 0xffff0000ffffff00ULL, 0xffff0000ffff00ffULL,
    0xffff0000ffff0000ULL, 0xffff0000ffff0001ULL, 0xffff0000ff000000ULL, 0xffff0000ff0001ffULL,
    0xffff0000ff000101ULL, 0xffff0000ff010100ULL, 0xffff000000ffffffULL, 0xffff000000ff0000ULL,
    0xffff000000ff0101ULL, 0xffff00000000ffffULL, 0xffff00000000ff00ULL, 0xffff0000000000ffULL,
    0xffff000000000000ULL, 0xffff000000000001ULL, 0xffff000000000100ULL, 0xffff00000001ffffULL,
    0xffff00000001ff01ULL, 0xffff000000010000ULL, 0xffff0000000101ffULL, 0xffff000000010101ULL,
    0xffff000001ffff00ULL, 0xffff00000100ff00ULL, 0xffff000001000000ULL, 0xffff0000010001ffULL,
    0xffff000001000101ULL, 0xffff00000101ff00ULL, 0xffff0000010100ffULL, 0xffff000001010000ULL,
    0xffff000001010001ULL, 0xffff000001010100ULL, 0xffff0001ff0000ffULL, 0xffff0001ff000100ULL,
    0xffff000100ffff00ULL, 0xffff000100ff00ffULL, 0xffff00010000ffffULL, 0xffff00010000ff01ULL,
    0xffff000100000000ULL, 0xffff0001000001ffULL, 0xffff00010001ffffULL, 0xffff00010001ff00ULL,
    0xffff000100010001ULL, 0xffff000100010100ULL, 0xffff000101ff0000ULL, 0xffff00010100ff00ULL,
    0xffff0001010000ffULL, 0xffff000101000100ULL, 0xffff01ffffffffffULL, 0xffff01ffffffff01ULL,
    0xffff01ffffff01ffULL, 0xffff01ffffff0101ULL, 0xffff01ffff000000ULL, 0xffff01ffff01ffffULL,
    0xffff01ffff01ff01ULL, 0xffff01ffff0101ffULL, 0xffff01ffff010101ULL, 0xffff01ff00ff0000ULL,
    0xffff01ff0000ff00ULL, 0xffff01ff00000001ULL, 0xffff01ff00010000ULL, 0xffff01ff01ffffffULL,
    0xffff01ff01ffff01ULL, 0xffff01ff01ff01ffULL, 0xffff01ff01ff0101ULL, 0xffff01ff01000000ULL,
    0xffff01ff0101ffffULL, 0xffff01ff0101ff01ULL, 0xffff01ff010101ffULL, 0xffff01ff01010101ULL,
    0xffff0100ffff0000ULL, 0xffff0100ff00ff00ULL, 0xffff0100ff0000ffULL, 0xffff0100ff000100ULL,
    0xffff0100ff0100ffULL, 0xffff0100ff010000ULL, 0xffff010000ffff00ULL, 0xffff01000000ffffULL,
    0xffff01000000ff00ULL, 0xffff010000000000ULL, 0xffff01000001ff00ULL, 0xffff0100000100ffULL,
    0xffff010000010100ULL, 0xffff01000100ff00ULL, 0xffff0100010000ffULL, 0xffff010001000001ULL,
    0xffff010001000100ULL, 0xffff010001010000ULL, 0xffff0101ffffffffULL, 0xffff0101ffffff01ULL,
    0xffff0101ffff01ffULL, 0xffff0101ffff0101ULL, 0xffff0101ff000000ULL, 0xffff0101ff01ffffULL,
    0xffff0101ff01ff01ULL, 0xffff0101ff0101ffULL, 0xffff0101ff010101ULL, 0xffff010100ff0000ULL,
    0xffff01010000ff00ULL, 0xffff010100000100ULL, 0xffff01010001ff00ULL, 0xffff010100010000ULL,
    0xffff010101ffffffULL, 0xffff010101ffff01ULL, 0xffff010101ff0000ULL, 0xffff010101ff01ffULL,
    0xffff010101ff0101ULL, 0xffff010101000000ULL, 0xffff01010101ffffULL, 0xffff01010101ff01ULL,
    0xffff0101010101ffULL, 0xffff010101010101ULL, 0xff00ffffff00ffffULL, 0xff00ffffff00ff00ULL,
    0xff00ffffff0000ffULL, 0xff00ffffff000100ULL, 0xff00ffffff0100ffULL, 0xff00ffffff010000ULL,
    0xff00ffff00ffff00ULL, 0xff00ffff00ff00ffULL, 0xff00ffff0000ffffULL, 0xff00ffff00000000ULL,
    0xff00ffff000001ffULL, 0xff00ffff0001ff00ULL, 0xff00ffff000100ffULL, 0xff00ffff00010000ULL,
    0xff00ffff00010100ULL, 0xff00ffff0100ff00ULL, 0xff00ffff010000ffULL, 0xff00ffff01000001ULL,
    0xff00ffff0101ff00ULL, 0xff00ffff01010000ULL, 0xff00ff00ffffff00ULL, 0xff00ff00ffff00ffULL,
    0xff00ff00ffff0001ULL, 0xff00ff00ffff0100ULL, 0xff00ff00ff00ffffULL, 0xff00ff00ff00ff01ULL,
    0xff00ff00ff000000ULL, 0xff00ff00ff0001ffULL, 0xff00ff00ff01ff00ULL, 0xff00ff00ff0100ffULL,
    0xff00ff00ff010100ULL, 0xff00ff0000ff0000ULL, 0xff00ff0000ff0101ULL, 0xff00ff000000ffffULL,
    0xff00ff000000ff00ULL, 0xff00ff000000ff01ULL, 0xff00ff00000000ffULL, 0xff00ff0000000000ULL,
    0xff00ff0000000001ULL, 0xff00ff0000000100ULL, 0xff00ff000001ffffULL, 0xff00ff0000010000ULL,
    0xff00ff0001ff00ffULL, 0xff00ff000100ff01ULL, 0xff00ff0001000000ULL, 0xff00ff000101ff00ULL,
    0xff00ff00010100ffULL, 0xff00ff01ff00ff00ULL, 0xff00ff01ff0000ffULL, 0xff00ff01ff000001ULL,
    0xff00ff01ff010000ULL, 0xff00ff0100ffffffULL, 0xff00ff0100ff0001ULL, 0xff00ff0100ff0100ULL,
    0xff00ff010000ff01ULL, 0xff00ff0100000000ULL, 0xff00ff01000001ffULL, 0xff00ff0100000101ULL,
    0xff00ff01000100ffULL, 0xff00ff0100010001ULL, 0xff00ff0101ff0000ULL, 0xff00ff010100ff00ULL,
    0xff00ff01010000ffULL, 0xff00ff0101000001ULL, 0xff00ff0101010000ULL, 0xff0000ffffffff00ULL,
    0xff0000ffffff0001ULL, 0xff0000ffffff0100ULL, 0xff0000ffff0000ffULL, 0xff0000ffff000000ULL,
    0xff0000ffff0001ffULL, 0xff0000ffff000100ULL, 0xff0000ffff01ff00ULL, 0xff0000ffff010001ULL,
    0xff0000ff00ffff00ULL, 0xff0000ff00ff0000ULL, 0xff0000ff00ff0001ULL, 0xff0000ff00ff01ffULL,
    0xff0000ff00ff0101ULL, 0xff0000ff0000ff00ULL, 0xff0000ff000000ffULL, 0xff0000ff00000000ULL,
    0xff0000ff00000001ULL, 0xff0000ff00000100ULL, 0xff0000ff0001ff01ULL, 0xff0000ff00010000ULL,
    0xff0000ff000101ffULL, 0xff0000ff01ff00ffULL, 0xff0000ff01ff0100ULL, 0xff0000ff0100ffffULL,
    0xff0000ff010000ffULL, 0xff0000ff01000000ULL, 0xff0000ff010001ffULL, 0xff0000ff01000100ULL,
    0xff0000ff01000101ULL, 0xff0000ff0101ff00ULL, 0xff0000ff010100ffULL, 0xff0000ff01010000ULL,
    0xff0000ff01010100ULL, 0xff000000ffffff01ULL, 0xff000000ffff0000ULL, 0xff000000ffff0101ULL,
    0xff000000ff00ff00ULL, 0xff000000ff0000ffULL, 0xff000000ff000000ULL, 0xff000000ff000001ULL,
    0xff000000ff000100ULL, 0xff000000ff01ffffULL, 0xff000000ff01ff01ULL, 0xff000000ff010000ULL,
    0xff000000ff0101ffULL, 0xff000000ff010101ULL, 0xff00000000ffff00ULL, 0xff00000000ff00ffULL,
    0xff00000000ff0000ULL, 0xff00000000ff0001ULL, 0xff0000000000ff00ULL, 0xff0000000000ff01ULL,
    0xff000000000000ffULL, 0xff00000000000000ULL, 0xff00000000000001ULL, 0xff00000000000100ULL,
    0xff00000000000101ULL, 0xff0000000001ff00ULL, 0xff000000000100ffULL, 0xff00000000010000ULL,
    0xff00000000010001ULL, 0xff00000000010100ULL, 0xff00000001ffffffULL, 0xff00000001ffff01ULL,
    0xff00000001ff00ffULL, 0xff00000001ff0000ULL, 0xff00000001ff01ffULL, 0xff00000001ff0101ULL,
    0xff0000000100ffffULL, 0xff0000000100ff00ULL, 0xff000000010000ffULL, 0xff00000001000000ULL,
    0xff00000001000001ULL, 0xff00000001000100ULL, 0xff00000001000101ULL, 0xff0000000101ffffULL,
    0xff0000000101ff01ULL, 0xff00000001010000ULL, 0xff000001ffffff00ULL, 0xff000001ffff00ffULL,
    0xff000001ffff0000ULL, 0xff000001ffff0001ULL, 0xff000001ff000000ULL, 0xff000001ff000001ULL,
    0xff000001ff0001ffULL, 0xff000001ff000101ULL, 0xff000001ff01ff00ULL, 0xff000001ff010001ULL,
    0xff00000100ffffffULL, 0xff00000100ffff01ULL, 0xff00000100ff00ffULL, 0xff00000100ff0000ULL,
    0xff00000100ff01ffULL, 0xff00000100ff0101ULL, 0xff0000010000ff00ULL, 0xff00000100000000ULL,
    0xff00000100000001ULL, 0xff000001000001ffULL, 0xff00000100000100ULL, 0xff0000010001ff00ULL,
    0xff000001000100ffULL, 0xff00000100010000ULL, 0xff000001000101ffULL, 0xff00000100010100ULL,
    0xff00000100010101ULL, 0xff00000101ff0001ULL, 0xff00000101ff0101ULL, 0xff0000010100ff01ULL,
    0xff00000101000000ULL, 0xff000001010100ffULL, 0xff00000101010100ULL, 0xff0001ffff00ff00ULL,
    0xff0001ffff000001ULL, 0xff0001ffff010000ULL, 0xff0001ff00ffff00ULL, 0xff0001ff00ff00ffULL,
    0xff0001ff00ff0001ULL, 0xff0001ff00ff0100ULL, 0xff0001ff0000ffffULL, 0xff0001ff00000000ULL,
    0xff0001ff000001ffULL, 0xff0001ff00000101ULL, 0xff0001ff0001ffffULL, 0xff0001ff0001ff00ULL,
    0xff0001ff000100ffULL, 0xff0001ff00010001ULL, 0xff0001ff00010100ULL, 0xff0001ff01ff0000ULL,
    0xff0001ff0100ff00ULL, 0xff0001ff010000ffULL, 0xff0001ff01010000ULL, 0xff000100ff00ffffULL,
    0xff000100ff00ff01ULL, 0xff000100ff000000ULL, 0xff000100ff000101ULL, 0xff000100ff01ff00ULL,
    0xff000100ff010000ULL, 0xff00010000ffff01ULL, 0xff00010000ff00ffULL, 0xff00010000ff0000ULL,
    0xff00010000ff01ffULL, 0xff0001000000ff00ULL, 0xff000100000000ffULL, 0xff00010000000000ULL,
    0xff00010000000001ULL, 0xff00010000000100ULL, 0xff00010000000101ULL, 0xff0001000001ffffULL,
    0xff00010000010000ULL, 0xff00010000010101ULL, 0xff00010001ff0100ULL, 0xff0001000100ff00ULL,
    0xff0001000100ff01ULL, 0xff00010001000000ULL, 0xff000100010001ffULL, 0xff0001000101ff00ULL,
    0xff00010001010001ULL, 0xff00010001010100ULL, 0xff000101ffff0100ULL, 0xff000101ff000001ULL,
    0xff000101ff0100ffULL, 0xff000101ff010001ULL, 0xff00010100ff00ffULL, 0xff00010100ff0001ULL,
    0xff00010100ff0100ULL, 0xff0001010000ffffULL, 0xff0001010000ff01ULL, 0xff00010100000000ULL,
    0xff000101000001ffULL, 0xff0001010001ff00ULL, 0xff00010100010001ULL, 0xff00010100010100ULL,
    0xff00010101ff0000ULL, 0xff0001010100ff00ULL, 0xff00010101000001ULL, 0xff00010101000101ULL,
    0xff01ffffffffffffULL, 0xff01ffffffffff01ULL, 0xff01ffffffff01ffULL, 0xff01ffffffff0101ULL,
    0xff01ffffff000000ULL, 0xff01ffffff01ffffULL, 0xff01ffffff01ff01ULL, 0xff01ffffff010000ULL,
    0xff01ffffff0101ffULL, 0xff01ffffff010101ULL, 0xff01ffff00ff0000ULL, 0xff01ffff0000ff00ULL,
    0xff01ffff00000100ULL, 0xff01ffff0001ff00ULL, 0xff01ffff00010000ULL, 0xff01ffff01ffffffULL,
    0xff01ffff01ffff01ULL, 0xff01ffff01ff01ffULL, 0xff01ffff01ff0101ULL, 0xff01ffff01000000ULL,
    0xff01ffff0101ffffULL, 0xff01ffff0101ff01ULL, 0xff01ffff01010000ULL, 0xff01ffff010101ffULL,
    0xff01ffff01010101ULL, 0xff01ff00ffff0000ULL, 0xff01ff00ff00ff00ULL, 0xff01ff00ff0000ffULL,
    0xff01ff00ff000100ULL, 0xff01ff00ff010000ULL, 0xff01ff0000ffff01ULL, 0xff01ff0000ff00ffULL,
    0xff01ff0000ff0100ULL, 0xff01ff0000000000ULL, 0xff01ff00000001ffULL, 0xff01ff0000000101ULL,
    0xff01ff000001ff00ULL, 0xff01ff00000100ffULL, 0xff01ff0000010000ULL, 0xff01ff0000010001ULL,
    0xff01ff0001ff0000ULL, 0xff01ff000100ffffULL, 0xff01ff0001000001ULL, 0xff01ff0001000100ULL,
    0xff01ff0001010000ULL, 0xff01ff01ffffff00ULL, 0xff01ff01ffff01ffULL, 0xff01ff01ffff0101ULL,
    0xff01ff01ff00ff00ULL, 0xff01ff01ff000000ULL, 0xff01ff01ff01ffffULL, 0xff01ff01ff01ff01ULL,
    0xff01ff01ff0101ffULL, 0xff01ff01ff010101ULL, 0xff01ff0100ff0000ULL, 0xff01ff010000ff00ULL,
    0xff01ff0100000001ULL, 0xff01ff0100000100ULL, 0xff01ff0100010000ULL, 0xff01ff0101ffff00ULL,
    0xff01ff0101ff01ffULL, 0xff01ff0101ff0101ULL, 0xff01ff010100ff00ULL, 0xff01ff0101000000ULL,
    0xff01ff010101ffffULL, 0xff01ff010101ff01ULL, 0xff01ff01010101ffULL, 0xff01ff0101010101ULL,
    0xff0100ffffff0000ULL, 0xff0100ffff0000ffULL, 0xff0100ffff000001ULL, 0xff0100ffff000100ULL,
    0xff0100ffff010000ULL, 0xff0100ff00ff00ffULL, 0xff0100ff00ff0000ULL, 0xff0100ff00ff0001ULL,
    0xff0100ff00ff0100ULL, 0xff0100ff0000ff01ULL, 0xff0100ff00000000ULL, 0xff0100ff000001ffULL,
    0xff0100ff00000101ULL, 0xff0100ff00010001ULL, 0xff0100ff01ff0000ULL, 0xff0100ff0100ff00ULL,
    0xff0100ff010000ffULL, 0xff0100ff01000100ULL, 0xff0100ff0101ff00ULL, 0xff0100ff01010000ULL,
    0xff010000ffff0100ULL, 0xff010000ff000000ULL, 0xff010000ff01ff00ULL, 0xff010000ff010100ULL,
    0xff01000000ffffffULL, 0xff01000000ff0000ULL, 0xff01000000ff01ffULL, 0xff0100000000ff00ULL,
    0xff010000000000ffULL, 0xff01000000000000ULL, 0xff01000000000100ULL, 0xff0100000001ff01ULL,
    0xff01000000010000ULL, 0xff010000000101ffULL, 0xff01000001ff0100ULL, 0xff0100000100ffffULL,
    0xff010000010000ffULL, 0xff01000001000000ULL, 0xff010000010001ffULL, 0xff01000001000101ULL,
    0xff0100000101ff00ULL, 0xff010000010100ffULL, 0xff01000001010001ULL, 0xff01000001010100ULL,
    0xff010001ffff0000ULL, 0xff010001ff00ffffULL, 0xff010001ff00ff01ULL, 0xff010001ff000100ULL,
    0xff010001ff010000ULL, 0xff01000100ffff00ULL, 0xff01000100ff0100ULL, 0xff01000100000000ULL,
    0xff0100010001ffffULL, 0xff0100010001ff00ULL, 0xff01000100010100ULL, 0xff01000101ff00ffULL,
    0xff01000101ff0001ULL, 0xff0100010100ffffULL, 0xff01000101000101ULL, 0xff0101ffffffffffULL,
    0xff0101ffffffff01ULL, 0xff0101ffffff01ffULL, 0xff0101ffffff0101ULL, 0xff0101ffff000000ULL,
    0xff0101ffff01ffffULL, 0xff0101ffff01ff01ULL, 0xff0101ffff0101ffULL, 0xff0101ffff010101ULL,
    0xff0101ff00ff0000ULL, 0xff0101ff0000ff00ULL, 0xff0101ff000000ffULL, 0xff0101ff00010000ULL,
    0xff0101ff01ffffffULL, 0xff0101ff01ffff01ULL, 0xff0101ff01ff01ffULL, 0xff0101ff01ff0101ULL,
    0xff0101ff0101ffffULL, 0xff0101ff0101ff01ULL, 0xff0101ff010101ffULL, 0xff0101ff01010101ULL,
    0xff010100ffff0100ULL, 0xff010100ff00ff00ULL, 0xff010100ff0000ffULL, 0xff010100ff000100ULL,
    0xff010100ff010000ULL, 0xff01010000ff0001ULL, 0xff01010000ff0100ULL, 0xff0101000000ff01ULL,
    0xff01010000000000ULL, 0xff0101000001ff00ULL, 0xff010100000100ffULL, 0xff01010000010001ULL,
    0xff01010000010100ULL, 0xff01010001ff0000ULL, 0xff0101000100ffffULL, 0xff01010001000001ULL,
    0xff01010001000100ULL, 0xff010100010100ffULL, 0xff01010001010000ULL, 0xff010101ffffffffULL,
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
    0xff010101ffffff01ULL, 0xff010101ffff01ffULL, 0xff010101ffff0101ULL, 0xff010101ff01ffffULL,
    0xff010101ff01ff01ULL, 0xff010101ff0101ffULL, 0xff010101ff010101ULL, 0xff01010100ff0000ULL,
    0xff0101010000ff00ULL, 0xff01010100000001ULL, 0xff01010100000100ULL, 0xff01010100010000ULL,
    0xff01010101ffffffULL, 0xff01010101ffff01ULL, 0xff01010101ff01ffULL, 0xff01010101ff0101ULL,
    0xff01010101000000ULL, 0xff0101010101ffffULL, 0xff0101010101ff01ULL, 0xff010101010101ffULL,
    0xff01010101010101ULL, 0x00ffffffffff0000ULL, 0x00ffffffff00ff00ULL, 0x00ffffffff000001ULL,
    0x00ffffffff010000ULL, 0x00ffffff00ff0100ULL, 0x00ffffff0000ff01ULL, 0x00ffffff00000000ULL,
    0x00ffffff000001ffULL, 0x00ffffff00000101ULL, 0x00ffffff0001ff00ULL, 0x00ffffff000100ffULL,
    0x00ffffff00010001ULL, 0x00ffffff010000ffULL, 0x00ffffff01000100ULL, 0x00ffffff0101ff00ULL,
    0x00ffffff01010001ULL, 0x00ffff00ffffffffULL, 0x00ffff00ffffff00ULL, 0x00ffff00ffff00ffULL,
    0x00ffff00ffff0001ULL, 0x00ffff00ffff0100ULL, 0x00ffff00ff00ff01ULL, 0x00ffff00ff000000ULL,
    0x00ffff00ff000001ULL, 0x00ffff00ff0001ffULL, 0x00ffff00ff000101ULL, 0x00ffff00ff01ff00ULL,
    0x00ffff00ff010001ULL, 0x00ffff00ff010100ULL, 0x00ffff0000ff0000ULL, 0x00ffff0000ff01ffULL,
    0x00ffff0000ff0101ULL, 0x00ffff000000ff00ULL, 0x00ffff00000000ffULL, 0x00ffff0000000000ULL,
    0x00ffff0000000001ULL, 0x00ffff0000000100ULL, 0x00ffff0000000101ULL, 0x00ffff0000010000ULL,
    0x00ffff00000101ffULL, 0x00ffff0000010101ULL, 0x00ffff0001ffff00ULL, 0x00ffff0001ff00ffULL,
    0x00ffff0001ff0001ULL, 0x00ffff000100ffffULL, 0x00ffff000100ff01ULL, 0x00ffff0001000000ULL,
    0x00ffff000101ffffULL, 0x00ffff000101ff00ULL, 0x00ffff000101ff01ULL, 0x00ffff01ffff0000ULL,
    0x00ffff01ff00ff00ULL, 0x00ffff01ff0000ffULL, 0x00ffff01ff000001ULL, 0x00ffff01ff010000ULL,
    0x00ffff0100ffff00ULL, 0x00ffff010000ff01ULL, 0x00ffff0100000000ULL, 0x00ffff0100000101ULL,
    0x00ffff01000100ffULL, 0x00ffff0100010100ULL, 0x00ffff0101ff0100ULL, 0x00ffff01010000ffULL,
    0x00ffff0101010000ULL, 0x00ff00ffffffff00ULL, 0x00ff00ffff000000ULL, 0x00ff00ffff000100ULL,
    0x00ff00ffff010100ULL, 0x00ff00ff00ff0000ULL, 0x00ff00ff00ff01ffULL, 0x00ff00ff00ff0101ULL,
    0x00ff00ff0000ff00ULL, 0x00ff00ff000000ffULL, 0x00ff00ff00000000ULL, 0x00ff00ff00000001ULL,
    0x00ff00ff0001ff00ULL, 0x00ff00ff0001ff01ULL, 0x00ff00ff00010000ULL, 0x00ff00ff000101ffULL,
    0x00ff00ff00010101ULL, 0x00ff00ff01ffff00ULL, 0x00ff00ff01ff0001ULL, 0x00ff00ff01ff0100ULL,
    0x00ff00ff0100ffffULL, 0x00ff00ff0100ff01ULL, 0x00ff00ff01000000ULL, 0x00ff00ff0101ffffULL,
    0x00ff00ff0101ff00ULL, 0x00ff00ff01010100ULL, 0x00ff0000ffffff00ULL, 0x00ff0000ffffff01ULL,
    0x00ff0000ffff0000ULL, 0x00ff0000ffff0101ULL, 0x00ff0000ff00ff00ULL, 0x00ff0000ff0000ffULL,
    0x00ff0000ff000000ULL, 0x00ff0000ff000001ULL, 0x00ff0000ff000100ULL, 0x00ff0000ff01ffffULL,
    0x00ff0000ff010000ULL, 0x00ff0000ff010101ULL, 0x00ff000000ffff00ULL, 0x00ff000000ff00ffULL,
    0x00ff000000ff0000ULL, 0x00ff000000ff0001ULL, 0x00ff000000ff0100ULL, 0x00ff00000000ffffULL,
    0x00ff00000000ff00ULL, 0x00ff0000000000ffULL, 0x00ff000000000000ULL, 0x00ff000000000001ULL,
    0x00ff0000000001ffULL, 0x00ff000000000100ULL, 0x00ff00000001ff00ULL, 0x00ff0000000100ffULL,
    0x00ff000000010000ULL, 0x00ff000000010001ULL, 0x00ff000000010100ULL, 0x00ff000001ffff01ULL,
    0x00ff000001ff00ffULL, 0x00ff000001ff0000ULL, 0x00ff000001ff01ffULL, 0x00ff00000100ff00ULL,
    0x00ff0000010000ffULL, 0x00ff000001000000ULL, 0x00ff000001000001ULL, 0x00ff000001000100ULL,
    0x00ff000001000101ULL, 0x00ff000001010000ULL, 0x00ff0000010101ffULL, 0x00ff000001010101ULL,
    0x00ff0001ffffff00ULL, 0x00ff0001ffff0000ULL, 0x00ff0001ffff0100ULL, 0x00ff0001ff0000ffULL,
    0x00ff0001ff000000ULL, 0x00ff0001ff0001ffULL, 0x00ff0001ff000101ULL, 0x00ff0001ff01ff00ULL,
    0x00ff0001ff0100ffULL, 0x00ff0001ff010100ULL, 0x00ff000100ffffffULL, 0x00ff000100ffff01ULL,
    0x00ff000100ff0000ULL, 0x00ff000100ff01ffULL, 0x00ff00010000ffffULL, 0x00ff00010000ff00ULL,
    0x00ff00010000ff01ULL, 0x00ff000100000000ULL, 0x00ff000100000001ULL, 0x00ff000100000100ULL,
    0x00ff00010001ff01ULL, 0x00ff000100010000ULL, 0x00ff0001000101ffULL, 0x00ff000101ffff00ULL,
    0x00ff000101ff0000ULL, 0x00ff000101ff0101ULL, 0x00ff0001010000ffULL, 0x00ff000101000000ULL,
    0x00ff00010101ff00ULL, 0x00ff0001010100ffULL, 0x00ff000101010001ULL, 0x00ff01ffffff0000ULL,
    0x00ff01ffff00ff00ULL, 0x00ff01ffff000000ULL, 0x00ff01ffff000101ULL, 0x00ff01ffff010000ULL,
    0x00ff01ff00ffff01ULL, 0x00ff01ff00ff0100ULL, 0x00ff01ff0000ffffULL, 0x00ff01ff00000000ULL,
    0x00ff01ff000001ffULL, 0x00ff01ff0001ff00ULL, 0x00ff01ff000100ffULL, 0x00ff01ff00010001ULL,
    0x00ff01ff00010100ULL, 0x00ff01ff01ff0000ULL, 0x00ff01ff0100ff00ULL, 0x00ff01ff010000ffULL,
    0x00ff01ff01000001ULL, 0x00ff01ff01000100ULL, 0x00ff01ff01010000ULL, 0x00ff0100ffffff00ULL,
    0x00ff0100ffff0000ULL, 0x00ff0100ffff0001ULL, 0x00ff0100ffff0101ULL, 0x00ff0100ff00ffffULL,
    0x00ff0100ff0000ffULL, 0x00ff0100ff000000ULL, 0x00ff0100ff0001ffULL, 0x00ff0100ff01ff00ULL,
    0x00ff0100ff0100ffULL, 0x00ff0100ff010001ULL, 0x00ff010000ffffffULL, 0x00ff010000ff0000ULL,
    0x00ff010000ff0101ULL, 0x00ff01000000ff00ULL, 0x00ff01000000ff01ULL, 0x00ff0100000000ffULL,
    0x00ff010000000000ULL, 0x00ff010000000001ULL, 0x00ff010000000100ULL, 0x00ff01000001ffffULL,
    0x00ff01000001ff01ULL, 0x00ff010000010000ULL, 0x00ff010000010001ULL, 0x00ff010000010101ULL,
    0x00ff010001ff0001ULL, 0x00ff010001ff0100ULL, 0x00ff01000100ff01ULL, 0x00ff010001000000ULL,
    0x00ff010001000001ULL, 0x00ff0100010001ffULL, 0x00ff01000101ff00ULL, 0x00ff0100010100ffULL,
    0x00ff010001010001ULL, 0x00ff010001010100ULL, 0x00ff0101ff000001ULL, 0x00ff010100ff00ffULL,
    0x00ff010100ff0001ULL, 0x00ff010100ff0100ULL, 0x00ff010100000000ULL, 0x00ff0101000001ffULL,
    0x00ff010100000101ULL, 0x00ff0101000100ffULL, 0x00ff010100010100ULL, 0x00ff0101010000ffULL,
    0x00ff010101010000ULL, 0x0000ffffffffff00ULL, 0x0000ffffffff00ffULL, 0x0000ffffffff0000ULL,
    0x0000ffffffff0001ULL, 0x0000ffffffff0100ULL, 0x0000ffffff00ff01ULL, 0x0000ffffff000000ULL,
    0x0000ffffff000101ULL, 0x0000ffffff01ff00ULL, 0x0000ffffff0100ffULL, 0x0000ffffff010100ULL,
    0x0000ffff00ffffffULL, 0x0000ffff00ff0000ULL, 0x0000ffff00ff01ffULL, 0x0000ffff0000ff00ULL,
    0x0000ffff000000ffULL, 0x0000ffff00000000ULL, 0x0000ffff00000001ULL, 0x0000ffff00000100ULL,
    0x0000ffff00010000ULL, 0x0000ffff000101ffULL, 0x0000ffff01ff0001ULL, 0x0000ffff01ff0100ULL,
    0x0000ffff01000000ULL, 0x0000ffff010001ffULL, 0x0000ffff0101ffffULL, 0x0000ffff0101ff00ULL,
    0x0000ffff01010001ULL, 0x0000ffff01010100ULL, 0x0000ff00ffff0000ULL, 0x0000ff00ffff01ffULL,
    0x0000ff00ffff0100ULL, 0x0000ff00ffff0101ULL, 0x0000ff00ff00ff00ULL, 0x0000ff00ff0000ffULL,
    0x0000ff00ff000000ULL, 0x0000ff00ff000001ULL, 0x0000ff00ff0001ffULL, 0x0000ff00ff000100ULL,
    0x0000ff00ff01ffffULL, 0x0000ff00ff010000ULL, 0x0000ff00ff010001ULL, 0x0000ff00ff0101ffULL,
    0x0000ff00ff010101ULL, 0x0000ff0000ffff00ULL, 0x0000ff0000ff00ffULL, 0x0000ff0000ff0000ULL,
    0x0000ff0000ff0001ULL, 0x0000ff0000ff0100ULL, 0x0000ff000000ffffULL, 0x0000ff000000ff00ULL,
    0x0000ff000000ff01ULL, 0x0000ff00000000ffULL, 0x0000ff0000000000ULL, 0x0000ff0000000001ULL,
    0x0000ff00000001ffULL, 0x0000ff0000000100ULL, 0x0000ff0000000101ULL, 0x0000ff000001ff00ULL,
    0x0000ff00000100ffULL, 0x0000ff0000010000ULL, 0x0000ff0000010001ULL, 0x0000ff0000010100ULL,
    0x0000ff0001ffff01ULL, 0x0000ff0001ff0000ULL, 0x0000ff000100ff00ULL, 0x0000ff00010000ffULL,
    0x0000ff0001000000ULL, 0x0000ff0001000001ULL, 0x0000ff0001000100ULL, 0x0000ff000101ffffULL,
    0x0000ff0001010000ULL, 0x0000ff0001010101ULL, 0x0000ff01ffffff00ULL, 0x0000ff01ffff0001ULL,
    0x0000ff01ff00ff01ULL, 0x0000ff01ff000000ULL, 0x0000ff01ff000101ULL, 0x0000ff01ff01ff00ULL,
    0x0000ff01ff0100ffULL, 0x0000ff0100ffff01ULL, 0x0000ff0100ff0000ULL, 0x0000ff0100ff0101ULL,
    0x0000ff010000ff00ULL, 0x0000ff01000000ffULL, 0x0000ff0100000000ULL, 0x0000ff0100000001ULL,
    0x0000ff0100000100ULL, 0x0000ff010001ff01ULL, 0x0000ff0100010000ULL, 0x0000ff0101ff0000ULL,
    0x0000ff010100ffffULL, 0x0000ff010100ff01ULL, 0x0000ff0101000000ULL, 0x0000ff0101000100ULL,
    0x0000ff0101000101ULL, 0x0000ff01010100ffULL, 0x000000ffffff00ffULL, 0x000000ffffff0000ULL,
    0x000000ffff00ff00ULL, 0x000000ffff0000ffULL, 0x000000ffff000000ULL, 0x000000ffff000001ULL,
    0x000000ffff0001ffULL, 0x000000ffff000100ULL, 0x000000ffff01ff00ULL, 0x000000ffff010000ULL,
    0x000000ffff0101ffULL, 0x000000ffff010101ULL, 0x000000ff00ffff00ULL, 0x000000ff00ff00ffULL,
    0x000000ff00ff0000ULL, 0x000000ff00ff0001ULL, 0x000000ff00ff0100ULL, 0x000000ff00ff0101ULL,
    0x000000ff0000ffffULL, 0x000000ff0000ff00ULL, 0x000000ff000000ffULL, 0x000000ff00000000ULL,
    0x000000ff00000001ULL, 0x000000ff000001ffULL, 0x000000ff00000100ULL, 0x000000ff00000101ULL,
    0x000000ff0001ff00ULL, 0x000000ff0001ff01ULL, 0x000000ff000100ffULL, 0x000000ff00010000ULL,
    0x000000ff00010001ULL, 0x000000ff00010100ULL, 0x000000ff01ffffffULL, 0x000000ff01ff01ffULL,
    0x000000ff01ff0101ULL, 0x000000ff0100ff00ULL, 0x000000ff010000ffULL, 0x000000ff01000000ULL,
    0x000000ff01000001ULL, 0x000000ff01000100ULL, 0x000000ff0101ff00ULL, 0x000000ff010100ffULL,
    0x000000ff01010000ULL, 0x000000ff01010101ULL, 0x00000000ffffff00ULL, 0x00000000ffffff01ULL,
    0x00000000ffff00ffULL, 0x00000000ffff0000ULL, 0x00000000ffff0001ULL, 0x00000000ffff0100ULL,
    0x00000000ff00ffffULL, 0x00000000ff00ff00ULL, 0x00000000ff00ff01ULL, 0x00000000ff0000ffULL,
    0x00000000ff000000ULL, 0x00000000ff000001ULL, 0x00000000ff000100ULL, 0x00000000ff000101ULL,
    0x00000000ff01ff00ULL, 0x00000000ff0100ffULL, 0x00000000ff010000ULL, 0x00000000ff010001ULL,
    0x00000000ff010100ULL, 0x0000000000ffffffULL, 0x0000000000ffff00ULL, 0x0000000000ffff01ULL,
    0x0000000000ff00ffULL, 0x0000000000ff0000ULL, 0x0000000000ff0001ULL, 0x0000000000ff01ffULL,
    0x0000000000ff0100ULL, 0x000000000000ffffULL, 0x000000000000ff00ULL, 0x000000000000ff01ULL,
    0x00000000000000ffULL, 0x0000000000000000ULL, 0x0000000000000001ULL, 0x00000000000001ffULL,
    0x0000000000000100ULL, 0x0000000000000101ULL, 0x000000000001ffffULL, 0x000000000001ff00ULL,
    0x00000000000100ffULL, 0x0000000000010000ULL, 0x0000000000010001ULL, 0x00000000000101ffULL,
    0x0000000000010100ULL, 0x0000000000010101ULL, 0x0000000001ffff00ULL, 0x0000000001ff00ffULL,
    0x0000000001ff0000ULL, 0x0000000001ff0100ULL, 0x0000000001ff0101ULL, 0x000000000100ffffULL,
    0x000000000100ff00ULL, 0x00000000010000ffULL, 0x0000000001000000ULL, 0x0000000001000001ULL,
    0x00000000010001ffULL, 0x0000000001000100ULL, 0x000000000101ff00ULL, 0x00000000010100ffULL,
    0x0000000001010000ULL, 0x0000000001010001ULL, 0x0000000001010100ULL, 0x00000001ffffffffULL,
    0x00000001ffffff00ULL, 0x00000001ffffff01ULL, 0x00000001ffff00ffULL, 0x00000001ffff0001ULL,
    0x00000001ffff01ffULL, 0x00000001ffff0100ULL, 0x00000001ff00ff00ULL, 0x00000001ff0000ffULL,
    0x00000001ff000000ULL, 0x00000001ff0001ffULL, 0x00000001ff000100ULL, 0x00000001ff01ffffULL,
    0x00000001ff01ff00ULL, 0x00000001ff01ff01ULL, 0x00000001ff0100ffULL, 0x00000001ff010000ULL,
    0x00000001ff010001ULL, 0x00000001ff0101ffULL, 0x00000001ff010100ULL, 0x0000000100ffff00ULL,
    0x0000000100ff0000ULL, 0x0000000100ff0001ULL, 0x0000000100ff01ffULL, 0x0000000100ff0100ULL,
    0x0000000100ff0101ULL, 0x000000010000ffffULL, 0x000000010000ff00ULL, 0x000000010000ff01ULL,
    0x00000001000000ffULL, 0x0000000100000000ULL, 0x0000000100000001ULL, 0x00000001000001ffULL,
    0x0000000100000100ULL, 0x0000000100000101ULL, 0x000000010001ff00ULL, 0x00000001000100ffULL,
    0x0000000100010000ULL, 0x0000000100010100ULL, 0x0000000101ffff01ULL, 0x0000000101ff0000ULL,
    0x0000000101ff0001ULL, 0x0000000101ff01ffULL, 0x0000000101ff0100ULL, 0x0000000101ff0101ULL,
    0x000000010100ff00ULL, 0x0000000101000000ULL, 0x0000000101000101ULL, 0x000000010101ff01ULL,
    0x0000000101010000ULL, 0x0000000101010001ULL, 0x00000001010101ffULL, 0x0000000101010100ULL,
    0x000001ffffff00ffULL, 0x000001ffffff0000ULL, 0x000001ffffff0001ULL, 0x000001ffffff0100ULL,
    0x000001ffff00ffffULL, 0x000001ffff000000ULL, 0x000001ffff0001ffULL, 0x000001ffff01ff00ULL,
    0x000001ffff010101ULL, 0x000001ff00ff0000ULL, 0x000001ff00ff01ffULL, 0x000001ff00ff0101ULL,
    0x000001ff0000ff00ULL, 0x000001ff000000ffULL, 0x000001ff00000000ULL, 0x000001ff00000001ULL,
    0x000001ff000001ffULL, 0x000001ff00000100ULL, 0x000001ff0001ffffULL, 0x000001ff0001ff01ULL,
    0x000001ff000100ffULL, 0x000001ff00010000ULL, 0x000001ff01ffff01ULL, 0x000001ff01ff0100ULL,
    0x000001ff0100ffffULL, 0x000001ff0100ff01ULL, 0x000001ff01000000ULL, 0x000001ff010001ffULL,
    0x000001ff0101ff00ULL, 0x000001ff01010100ULL, 0x00000100ffffff00ULL, 0x00000100ffffff01ULL,
    0x00000100ffff0000ULL, 0x00000100ffff0101ULL, 0x00000100ff00ff00ULL, 0x00000100ff0000ffULL,
    0x00000100ff000000ULL, 0x00000100ff000001ULL, 0x00000100ff000100ULL, 0x00000100ff010000ULL,
    0x0000010000ffff00ULL, 0x0000010000ff00ffULL, 0x0000010000ff0000ULL, 0x0000010000ff0001ULL,
    0x0000010000ff0100ULL, 0x000001000000ffffULL, 0x000001000000ff00ULL, 0x000001000000ff01ULL,
    0x00000100000000ffULL, 0x0000010000000000ULL, 0x0000010000000001ULL, 0x00000100000001ffULL,
    0x0000010000000100ULL, 0x0000010000000101ULL, 0x000001000001ff00ULL, 0x00000100000100ffULL,
    0x0000010000010000ULL, 0x0000010000010001ULL, 0x0000010000010100ULL, 0x0000010001ffff00ULL,
    0x0000010001ff0000ULL, 0x0000010001ff0100ULL, 0x000001000100ff00ULL, 0x00000100010000ffULL,
    0x0000010001000000ULL, 0x0000010001000001ULL, 0x00000100010001ffULL, 0x0000010001000100ULL,
    0x0000010001010000ULL, 0x00000101ffff00ffULL, 0x00000101ffff01ffULL, 0x00000101ff000000ULL,
    0x00000101ff000101ULL, 0x00000101ff01ffffULL, 0x00000101ff010000ULL, 0x00000101ff010001ULL,
    0x00000101ff010100ULL, 0x0000010100ff0000ULL, 0x0000010100ff01ffULL, 0x0000010100ff0100ULL,
    0x000001010000ff00ULL, 0x0000010100000000ULL, 0x0000010100000001ULL, 0x00000101000001ffULL,
    0x0000010100000100ULL, 0x000001010001ff01ULL, 0x0000010100010000ULL, 0x00000101000101ffULL,
    0x0000010100010101ULL, 0x0000010101ffff00ULL, 0x0000010101ff0101ULL, 0x000001010100ff01ULL,
    0x0000010101000000ULL, 0x0000010101000001ULL, 0x00000101010001ffULL, 0x0000010101000101ULL,
    0x000001010101ff00ULL, 0x0001ffffffff0000ULL, 0x0001ffffff0000ffULL, 0x0001ffffff000001ULL,
    0x0001ffffff000100ULL, 0x0001ffffff010000ULL, 0x0001ffff00ff00ffULL, 0x0001ffff0000ffffULL,
    0x0001ffff00000000ULL, 0x0001ffff00000001ULL, 0x0001ffff000001ffULL, 0x0001ffff00000101ULL,
    0x0001ffff0001ff00ULL, 0x0001ffff000100ffULL, 0x0001ffff00010001ULL, 0x0001ffff00010100ULL,
    0x0001ffff01ffff00ULL, 0x0001ffff01000001ULL, 0x0001ffff01010000ULL, 0x0001ff00ffffff00ULL,
    0x0001ff00ffff00ffULL, 0x0001ff00ffff0001ULL, 0x0001ff00ffff0100ULL, 0x0001ff00ff00ff01ULL,
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
    0x0001ff00ff000000ULL, 0x0001ff00ff01ff00ULL, 0x0001ff00ff01ff01ULL, 0x0001ff00ff010001ULL,
    0x0001ff00ff010100ULL, 0x0001ff0000ff0000ULL, 0x0001ff0000ff0100ULL, 0x0001ff000000ff00ULL,
    0x0001ff0000000000ULL, 0x0001ff0000000001ULL, 0x0001ff0000000100ULL, 0x0001ff0000010000ULL,
    0x0001ff0000010001ULL, 0x0001ff0000010101ULL, 0x0001ff0001ff00ffULL, 0x0001ff0001ff0101ULL,
    0x0001ff000100ff01ULL, 0x0001ff0001000000ULL, 0x0001ff000101ff00ULL, 0x0001ff0001010001ULL,
    0x0001ff0001010100ULL, 0x0001ff01ff00ff00ULL, 0x0001ff01ff000001ULL, 0x0001ff01ff000100ULL,
    0x0001ff0100ffffffULL, 0x0001ff0100ffff00ULL, 0x0001ff0100ff0001ULL, 0x0001ff0100000000ULL,
    0x0001ff0100000001ULL, 0x0001ff01000001ffULL, 0x0001ff010001ffffULL, 0x0001ff0101ff0000ULL,
    0x0001ff010100ff00ULL, 0x0001ff0101000001ULL, 0x0001ff0101010000ULL, 0x000100ffff00ff00ULL,
    0x000100ffff00ff01ULL, 0x000100ffff000000ULL, 0x000100ffff000001ULL, 0x000100ffff000101ULL,
    0x000100ffff01ff00ULL, 0x000100ffff010001ULL, 0x000100ffff010100ULL, 0x000100ff00ffffffULL,
    0x000100ff00ffff01ULL, 0x000100ff00ff0000ULL, 0x000100ff00ff01ffULL, 0x000100ff00ff0101ULL,
    0x000100ff0000ff00ULL, 0x000100ff000000ffULL, 0x000100ff00000000ULL, 0x000100ff00000001ULL,
    0x000100ff00000100ULL, 0x000100ff00000101ULL, 0x000100ff0001ffffULL, 0x000100ff0001ff01ULL,
    0x000100ff00010000ULL, 0x000100ff01ff00ffULL, 0x000100ff01ff0000ULL, 0x000100ff01ff0100ULL,
    0x000100ff0100ffffULL, 0x000100ff0100ff01ULL, 0x000100ff010000ffULL, 0x000100ff01000000ULL,
    0x000100ff01000001ULL, 0x000100ff010001ffULL, 0x000100ff01000101ULL, 0x000100ff0101ff00ULL,
    0x000100ff010100ffULL, 0x000100ff01010100ULL, 0x00010000ffff0000ULL, 0x00010000ffff01ffULL,
    0x00010000ffff0101ULL, 0x00010000ff00ff00ULL, 0x00010000ff000000ULL, 0x00010000ff000001ULL,
    0x00010000ff000100ULL, 0x0001000000ff00ffULL, 0x0001000000ff0000ULL, 0x0001000000ff0001ULL,
    0x0001000000ff0100ULL, 0x000100000000ffffULL, 0x000100000000ff00ULL, 0x00010000000000ffULL,
    0x0001000000000000ULL, 0x0001000000000001ULL, 0x0001000000000100ULL, 0x000100000001ff00ULL,
    0x00010000000100ffULL, 0x0001000000010000ULL, 0x0001000000010001ULL, 0x0001000000010100ULL,
    0x0001000001ff0001ULL, 0x0001000001ff0100ULL, 0x0001000001ff0101ULL, 0x000100000100ff00ULL,
    0x0001000001000000ULL, 0x0001000001000001ULL, 0x0001000001000100ULL, 0x0001000001000101ULL,
    0x000100000101ff01ULL, 0x0001000001010000ULL, 0x0001000001010001ULL, 0x00010000010101ffULL,
    0x00010001ffffff01ULL, 0x00010001ffff0100ULL, 0x00010001ff000000ULL, 0x00010001ff01ffffULL,
    0x00010001ff010001ULL, 0x00010001ff0101ffULL, 0x00010001ff010100ULL, 0x0001000100ffffffULL,
    0x0001000100ff0000ULL, 0x0001000100ff01ffULL, 0x0001000100ff0101ULL, 0x000100010000ff00ULL,
    0x00010001000000ffULL, 0x0001000100000000ULL, 0x0001000100000001ULL, 0x00010001000001ffULL,
    0x0001000100000101ULL, 0x000100010001ffffULL, 0x0001000100010000ULL, 0x00010001000101ffULL,
    0x0001000101ffffffULL, 0x0001000101ffff01ULL, 0x0001000101ff0000ULL, 0x0001000101ff0101ULL,
    0x00010001010000ffULL, 0x0001000101000001ULL, 0x00010001010001ffULL, 0x0001000101000100ULL,
    0x000100010101ffffULL, 0x00010001010100ffULL, 0x0001000101010001ULL, 0x0001000101010101ULL,
    0x000101ffff000001ULL, 0x000101ffff000100ULL, 0x000101ffff010000ULL, 0x000101ff00ffff00ULL,
    0x000101ff0000ff01ULL, 0x000101ff00000000ULL, 0x000101ff00000101ULL, 0x000101ff0001ff00ULL,
    0x000101ff00010100ULL, 0x000101ff01ff0000ULL, 0x000101ff0100ff00ULL, 0x000101ff010001ffULL,
    0x000101ff01010001ULL, 0x00010100ffffff00ULL, 0x00010100ffff00ffULL, 0x00010100ff00ffffULL,
    0x00010100ff000000ULL, 0x00010100ff01ff00ULL, 0x00010100ff0100ffULL, 0x00010100ff010001ULL,
    0x00010100ff010100ULL, 0x0001010000ffffffULL, 0x0001010000ffff00ULL, 0x0001010000ff0000ULL,
    0x0001010000ff0001ULL, 0x0001010000ff01ffULL, 0x000101000000ff00ULL, 0x00010100000000ffULL,
    0x0001010000000000ULL, 0x0001010000000001ULL, 0x0001010000000100ULL, 0x000101000001ffffULL,
    0x0001010000010000ULL, 0x0001010000010101ULL, 0x0001010001ffff01ULL, 0x0001010001ff00ffULL,
    0x0001010001ff0101ULL, 0x0001010001000000ULL, 0x000101000101ff00ULL, 0x00010100010100ffULL,
    0x0001010001010000ULL, 0x0001010001010100ULL, 0x00010101ff00ff00ULL, 0x00010101ff000001ULL,
    0x00010101ff0001ffULL, 0x0001010100ffff00ULL, 0x0001010100ff00ffULL, 0x0001010100ff0100ULL,
    0x000101010000ffffULL, 0x0001010100000000ULL, 0x00010101000001ffULL, 0x0001010100000101ULL,
    0x00010101000100ffULL, 0x0001010100010000ULL, 0x0001010100010100ULL, 0x0001010101ff0001ULL,
    0x00010101010000ffULL, 0x00010101010001ffULL, 0x0001010101000101ULL, 0x0001010101010001ULL,
    0x01ffffffffffffffULL, 0x01ffffffffffff01ULL, 0x01ffffffffff01ffULL, 0x01ffffffffff0101ULL,
    0x01ffffffff01ffffULL, 0x01ffffffff01ff01ULL, 0x01ffffffff0101ffULL, 0x01ffffffff010101ULL,
    0x01ffffff00ff0000ULL, 0x01ffffff0000ffffULL, 0x01ffffff0000ff00ULL, 0x01ffffff000000ffULL,
    0x01ffffff00000001ULL, 0x01ffffff00000100ULL, 0x01ffffff00010000ULL, 0x01ffffff01ffffffULL,
    0x01ffffff01ffff01ULL, 0x01ffffff01ff01ffULL, 0x01ffffff01ff0101ULL, 0x01ffffff01000000ULL,
    0x01ffffff0101ffffULL, 0x01ffffff0101ff01ULL, 0x01ffffff010101ffULL, 0x01ffffff01010101ULL,
    0x01ffff00ffff0000ULL, 0x01ffff00ff00ff00ULL, 0x01ffff00ff0000ffULL, 0x01ffff00ff000001ULL,
    0x01ffff00ff000100ULL, 0x01ffff00ff010000ULL, 0x01ffff0000ffff00ULL, 0x01ffff0000ff00ffULL,
    0x01ffff0000ff0100ULL, 0x01ffff000000ffffULL, 0x01ffff000000ff01ULL, 0x01ffff0000000000ULL,
    0x01ffff0000000001ULL, 0x01ffff00000001ffULL, 0x01ffff0000000100ULL, 0x01ffff00000100ffULL,
    0x01ffff0000010001ULL, 0x01ffff0000010100ULL, 0x01ffff0001ff0000ULL, 0x01ffff0001ff0100ULL,
    0x01ffff00010000ffULL, 0x01ffff0001000001ULL, 0x01ffff0001000100ULL, 0x01ffff0001010000ULL,
    0x01ffff01ffffffffULL, 0x01ffff01ffffff01ULL, 0x01ffff01ffff01ffULL, 0x01ffff01ffff0101ULL,
    0x01ffff01ff000000ULL, 0x01ffff01ff01ffffULL, 0x01ffff01ff01ff01ULL, 0x01ffff01ff0101ffULL,
    0x01ffff01ff010101ULL, 0x01ffff010000ff00ULL, 0x01ffff01000000ffULL, 0x01ffff0100000100ULL,
    0x01ffff0100010000ULL, 0x01ffff0101ffffffULL, 0x01ffff0101ffff01ULL, 0x01ffff0101ff01ffULL,
    0x01ffff0101ff0101ULL, 0x01ffff0101000000ULL, 0x01ffff010101ffffULL, 0x01ffff010101ff01ULL,
    0x01ffff01010101ffULL, 0x01ffff0101010101ULL, 0x01ff00ffff0000ffULL, 0x01ff00ffff000100ULL,
    0x01ff00ff00ffff00ULL, 0x01ff00ff00ff00ffULL, 0x01ff00ff0000ff00ULL, 0x01ff00ff00000000ULL,
    0x01ff00ff00000101ULL, 0x01ff00ff0001ff00ULL, 0x01ff00ff000100ffULL, 0x01ff00ff00010100ULL,
    0x01ff00ff010000ffULL, 0x01ff00ff01000100ULL, 0x01ff0000ffffff00ULL, 0x01ff0000ffff0100ULL,
    0x01ff0000ff00ff01ULL, 0x01ff0000ff000000ULL, 0x01ff0000ff000101ULL, 0x01ff0000ff010001ULL,
    0x01ff0000ff010100ULL, 0x01ff000000ffffffULL, 0x01ff000000ffff00ULL, 0x01ff000000ff0000ULL,
    0x01ff000000ff01ffULL, 0x01ff00000000ff00ULL, 0x01ff0000000000ffULL, 0x01ff000000000000ULL,
    0x01ff000000000001ULL, 0x01ff000000000100ULL, 0x01ff000000000101ULL, 0x01ff000000010000ULL,
    0x01ff000000010001ULL, 0x01ff0000000101ffULL, 0x01ff000000010101ULL, 0x01ff000001ffff00ULL,
    0x01ff000001ff00ffULL, 0x01ff000001ff0001ULL, 0x01ff000001ff0100ULL, 0x01ff00000100ffffULL,
    0x01ff00000100ff01ULL, 0x01ff000001000000ULL, 0x01ff0000010001ffULL, 0x01ff000001010001ULL,
    0x01ff0001ff00ff00ULL, 0x01ff0001ff000001ULL, 0x01ff0001ff000100ULL, 0x01ff0001ff010000ULL,
    0x01ff000100ffff00ULL, 0x01ff000100ff00ffULL, 0x01ff000100ff0100ULL, 0x01ff000100ff0101ULL,
    0x01ff00010000ffffULL, 0x01ff000100000000ULL, 0x01ff000100000100ULL, 0x01ff000100000101ULL,
    0x01ff00010001ff00ULL, 0x01ff000100010001ULL, 0x01ff000100010101ULL, 0x01ff000101ff0000ULL,
    0x01ff00010100ff00ULL, 0x01ff000101000101ULL, 0x01ff0001010100ffULL, 0x01ff01ffffffffffULL,
    0x01ff01ffffffff01ULL, 0x01ff01ffffff01ffULL, 0x01ff01ffffff0101ULL, 0x01ff01ffff000000ULL,
    0x01ff01ffff01ffffULL, 0x01ff01ffff01ff01ULL, 0x01ff01ffff0101ffULL, 0x01ff01ffff010101ULL,
    0x01ff01ff00ffff00ULL, 0x01ff01ff00ff0000ULL, 0x01ff01ff0000ff00ULL, 0x01ff01ff000000ffULL,
    0x01ff01ff00000100ULL, 0x01ff01ff00010000ULL, 0x01ff01ff00010100ULL, 0x01ff01ff01ffffffULL,
    0x01ff01ff01ffff01ULL, 0x01ff01ff01ff01ffULL, 0x01ff01ff01ff0101ULL, 0x01ff01ff01000000ULL,
    0x01ff01ff0101ffffULL, 0x01ff01ff0101ff01ULL, 0x01ff01ff010101ffULL, 0x01ff01ff01010101ULL,
    0x01ff0100ffff0000ULL, 0x01ff0100ffff0001ULL, 0x01ff0100ff00ff00ULL, 0x01ff0100ff0000ffULL,
    0x01ff0100ff000001ULL, 0x01ff0100ff010000ULL, 0x01ff010000ffff00ULL, 0x01ff010000ff00ffULL,
    0x01ff010000ff0001ULL, 0x01ff010000ff0100ULL, 0x01ff01000000ffffULL, 0x01ff01000000ff01ULL,
    0x01ff010000000000ULL, 0x01ff010000000101ULL, 0x01ff01000001ff00ULL, 0x01ff0100000100ffULL,
    0x01ff010001ff0000ULL, 0x01ff010001000001ULL, 0x01ff010001000100ULL, 0x01ff010001010000ULL,
    0x01ff0101ffffffffULL, 0x01ff0101ffffff01ULL, 0x01ff0101ffff01ffULL, 0x01ff0101ffff0101ULL,
    0x01ff0101ff000000ULL, 0x01ff0101ff01ffffULL, 0x01ff0101ff01ff01ULL, 0x01ff0101ff0101ffULL,
    0x01ff0101ff010101ULL, 0x01ff010100ff0000ULL, 0x01ff01010000ff00ULL, 0x01ff0101000000ffULL,
    0x01ff010100000001ULL, 0x01ff010101ffffffULL, 0x01ff010101ffff01ULL, 0x01ff010101ff01ffULL,
    0x01ff010101ff0101ULL, 0x01ff010101000000ULL, 0x01ff01010101ffffULL, 0x01ff01010101ff01ULL,
    0x01ff0101010101ffULL, 0x01ff010101010101ULL, 0x0100ffffffff0000ULL, 0x0100ffffff00ff00ULL,
    0x0100ffffff000001ULL, 0x0100ffffff0001ffULL, 0x0100ffffff000100ULL, 0x0100ffffff010000ULL,
    0x0100ffff00ffff00ULL, 0x0100ffff00ff0001ULL, 0x0100ffff00ff0100ULL, 0x0100ffff00000000ULL,
    0x0100ffff000001ffULL, 0x0100ffff00000101ULL, 0x0100ffff00010100ULL, 0x0100ffff00010101ULL,
    0x0100ffff01ff0000ULL, 0x0100ffff0100ff00ULL, 0x0100ffff010000ffULL, 0x0100ffff01000001ULL,
    0x0100ffff01000100ULL, 0x0100ffff01010000ULL, 0x0100ff00ffffff00ULL, 0x0100ff00ffff00ffULL,
    0x0100ff00ffff0001ULL, 0x0100ff00ffff0100ULL, 0x0100ff00ff00ffffULL, 0x0100ff00ff000000ULL,
    0x0100ff00ff0001ffULL, 0x0100ff00ff000101ULL, 0x0100ff00ff01ff00ULL, 0x0100ff00ff0100ffULL,
    0x0100ff00ff010001ULL, 0x0100ff00ff010100ULL, 0x0100ff0000ffffffULL, 0x0100ff0000ff0000ULL,
    0x0100ff000000ffffULL, 0x0100ff000000ff00ULL, 0x0100ff00000000ffULL, 0x0100ff0000000000ULL,
    0x0100ff0000000001ULL, 0x0100ff0000000100ULL, 0x0100ff000001ff01ULL, 0x0100ff0000010000ULL,
    0x0100ff0001ff00ffULL, 0x0100ff0001ff0001ULL, 0x0100ff000100ff01ULL, 0x0100ff0001000000ULL,
    0x0100ff00010001ffULL, 0x0100ff000101ff00ULL, 0x0100ff00010100ffULL, 0x0100ff0001010001ULL,
    0x0100ff0001010100ULL, 0x0100ff01ffff0000ULL, 0x0100ff01ff00ff00ULL, 0x0100ff01ff0000ffULL,
    0x0100ff01ff000100ULL, 0x0100ff01ff010000ULL, 0x0100ff0100ff00ffULL, 0x0100ff0100ff0001ULL,
    0x0100ff0100ff0100ULL, 0x0100ff010000ffffULL, 0x0100ff010000ff01ULL, 0x0100ff0100000000ULL,
    0x0100ff01000001ffULL, 0x0100ff0100010001ULL, 0x0100ff0100010100ULL, 0x0100ff0101ff0000ULL,
    0x0100ff01010000ffULL, 0x0100ff0101000001ULL, 0x0100ff0101010100ULL, 0x010000ffffffff00ULL,
    0x010000ffffff00ffULL, 0x010000ffffff0001ULL, 0x010000ffff00ffffULL, 0x010000ffff000000ULL,
    0x010000ffff0001ffULL, 0x010000ffff010001ULL, 0x010000ff00ffffffULL, 0x010000ff00ff0101ULL,
    0x010000ff0000ff00ULL, 0x010000ff000000ffULL, 0x010000ff00000000ULL, 0x010000ff00000001ULL,
    0x010000ff000001ffULL, 0x010000ff00000100ULL, 0x010000ff0001ffffULL, 0x010000ff0001ff00ULL,
    0x010000ff0001ff01ULL, 0x010000ff00010000ULL, 0x010000ff01ff00ffULL, 0x010000ff01ff0001ULL,
    0x010000ff0100ff01ULL, 0x010000ff010000ffULL, 0x010000ff01000000ULL, 0x010000ff010001ffULL,
    0x010000ff0101ff00ULL, 0x010000ff01010100ULL, 0x01000000ffffffffULL, 0x01000000ffff0000ULL,
    0x01000000ffff01ffULL, 0x01000000ffff0101ULL, 0x01000000ff00ffffULL, 0x01000000ff00ff00ULL,
    0x01000000ff0000ffULL, 0x01000000ff000000ULL, 0x01000000ff000001ULL, 0x01000000ff000100ULL,
    0x01000000ff01ff00ULL, 0x01000000ff010000ULL, 0x01000000ff010100ULL, 0x01000000ff010101ULL,
    0x0100000000ffff00ULL, 0x0100000000ff00ffULL, 0x0100000000ff0000ULL, 0x0100000000ff0001ULL,
    0x0100000000ff0100ULL, 0x010000000000ffffULL, 0x010000000000ff00ULL, 0x010000000000ff01ULL,
    0x01000000000000ffULL, 0x0100000000000000ULL, 0x0100000000000001ULL, 0x01000000000001ffULL,
    0x0100000000000100ULL, 0x0100000000000101ULL, 0x010000000001ff00ULL, 0x01000000000100ffULL,
    0x0100000000010000ULL, 0x0100000000010001ULL, 0x0100000000010100ULL, 0x0100000001ffff00ULL,
    0x0100000001ff0000ULL, 0x0100000001ff01ffULL, 0x010000000100ff00ULL, 0x010000000100ff01ULL,
    0x01000000010000ffULL, 0x0100000001000000ULL, 0x0100000001000001ULL, 0x0100000001000100ULL,
    0x0100000001000101ULL, 0x010000000101ffffULL, 0x010000000101ff01ULL, 0x0100000001010000ULL,
    0x01000000010101ffULL, 0x0100000001010101ULL, 0x01000001ffffff00ULL, 0x01000001ffff00ffULL,
    0x01000001ff00ffffULL, 0x01000001ff000000ULL, 0x01000001ff000100ULL, 0x01000001ff01ffffULL,
    0x01000001ff010001ULL, 0x01000001ff010100ULL, 0x0100000100ff0000ULL, 0x0100000100ff01ffULL,
    0x0100000100ff0100ULL, 0x010000010000ff00ULL, 0x010000010000ff01ULL, 0x0100000100000000ULL,
    0x0100000100000001ULL, 0x0100000100000100ULL, 0x0100000100010000ULL, 0x01000001000101ffULL,
    0x0100000101ffff01ULL, 0x0100000101ff00ffULL, 0x0100000101ff0100ULL, 0x0100000101ff0101ULL,
    0x010000010100ff01ULL, 0x01000001010000ffULL, 0x0100000101000000ULL, 0x01000001010100ffULL,
    0x0100000101010001ULL, 0x0100000101010100ULL, 0x010001ffffff0000ULL, 0x010001ffff000001ULL,
    0x010001ffff000100ULL, 0x010001ffff010000ULL, 0x010001ff00ffff00ULL, 0x010001ff00ff0001ULL,
    0x010001ff0000ffffULL, 0x010001ff0000ff01ULL, 0x010001ff00000000ULL, 0x010001ff00000001ULL,
    0x010001ff00000101ULL, 0x010001ff000100ffULL, 0x010001ff00010000ULL, 0x010001ff01ff0000ULL,
    0x010001ff0100ff00ULL, 0x010001ff01000001ULL, 0x010001ff01000100ULL, 0x010001ff01010000ULL,
    0x01000100ffff00ffULL, 0x01000100ffff0001ULL, 0x01000100ffff0100ULL, 0x01000100ff00ffffULL,
    0x01000100ff00ff01ULL, 0x01000100ff000000ULL, 0x01000100ff0001ffULL, 0x01000100ff000101ULL,
    0x01000100ff01ffffULL, 0x01000100ff01ff00ULL, 0x01000100ff0100ffULL, 0x01000100ff010001ULL,
    0x0100010000ffffffULL, 0x0100010000ffff01ULL, 0x0100010000ff0000ULL, 0x0100010000ff01ffULL,
    0x0100010000ff0101ULL, 0x010001000000ff00ULL, 0x01000100000000ffULL, 0x0100010000000000ULL,
    0x0100010000000001ULL, 0x0100010000000100ULL, 0x010001000001ff01ULL, 0x0100010000010000ULL,
    0x0100010000010001ULL, 0x0100010000010101ULL, 0x0100010001ffff00ULL, 0x0100010001ff00ffULL,
    0x010001000100ffffULL, 0x010001000100ff01ULL, 0x0100010001000000ULL, 0x0100010001000101ULL,
    0x010001000101ff00ULL, 0x0100010001010001ULL, 0x01000101ffff0000ULL, 0x01000101ff000000ULL,
    0x01000101ff010000ULL, 0x0100010100ff00ffULL, 0x0100010100ff0001ULL, 0x0100010100ff0100ULL,
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
    0x010001010000ffffULL, 0x0100010100000000ULL, 0x01000101000001ffULL, 0x010001010001ff00ULL,
    0x0100010101ff0000ULL, 0x010001010100ff00ULL, 0x01000101010000ffULL, 0x0100010101000000ULL,
    0x0100010101000001ULL, 0x0101ffffffffffffULL, 0x0101ffffffffff01ULL, 0x0101ffffffff01ffULL,
    0x0101ffffffff0101ULL, 0x0101ffffff000000ULL, 0x0101ffffff01ffffULL, 0x0101ffffff01ff01ULL,
    0x0101ffffff0101ffULL, 0x0101ffffff010101ULL, 0x0101ffff00ff0000ULL, 0x0101ffff0000ff00ULL,
    0x0101ffff000000ffULL, 0x0101ffff00000001ULL, 0x0101ffff00000100ULL, 0x0101ffff01ffffffULL,
    0x0101ffff01ffff01ULL, 0x0101ffff01ff01ffULL, 0x0101ffff01ff0101ULL, 0x0101ffff01000000ULL,
    0x0101ffff0101ffffULL, 0x0101ffff0101ff01ULL, 0x0101ffff010101ffULL, 0x0101ffff01010101ULL,
    0x0101ff00ffff0000ULL, 0x0101ff00ffff0100ULL, 0x0101ff00ff00ff00ULL, 0x0101ff00ff0000ffULL,
    0x0101ff00ff000001ULL, 0x0101ff00ff000100ULL, 0x0101ff00ff000101ULL, 0x0101ff0000ff0001ULL,
    0x0101ff0000ff0100ULL, 0x0101ff000000ff00ULL, 0x0101ff0000000000ULL, 0x0101ff00000001ffULL,
    0x0101ff0000000101ULL, 0x0101ff000001ff00ULL, 0x0101ff00000100ffULL, 0x0101ff0001ff0000ULL,
    0x0101ff000100ffffULL, 0x0101ff000100ff01ULL, 0x0101ff0001000001ULL, 0x0101ff0001000100ULL,
    0x0101ff01ffffff01ULL, 0x0101ff01ffff01ffULL, 0x0101ff01ffff0101ULL, 0x0101ff01ff00ffffULL,
    0x0101ff01ff000100ULL, 0x0101ff01ff01ff01ULL, 0x0101ff01ff0101ffULL, 0x0101ff01ff010101ULL,
    0x0101ff0100ff0000ULL, 0x0101ff010000ff00ULL, 0x0101ff0100000001ULL, 0x0101ff0100000100ULL,
    0x0101ff0100010000ULL, 0x0101ff0101ffffffULL, 0x0101ff0101ffff01ULL, 0x0101ff0101ff01ffULL,
    0x0101ff0101ff0101ULL, 0x0101ff0101000000ULL, 0x0101ff010101ffffULL, 0x0101ff010101ff01ULL,
    0x0101ff01010101ffULL, 0x0101ff0101010101ULL, 0x010100ffff000100ULL, 0x010100ffff010000ULL,
    0x010100ff00ffff00ULL, 0x010100ff00ff00ffULL, 0x010100ff0000ffffULL, 0x010100ff000000ffULL,
    0x010100ff00000000ULL, 0x010100ff000001ffULL, 0x010100ff00000101ULL, 0x010100ff0001ff00ULL,
    0x010100ff00010000ULL, 0x010100ff00010001ULL, 0x010100ff000101ffULL, 0x010100ff00010100ULL,
    0x010100ff01ff0000ULL, 0x01010000ffff0001ULL, 0x01010000ffff0100ULL, 0x01010000ff00ffffULL,
    0x01010000ff00ff01ULL, 0x01010000ff000000ULL, 0x01010000ff0001ffULL, 0x01010000ff010001ULL,
    0x01010000ff010100ULL, 0x0101000000ffff01ULL, 0x0101000000ff0000ULL, 0x010100000000ff00ULL,
    0x01010000000000ffULL, 0x0101000000000000ULL, 0x0101000000000001ULL, 0x0101000000000100ULL,
    0x0101000000010000ULL, 0x0101000000010101ULL, 0x0101000001ffff00ULL, 0x0101000001ff00ffULL,
    0x0101000001ff0000ULL, 0x0101000001ff0001ULL, 0x0101000001ff0100ULL, 0x010100000100ff01ULL,
    0x0101000001000000ULL, 0x01010000010001ffULL, 0x01010001ffff0000ULL, 0x01010001ff00ff00ULL,
    0x01010001ff000001ULL, 0x01010001ff000101ULL, 0x01010001ff01ff00ULL, 0x01010001ff010000ULL,
    0x0101000100ff00ffULL, 0x0101000100ff0001ULL, 0x0101000100ff0101ULL, 0x010100010000ff01ULL,
    0x0101000100000000ULL, 0x0101000100000001ULL, 0x01010001000001ffULL, 0x010100010001ffffULL,
    0x010100010001ff01ULL, 0x0101000101ff0001ULL, 0x010100010100ffffULL, 0x0101000101000000ULL,
    0x0101000101000001ULL, 0x0101000101000100ULL, 0x010100010101ff00ULL, 0x01010001010100ffULL,
    0x0101000101010001ULL, 0x010101ffffffffffULL, 0x010101ffffffff01ULL, 0x010101ffffff01ffULL,
    0x010101ffffff0101ULL, 0x010101ffff01ffffULL, 0x010101ffff01ff01ULL, 0x010101ffff0101ffULL,
    0x010101ffff010101ULL, 0x010101ff0000ff00ULL, 0x010101ff000000ffULL, 0x010101ff00000001ULL,
    0x010101ff00000100ULL, 0x010101ff01ffffffULL, 0x010101ff01ffff01ULL, 0x010101ff01ff01ffULL,
    0x010101ff01ff0101ULL, 0x010101ff01000000ULL, 0x010101ff0101ffffULL, 0x010101ff0101ff01ULL,
    0x010101ff010101ffULL, 0x010101ff01010101ULL, 0x01010100ffff0000ULL, 0x01010100ff0000ffULL,
    0x01010100ff000100ULL, 0x01010100ff01ff00ULL, 0x01010100ff010000ULL, 0x0101010000ffff00ULL,
    0x010101000000ffffULL, 0x0101010000000000ULL, 0x0101010000000101ULL, 0x010101000001ff00ULL,
    0x0101010000010001ULL, 0x0101010000010100ULL, 0x010101000100ffffULL, 0x0101010001000001ULL,
    0x01010101ffffffffULL, 0x01010101ffffff01ULL, 0x01010101ffff01ffULL, 0x01010101ffff0101ULL,
    0x01010101ff01ffffULL, 0x01010101ff01ff01ULL, 0x01010101ff0101ffULL, 0x01010101ff010101ULL,
    0x010101010000ff00ULL, 0x01010101000000ffULL, 0x0101010100000001ULL, 0x0101010101ffffffULL,
    0x0101010101ffff01ULL, 0x0101010101ff01ffULL, 0x0101010101ff0101ULL, 0x0101010101000000ULL,
    0x010101010101ffffULL, 0x010101010101ff01ULL, 0x01010101010101ffULL, 0x0101010101010101ULL,
};

// Scale of an IQ1_M super-block. Unlike every other K-quant here the f16 scale
// is not a field: its sixteen bits are scattered four at a time across the top
// nibbles of the four scale halfwords, which also carry the 3-bit sub-scales.
__device__ __forceinline__ float iq1m_scale(const unsigned char* base) {
    unsigned short sc[4];
    memcpy(sc, base + 48, 8);
    const unsigned short bits = (unsigned short)(
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) |
        (sc[3] & 0xf000));
    return __half2float(*((const __half*)&bits));
}

__device__ __forceinline__ float iq1m_value(
    const unsigned char* packed, int absolute
) {
    // 56 bytes per 256 values: qs[32] qh[16] scales[8]. Every group of eight
    // weights takes an 11-bit grid index -- eight bits from qs, three from the
    // nibble of qh that covers it -- plus a per-group sign for a +-0.125 delta.
    const int block = absolute / 256;
    const int within = absolute & 255;
    const unsigned char* base = packed + block * 56;
    unsigned short sc[4];
    memcpy(sc, base + 48, 8);
    const int ib = within / 32;
    const int group = (within % 32) / 8;
    const int lane = within & 7;
    const unsigned char qh = base[32 + ib * 2 + group / 2];
    const unsigned int index = (unsigned int)base[ib * 4 + group] |
        (((unsigned int)qh << ((group & 1) ? 4 : 8)) & 0x700u);
    const float delta = (qh & ((group & 1) ? 0x80 : 0x08)) ? -0.125f : 0.125f;
    // The two halves of a sub-block carry separate 3-bit scales, three bits
    // apart in the halfword covering this pair of sub-blocks.
    const int shift = 6 * (ib & 1) + (group < 2 ? 0 : 3);
    const float scale =
        iq1m_scale(base) * (float)(2 * ((sc[ib / 2] >> shift) & 7) + 1);
    const float weight =
        (float)(signed char)((kIq1sGrid[index] >> (8 * lane)) & 0xffULL);
    return scale * (weight + delta);
}

extern "C" __global__
void iq1m_matvec_transposed(
    const unsigned char* packed, const float* vector, float* output,
    const int input_size, const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x)
        partial += iq1m_value(packed, row * input_size + input) * vector[input];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

// IQ1_S, the format the grid above is named for: 50 bytes per 256 values --
// d(2) qs[32] qh[8*2]. Everything IQ1_M scatters, this one keeps in one place.
// A single halfword of qh covers a whole 32-value group: the high three bits of
// each of its four 11-bit grid indices (the low eight are qs bytes), the
// group's 3-bit scale multiplier in bits 12-14, and in bit 15 the sign of the
// +-0.125 delta every weight in the group carries. A group is therefore exactly
// one Q8 activation block, which is what lets the DP4A path below be a plain
// *_MIN kernel rather than needing half-group scales.
__device__ __forceinline__ float iq1s_value(
    const unsigned char* packed, int absolute
) {
    const int block = absolute / 256;
    const int within = absolute & 255;
    const unsigned char* base = packed + block * 50;
    const int group = within >> 5, part = (within >> 3) & 3, lane = within & 7;
    unsigned short qh;
    memcpy(&qh, base + 34 + group * 2, 2);
    const unsigned int index = (unsigned int)base[2 + group * 4 + part] |
        ((((unsigned int)qh >> (3 * part)) & 7u) << 8);
    const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
    const float scale = __half2float(*((const __half*)base)) *
        (float)(2 * ((qh >> 12) & 7) + 1);
    const float weight =
        (float)(signed char)((kIq1sGrid[index] >> (8 * lane)) & 0xffULL);
    return scale * (weight + delta);
}

extern "C" __global__
void iq1s_matvec_transposed(
    const unsigned char* packed, const float* vector, float* output,
    const int input_size, const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x)
        partial += iq1s_value(packed, row * input_size + input) * vector[input];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// IQ1_S against a Q8-quantized activation.
//
// The grid entries are eight int8 in a 64-bit word, so a group of eight weights
// is two DP4A operands with no unpacking at all -- no sign expansion, no nibble
// split. The one thing in the way is the delta: a weight reconstructs as
// scale * (grid_value + delta) with delta = +-1/8 shared by the group, and a
// constant added to every weight is exactly what the _MIN kernels' offset
// handles, at the price of the activation sums and their smaller tile.
//
// It does not have to be paid, because the delta is a power of two. Grid values
// are -1, 0 and 1, so 8*grid_value +- 1 is an int8 in [-9, 9] and
//
//     scale * (grid_value + delta) == (scale / 8) * (8 * grid_value +- 1)
//
// exactly -- no rounding anywhere, the scale only loses an exponent. So the
// delta folds into the int8 weights themselves and IQ1_S becomes a symmetric
// format for every kernel downstream, which is what puts it on the wide MMQ
// tile instead of the 32-row _MIN one.
//
// Folding is three SIMD byte operations: shift the packed grid word left by
// three (masking off the bits that would cross into the next byte, since there
// is no byte-wise shift) and add the sign word, +1 or -1 per byte.
__device__ __forceinline__ void iq1s_q8_words(
    const unsigned long long entry, const unsigned int signs,
    int* low, int* high
) {
    *low = (int)__vadd4(((unsigned int)entry << 3) & 0xf8f8f8f8u, signs);
    *high = (int)__vadd4(
        ((unsigned int)(entry >> 32) << 3) & 0xf8f8f8f8u, signs);
}

__device__ __forceinline__ float iq1s_q8_group(
    const unsigned char* row_data,
    const signed char* vector,
    const __half* vector_scales,
    const int linear_group
) {
    const int block = linear_group >> 3;
    const int group = linear_group & 7;
    const unsigned char* base = row_data + block * 50;
    unsigned short qh;
    unsigned int codes;
    memcpy(&qh, base + 34 + group * 2, 2);
    memcpy(&codes, base + 2 + group * 4, 4);

    const int4* activation_vectors = (const int4*)(vector + linear_group * 32);
    const int4 activation_low = activation_vectors[0];
    const int4 activation_high = activation_vectors[1];
    const int acts[8] = {
        activation_low.x, activation_low.y,
        activation_low.z, activation_low.w,
        activation_high.x, activation_high.y,
        activation_high.z, activation_high.w};

    // -1 per byte when the group's delta is negative, +1 per byte when it is
    // positive. 0xffffffff is that -1: __vadd4 wraps per byte.
    const unsigned int signs = (qh & 0x8000) ? 0xffffffffu : 0x01010101u;
    int dot = 0;
    #pragma unroll
    for (int part = 0; part < 4; ++part) {
        const unsigned long long entry = kIq1sGrid[
            ((codes >> (8 * part)) & 255u) |
            ((((unsigned int)qh >> (3 * part)) & 7u) << 8)];
        int low, high;
        iq1s_q8_words(entry, signs, &low, &high);
        dot = __dp4a(low, acts[part * 2], dot);
        dot = __dp4a(high, acts[part * 2 + 1], dot);
    }
    const float scale = __half2float(*((const __half*)base)) *
        (float)(2 * ((qh >> 12) & 7) + 1) * 0.125f;
    return scale * (float)dot * __half2float(vector_scales[linear_group]);
}

FLYWEIGHT_Q8_MATVEC(iq1s_q8_matvec_transposed_warp, iq1s_q8_group, 50)
FLYWEIGHT_Q8_LM_HEAD(iq1s_q8_lm_head_argmax_warp, iq1s_q8_group, 50)

// Batched twin of iq1s_q8_group. A group of 32 is one scale, so both halves of
// the Q8 block get it.
__device__ __forceinline__ void iq1s_q8_decode(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high) {
    const int block = linear_group >> 3;
    const int group = linear_group & 7;
    const unsigned char* base = row_data + block * 50;
    unsigned short qh;
    unsigned int codes;
    memcpy(&qh, base + 34 + group * 2, 2);
    memcpy(&codes, base + 2 + group * 4, 4);
    const unsigned int signs = (qh & 0x8000) ? 0xffffffffu : 0x01010101u;
    #pragma unroll
    for (int part = 0; part < 4; ++part) {
        const unsigned long long entry = kIq1sGrid[
            ((codes >> (8 * part)) & 255u) |
            ((((unsigned int)qh >> (3 * part)) & 7u) << 8)];
        iq1s_q8_words(entry, signs, &words[part * 2], &words[part * 2 + 1]);
    }
    const float scale = __half2float(*((const __half*)base)) *
        (float)(2 * ((qh >> 12) & 7) + 1) * 0.125f;
    *scale_low = scale;
    *scale_high = scale;
}

FLYWEIGHT_Q8_MATVEC_ROWS(iq1s_q8_matvec_transposed_rows, iq1s_q8_decode, 50)
FLYWEIGHT_Q8_LM_HEAD_ROWS(iq1s_q8_lm_head_argmax_warp, iq1s_q8_decode, 50)
FLYWEIGHT_Q8_MATMUL_TILED(iq1s_q8_matmul_tiled, iq1s_q8_decode, 50)

// MMQ-side twins of the decoders below: the same bits from 16-bit loads (a
// 66-, 98- or 50-byte block aligns to two bytes, so the byte-wise memcpy
// compiled to one load per byte), and the codebook from a shared-memory copy
// the kernel fills once per block instead of four global lookups per group.
// Nsight had the decode phase as the single-scale MMQ's largest at k32.
__device__ __forceinline__ unsigned int load_u32_2aligned(const unsigned char* p) {
    const unsigned short* h = (const unsigned short*)p;
    return (unsigned int)h[0] | ((unsigned int)h[1] << 16);
}
__device__ __forceinline__ void iq2xxs_q8_tables(unsigned char* tables) {
    unsigned long long* grid = (unsigned long long*)tables;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) grid[i] = kIq2xxsGrid[i];
}
__device__ __forceinline__ void iq2xxs_q8_decode_t(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high, const unsigned char* tables) {
    const unsigned long long* grid = (const unsigned long long*)tables;
    const int block = linear_group >> 3;
    const int group = linear_group & 7;
    const unsigned char* base = row_data + block * 66;
    const unsigned int low = load_u32_2aligned(base + 2 + group * 8);
    const unsigned int high = load_u32_2aligned(base + 6 + group * 8);
    #pragma unroll
    for (int quad = 0; quad < 4; ++quad) {
        const unsigned int signs =
            iq2xxs_unpack_signs((high >> (7 * quad)) & 127);
        const unsigned long long pattern = grid[(low >> (8 * quad)) & 255];
        const int masks_first = __vcmpne4(signs & 0x08040201u, 0);
        const int masks_second = __vcmpne4(signs & 0x80402010u, 0);
        words[quad * 2] = __vsub4(
            (int)(unsigned int)pattern ^ masks_first, masks_first);
        words[quad * 2 + 1] = __vsub4(
            (int)(unsigned int)(pattern >> 32) ^ masks_second, masks_second);
    }
    const float scale = (float)((int)(high >> 27) | 1) * 0.125f
        * __half2float(*((const __half*)base));
    *scale_low = scale;
    *scale_high = scale;
}
__device__ __forceinline__ void iq3xxs_q8_tables(unsigned char* tables) {
    unsigned int* grid = (unsigned int*)tables;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) grid[i] = kIq3xxsGrid[i];
    unsigned char* signs = tables + 1024;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) signs[i] = kIq2xxsSigns[i];
}
__device__ __forceinline__ void iq3xxs_q8_decode_t(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high, const unsigned char* tables) {
    const unsigned int* grid = (const unsigned int*)tables;
    const unsigned char* sign_table = tables + 1024;
    const int block = linear_group >> 3;
    const int group = linear_group & 7;
    const unsigned char* base = row_data + block * 98;
    const unsigned int q0 = load_u32_2aligned(base + 2 + group * 8);
    const unsigned int q1 = load_u32_2aligned(base + 6 + group * 8);
    const unsigned int aux = load_u32_2aligned(base + 66 + group * 4);
    #pragma unroll
    for (int quad = 0; quad < 4; ++quad) {
        const unsigned int q = quad < 2 ? q0 : q1;
        const unsigned int idx_first = (q >> (16 * (quad & 1))) & 255u;
        const unsigned int idx_second = (q >> (16 * (quad & 1) + 8)) & 255u;
        const unsigned int signs =
            (unsigned int)sign_table[(aux >> (7 * quad)) & 127] * 0x01010101u;
        const unsigned int pattern_first = grid[idx_first];
        const unsigned int pattern_second = grid[idx_second];
        const int masks_first = __vcmpne4(signs & 0x08040201u, 0);
        const int masks_second = __vcmpne4(signs & 0x80402010u, 0);
        words[quad * 2] =
            __vsub4((int)pattern_first ^ masks_first, masks_first);
        words[quad * 2 + 1] =
            __vsub4((int)pattern_second ^ masks_second, masks_second);
    }
    const float scale = __half2float(*((const __half*)base))
        * (0.5f + (float)(aux >> 28)) * 0.5f;
    *scale_low = scale;
    *scale_high = scale;
}
__device__ __forceinline__ void iq1s_q8_tables(unsigned char*) {}
__device__ __forceinline__ void iq1s_q8_decode_t(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high, const unsigned char*) {
    const int block = linear_group >> 3;
    const int group = linear_group & 7;
    const unsigned char* base = row_data + block * 50;
    const unsigned short qh = *((const unsigned short*)(base + 34 + group * 2));
    const unsigned int codes = load_u32_2aligned(base + 2 + group * 4);
    const unsigned int signs = (qh & 0x8000) ? 0xffffffffu : 0x01010101u;
    #pragma unroll
    for (int part = 0; part < 4; ++part) {
        const unsigned long long entry = kIq1sGrid[
            ((codes >> (8 * part)) & 255u) |
            ((((unsigned int)qh >> (3 * part)) & 7u) << 8)];
        iq1s_q8_words(entry, signs, &words[part * 2], &words[part * 2 + 1]);
    }
    const float scale = __half2float(*((const __half*)base)) *
        (float)(2 * ((qh >> 12) & 7) + 1) * 0.125f;
    *scale_low = scale;
    *scale_high = scale;
}

FLYWEIGHT_Q8_MMQ_ONE_T(iq2xxs_q8_mmq, iq2xxs_q8_decode_t, 66, iq2xxs_q8_tables, 2048)
FLYWEIGHT_Q8_MMQ_ONE_N(iq2xxs_q8_mmq_n, iq2xxs_q8_decode_t, 66, iq2xxs_q8_tables, 2048)
FLYWEIGHT_Q8_MMQ_ONE_T(iq3xxs_q8_mmq, iq3xxs_q8_decode_t, 98, iq3xxs_q8_tables, 1152)
FLYWEIGHT_Q8_MMQ_ONE_N(iq3xxs_q8_mmq_n, iq3xxs_q8_decode_t, 98, iq3xxs_q8_tables, 1152)
FLYWEIGHT_Q8_MMQ_ONE_T(iq1s_q8_mmq, iq1s_q8_decode_t, 50, iq1s_q8_tables, 0)
FLYWEIGHT_Q8_MMQ_ONE_N(iq1s_q8_mmq_n, iq1s_q8_decode_t, 50, iq1s_q8_tables, 0)
FLYWEIGHT_Q8_MMQ_ROUTED(iq1s_q8_mmq_routed, iq1s_q8_decode, 50, 8, 3)
FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(iq1s_q8_mmq_routed_w, iq1s_q8_decode, 50, 8, 3, FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// IQ1_M against a Q8-quantized activation.
//
// The same fold as IQ1_S, since it is the same grid and the same +-1/8 delta.
// Two things differ, and both happen to fit what is already here. The sign of
// the delta is per group of eight rather than per group of 32, so the sign word
// is picked per grid entry inside the loop instead of once. And the 3-bit
// sub-scales cover 16 values each, which is exactly the half-block split
// scale_low/scale_high already carries for IQ2_S -- so the format needs no new
// kernel shape at all, only this decoder.
__device__ __forceinline__ void iq1m_q8_decode(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high) {
    const int block = linear_group >> 3;
    const int ib = linear_group & 7;
    const unsigned char* base = row_data + block * 56;
    unsigned short sc[4];
    memcpy(sc, base + 48, 8);
    // 0.125 is the fold: the weights below carry 8*grid_value +- 1.
    const float d = iq1m_scale(base) * 0.125f;
    const int shift = 6 * (ib & 1);
    *scale_low = d * (float)(2 * ((sc[ib / 2] >> shift) & 7) + 1);
    *scale_high = d * (float)(2 * ((sc[ib / 2] >> (shift + 3)) & 7) + 1);
    #pragma unroll
    for (int group = 0; group < 4; ++group) {
        const unsigned int qh = base[32 + ib * 2 + group / 2];
        const unsigned int index = (unsigned int)base[ib * 4 + group] |
            ((qh << ((group & 1) ? 4 : 8)) & 0x700u);
        const unsigned int signs =
            (qh & ((group & 1) ? 0x80u : 0x08u)) ? 0xffffffffu : 0x01010101u;
        iq1s_q8_words(kIq1sGrid[index], signs,
                      &words[group * 2], &words[group * 2 + 1]);
    }
}

__device__ __forceinline__ float iq1m_q8_group(
    const unsigned char* row_data,
    const signed char* vector,
    const __half* vector_scales,
    const int linear_group
) {
    int words[8];
    float scale_low, scale_high;
    iq1m_q8_decode(row_data, linear_group, words, &scale_low, &scale_high);

    const int4* activation_vectors = (const int4*)(vector + linear_group * 32);
    const int4 activation_low = activation_vectors[0];
    const int4 activation_high = activation_vectors[1];
    const int acts[8] = {
        activation_low.x, activation_low.y,
        activation_low.z, activation_low.w,
        activation_high.x, activation_high.y,
        activation_high.z, activation_high.w};

    int dot_low = 0, dot_high = 0;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int dot = 0;
        dot = __dp4a(words[step * 2], acts[step * 2], dot);
        dot = __dp4a(words[step * 2 + 1], acts[step * 2 + 1], dot);
        if (step < 2) dot_low += dot; else dot_high += dot;
    }
    return ((float)dot_low * scale_low + (float)dot_high * scale_high)
        * __half2float(vector_scales[linear_group]);
}

FLYWEIGHT_Q8_MATVEC(iq1m_q8_matvec_transposed_warp, iq1m_q8_group, 56)
FLYWEIGHT_Q8_MATVEC_ROWS(iq1m_q8_matvec_transposed_rows, iq1m_q8_decode, 56)
FLYWEIGHT_Q8_MATMUL_TILED(iq1m_q8_matmul_tiled, iq1m_q8_decode, 56)
FLYWEIGHT_Q8_MMQ(iq1m_q8_mmq, iq1m_q8_decode, 56)
FLYWEIGHT_Q8_WMMA(iq1m_q8_mmq_wmma, iq1m_q8_decode, 56, false)
FLYWEIGHT_Q8_MMQ_N(iq1m_q8_mmq_n, iq1m_q8_decode, 56)
FLYWEIGHT_Q8_MMQ_ROUTED(iq1m_q8_mmq_routed, iq1m_q8_decode, 56, 8, 3)
FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(iq1m_q8_mmq_routed_w, iq1m_q8_decode, 56, 8, 3, FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// IQ2_XS against a Q8-quantized activation. Structurally this format is IQ2_S
// with IQ2_XXS's signs: the 4-bit scale nibble per 16 values is IQ2_S's, so the
// two halves of a 32-value Q8 block must accumulate separately, while the sign
// selector is the 7-bit codebook index IQ2_XXS uses rather than a literal byte.
// So the body below is iq2s_q8_group with the sign line swapped.
//
// The 9-bit grid index and the 7-bit sign selector share one uint16, which is
// why this needs no qh: entry & 511 picks the codebook row and entry >> 9 the
// sign pattern, both from the same load.
__device__ __forceinline__ float iq2xs_q8_group(
    const unsigned char* row_data,
    const signed char* vector,
    const __half* vector_scales,
    const int linear_group
) {
    const int block = linear_group >> 3;
    const int group = linear_group & 7;
    const unsigned char* base = row_data + block * 74;

    // 74 bytes per super-block leaves qs only 2-byte aligned, so the four
    // uint16 of this group come through memcpy and the compiler folds them
    // into whatever width the alignment actually permits.
    unsigned short entries[4];
    memcpy(entries, base + 2 + group * 8, 8);

    const int4* activation_vectors = (const int4*)(vector + linear_group * 32);
    const int4 activation_low = activation_vectors[0];
    const int4 activation_high = activation_vectors[1];
    const int acts[8] = {
        activation_low.x, activation_low.y,
        activation_low.z, activation_low.w,
        activation_high.x, activation_high.y,
        activation_high.z, activation_high.w};

    // Group g spans 16-value scale groups 2g and 2g+1, which are the two
    // nibbles of a single scale byte.
    const unsigned int scale_byte = base[66 + group];

    int dot_low = 0, dot_high = 0;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const unsigned int entry = entries[step];
        const unsigned long long pattern = kIq2xsGrid[entry & 511];
        const unsigned int sign_word =
            (unsigned int)kIq2xxsSigns[entry >> 9] * 0x01010101u;
        const int masks_first = __vcmpne4(sign_word & 0x08040201u, 0);
        const int masks_second = __vcmpne4(sign_word & 0x80402010u, 0);
        const int weights_first = __vsub4(
            (int)(unsigned int)pattern ^ masks_first, masks_first);
        const int weights_second = __vsub4(
            (int)(unsigned int)(pattern >> 32) ^ masks_second, masks_second);
        int dot = 0;
        dot = __dp4a(weights_first, acts[step * 2], dot);
        dot = __dp4a(weights_second, acts[step * 2 + 1], dot);
        if (step < 2) dot_low += dot; else dot_high += dot;
    }
    const float scale_low = 0.5f + (float)(scale_byte & 15u);
    const float scale_high = 0.5f + (float)((scale_byte >> 4) & 15u);
    return ((float)dot_low * scale_low + (float)dot_high * scale_high) * 0.25f
        * __half2float(*((const __half*)base))
        * __half2float(vector_scales[linear_group]);
}

FLYWEIGHT_Q8_MATVEC(iq2xs_q8_matvec_transposed_warp, iq2xs_q8_group, 74)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Batched twin of iq2xs_q8_group, for prefill. Same split as IQ2_S: the scales
// are held back because the two 16-value halves take different nibbles.
__device__ __forceinline__ void iq2xs_q8_decode(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high) {
    const int block = linear_group >> 3;
    const int group = linear_group & 7;
    const unsigned char* base = row_data + block * 74;
    unsigned short entries[4];
    memcpy(entries, base + 2 + group * 8, 8);
    const unsigned int scale_byte = base[66 + group];
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const unsigned int entry = entries[step];
        const unsigned long long pattern = kIq2xsGrid[entry & 511];
        const unsigned int sign_word =
            (unsigned int)kIq2xxsSigns[entry >> 9] * 0x01010101u;
        const int masks_first = __vcmpne4(sign_word & 0x08040201u, 0);
        const int masks_second = __vcmpne4(sign_word & 0x80402010u, 0);
        words[step * 2] = __vsub4(
            (int)(unsigned int)pattern ^ masks_first, masks_first);
        words[step * 2 + 1] = __vsub4(
            (int)(unsigned int)(pattern >> 32) ^ masks_second, masks_second);
    }
    const float block_scale = __half2float(*((const __half*)base)) * 0.25f;
    *scale_low = (0.5f + (float)(scale_byte & 15u)) * block_scale;
    *scale_high = (0.5f + (float)((scale_byte >> 4) & 15u)) * block_scale;
}

FLYWEIGHT_Q8_MATVEC_ROWS(iq2xs_q8_matvec_transposed_rows, iq2xs_q8_decode, 74)
FLYWEIGHT_Q8_MATMUL_TILED(iq2xs_q8_matmul_tiled, iq2xs_q8_decode, 74)

FLYWEIGHT_Q8_MMQ(iq2s_q8_mmq, iq2s_q8_decode, 82)
FLYWEIGHT_Q8_WMMA(iq2s_q8_mmq_wmma, iq2s_q8_decode, 82, false)
FLYWEIGHT_Q8_MMQ_N(iq2s_q8_mmq_n, iq2s_q8_decode, 82)
FLYWEIGHT_Q8_MMQ(iq2xs_q8_mmq, iq2xs_q8_decode, 74)
FLYWEIGHT_Q8_WMMA(iq2xs_q8_mmq_wmma, iq2xs_q8_decode, 74, false)
FLYWEIGHT_Q8_MMQ_N(iq2xs_q8_mmq_n, iq2xs_q8_decode, 74)
FLYWEIGHT_Q8_MMQ_ROUTED(iq2xs_q8_mmq_routed, iq2xs_q8_decode, 74, 8, 3)
FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(iq2xs_q8_mmq_routed_w, iq2xs_q8_decode, 74, 8, 3, FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
extern "C" __global__
void iq4xs_matvec_transposed(
    const unsigned char* packed, const float* vector, float* output,
    const int input_size, const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x)
        partial += iq4xs_value(packed, row * input_size + input) * vector[input];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

// Grouped routed-expert kernels for the IQ codebook formats, which had none:
// the host dispatch ended in a k-quant fallback, so an IQ expert reaching the
// GPU was decoded as Q5_K. Low-bit MoE checkpoints quantize routed experts this
// way even when their dense projections are k-quants, so without these the
// whole expert phase is pinned to the CPU.
//
// These decode an octet at a time rather than a value at a time. Every IQ
// format packs 256 values as 32 groups of eight that share one grid entry, one
// sign byte and one scale, so the per-value decoders redo the block header,
// the codebook lookup and the scale extraction eight times over. Amortizing
// that across the octet is the difference between these kernels being worth
// running on the GPU at all and merely matching the vectorized CPU path.
__device__ __forceinline__ void iq2xs_octet(
    const unsigned char* packed, int block, int octet, float* out
) {
    const unsigned char* base = packed + block * 74;
    const float d = __half2float(*((const __half*)base));
    const int group = octet >> 1;
    const int scale = (base[66 + (group >> 1)] >> (4 * (group & 1))) & 15;
    const float db = d * (0.5f + (float)scale) * 0.25f;
    unsigned short entry;
    memcpy(&entry, base + 2 + octet * 2, 2);
    const unsigned long long grid = kIq2xsGrid[entry & 511];
    const unsigned char signs = kIq2xxsSigns[entry >> 9];
    for (int k = 0; k < 8; ++k) {
        const float value = (float)((grid >> (8 * k)) & 0xffULL);
        out[k] = ((signs >> k) & 1) ? -db * value : db * value;
    }
}

__device__ __forceinline__ void iq3xxs_octet(
    const unsigned char* packed, int block, int octet, float* out
) {
    const unsigned char* base = packed + block * 98;
    const float d = __half2float(*((const __half*)base));
    const int group = octet >> 2;
    const int quad = octet & 3;
    unsigned int aux;
    memcpy(&aux, base + 2 + 64 + group * 4, 4);
    const float scale = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    const unsigned char* indices = base + 2 + group * 8 + quad * 2;
    const unsigned char signs = kIq2xxsSigns[(aux >> (7 * quad)) & 127];
    // The quad's eight magnitudes are two 4-byte grid entries end to end.
    const unsigned long long grid =
        (unsigned long long)kIq3xxsGrid[indices[0]] |
        ((unsigned long long)kIq3xxsGrid[indices[1]] << 32);
    for (int k = 0; k < 8; ++k) {
        const float value = (float)((grid >> (8 * k)) & 0xffULL);
        out[k] = ((signs >> k) & 1) ? -scale * value : scale * value;
    }
}

// IQ2_XXS: 66-byte super-blocks of 256; each octet is one grid pattern of
// unsigned magnitudes with a 7-bit sign selector, scaled by the group's
// 4-bit scale. The unsloth dynamic quants mix this into IQ1_S expert sets on
// their sensitive layers, so the grouped path has to speak it too.
__device__ __forceinline__ void iq2xxs_octet(
    const unsigned char* packed, int block, int octet, float* out
) {
    const unsigned char* base = packed + block * 66;
    const float d = __half2float(*((const __half*)base));
    const int group = octet >> 2;
    const int quad = octet & 3;
    unsigned int low, high;
    memcpy(&low, base + 2 + group * 8, 4);
    memcpy(&high, base + 2 + group * 8 + 4, 4);
    const float scale = d * (0.5f + (float)(high >> 28)) * 0.25f;
    const unsigned char signs = kIq2xxsSigns[(high >> (7 * quad)) & 127];
    const unsigned long long pattern = kIq2xxsGrid[(low >> (8 * quad)) & 255];
    for (int k = 0; k < 8; ++k) {
        const float value = scale *
            (float)((unsigned char)((pattern >> (8 * k)) & 0xffULL));
        out[k] = ((signs >> k) & 1) ? -value : value;
    }
}

// IQ4_NL: 18-byte blocks of 32 (d + 16 nibble bytes), no super-block. The
// grouped macro indexes octets in 256-element terms, so the 32-block and the
// nibble half are re-derived from the absolute octet here. Rows only need to
// be a multiple of 32 -- qwen4exp's 640-wide expert down rows included.
__device__ __forceinline__ void iq4nl_octet(
    const unsigned char* packed, int block, int octet, float* out
) {
    const int absolute_octet = block * 32 + octet;
    const unsigned char* base = packed + (absolute_octet >> 2) * 18;
    const float d = __half2float(*((const __half*)base));
    const int part = absolute_octet & 3;
    const unsigned char* quants = base + 2 + (part & 1) * 8;
    const int high = part >> 1;
    for (int k = 0; k < 8; ++k) {
        const unsigned char byte = quants[k];
        out[k] = d * (float)kIq4nlValues[high ? (byte >> 4) : (byte & 15)];
    }
}

// IQ4_NL by element, for the reconstruct-in-float rows matmul.
//
// 18 bytes per 32 values: an f16 scale then 16 nibble-packed codes indexing the
// non-uniform IQ4_NL levels. Flat block of 32 -- no super-block and no
// per-sub-block scale -- which is why this cannot reuse iq4xs_value, whose
// 136-byte layout carries a 6-bit scale per 32 inside a 256 super-block.
//
// The nibble order matches Q4_0, NOT IQ4_XS: byte j holds element j in its low
// nibble and element j+16 in its high nibble. (iq4nl_octet above walks the same
// bytes but indexes them by octet, which is a different traversal of the same
// layout -- deriving this from it gets the mapping wrong, as the IQ kernel
// contract catches immediately.)
__device__ __forceinline__ float iq4nl_value(
    const unsigned char* packed, int absolute
) {
    const int block = absolute / 32;
    const int element = absolute & 31;
    const unsigned char* base = packed + (long long)block * 18;
    const float d = __half2float(*((const __half*)base));
    const unsigned char byte = base[2 + (element & 15)];
    const int code = element < 16 ? (byte & 15) : (byte >> 4);
    return d * (float)kIq4nlValues[code];
}

// IQ1_S: 50-byte super-blocks of 256; each 32-value group carries a 3-bit odd
// scale and a signed +-0.125 delta, each octet is one 2048-entry grid entry
// indexed by 8 bits from qs and 3 from the group halfword.
__device__ __forceinline__ void iq1s_octet(
    const unsigned char* packed, int block, int octet, float* out
) {
    const unsigned char* base = packed + block * 50;
    const float d = __half2float(*((const __half*)base));
    const int group = octet >> 2;
    const int part = octet & 3;
    unsigned short qh;
    memcpy(&qh, base + 34 + group * 2, 2);
    const float scale = d * (float)(2 * ((qh >> 12) & 7) + 1);
    const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
    const unsigned int index =
        (unsigned int)base[2 + group * 4 + part] |
        (((unsigned int)(qh >> (3 * part)) & 7u) << 8);
    const unsigned long long entry = kIq1sGrid[index];
    for (int k = 0; k < 8; ++k) {
        out[k] = scale *
            ((float)(signed char)((entry >> (8 * k)) & 0xffULL) + delta);
    }
}

__device__ __forceinline__ void iq4xs_octet(
    const unsigned char* packed, int block, int octet, float* out
) {
    const unsigned char* base = packed + block * 136;
    unsigned short scales_high;
    memcpy(&scales_high, base + 2, 2);
    const float d = __half2float(*((const __half*)base));
    const int sub = octet >> 2;
    const int part = octet & 3;
    const int low = (base[4 + (sub >> 1)] >> (4 * (sub & 1))) & 15;
    const int scale = (low | (((scales_high >> (2 * sub)) & 3) << 4)) - 32;
    const float ds = d * (float)scale;
    // Low nibbles supply the sub-block's first sixteen values, high nibbles the
    // second sixteen, so the octet's nibble half follows from its index.
    const unsigned char* quants = base + 8 + sub * 16 + (part & 1) * 8;
    const int high = part >> 1;
    for (int k = 0; k < 8; ++k) {
        const unsigned char byte = quants[k];
        out[k] = ds * (float)kIq4nlValues[high ? (byte >> 4) : (byte & 15)];
    }
}

// IQ3_S: two 4-value grid entries per octet, and one sign byte covers exactly
// one octet (signs[group * 4 + quad] with group = octet / 4, quad = octet % 4
// collapses to signs[octet]). The 4-bit odd scale spans a 32-value group, so
// all eight values here share it.
__device__ __forceinline__ void iq3s_octet(
    const unsigned char* packed, int block, int octet, float* out
) {
    const unsigned char* base = packed + block * 110;
    const float d = __half2float(*((const __half*)base));
    const unsigned char* quants = base + 2;
    const unsigned char* high = base + 66;
    const unsigned char* signs = base + 74;
    const unsigned char* scales = base + 106;
    const int group = octet >> 2;
    const int scale = (scales[group >> 1] >> (4 * (group & 1))) & 15;
    const float db = d * (float)(1 + 2 * scale);
    const unsigned int sign_byte = signs[octet];
    for (int half = 0; half < 2; ++half) {
        const int index = octet * 2 + half;
        const int entry = quants[index] |
            (((high[index >> 3] >> (index & 7)) & 1) << 8);
        const unsigned int pattern = kIq3sGrid[entry];
        for (int k = 0; k < 4; ++k) {
            const float value = (float)((pattern >> (8 * k)) & 0xffu);
            const int lane = half * 4 + k;
            out[lane] = ((sign_byte >> lane) & 1) ? -db * value : db * value;
        }
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(// IQ2_S by octet: the same 82-byte layout iq2s_value walks -- d(2) qs[32]
// signs[32] qh[8] scales[8] -- one grid entry and one literal sign byte per
// octet, two extra index bits from qh, a nibble scale per 16 values.
__device__ __forceinline__ void iq2s_octet(
    const unsigned char* packed, int block, int octet, float* out
) {
    const unsigned char* base = packed + block * 82;
    const float d = __half2float(*((const __half*)base));
    const unsigned char* quants = base + 2;
    const unsigned char* signs = base + 34;
    const unsigned char* high = base + 66;
    const unsigned char* scales = base + 74;
    const int group = octet >> 1;
    const int scale = (scales[group >> 1] >> (4 * (group & 1))) & 15;
    const float db = d * (0.5f + (float)scale) * 0.25f;
    const int entry = quants[octet] |
        (((high[octet >> 2] >> (2 * (octet & 3))) & 3) << 8);
    const unsigned long long pattern = kIq2sGrid[entry];
    const unsigned int sign_byte = signs[octet];
    for (int k = 0; k < 8; ++k) {
        const float value = (float)((pattern >> (8 * k)) & 0xffULL);
        out[k] = ((sign_byte >> k) & 1) ? -db * value : db * value;
    }
}

// Q2_K by octet. Same 84-byte layout q2k_value walks, hoisting everything the
// eight elements share: an octet cannot straddle a half (128), a group (32) or
// a sub-block (16) because all three are multiples of 8, so only the quant byte
// index moves and the scale/min pair is read once.
__device__ __forceinline__ void q2k_octet(
    const unsigned char* packed, int block, int octet, float* out
) {
    const int within = octet * 8;
    const unsigned char* base = packed + block * 84;
    const float d = __half2float(*((const __half*)(base + 80)));
    const float dmin = __half2float(*((const __half*)(base + 82)));
    const int half = within >> 7;
    const int rest = within & 127;
    const int group = rest >> 5;
    const int lane = rest & 31;
    const int sub = lane >> 4;
    const unsigned char* quants =
        base + 16 + half * 32 + sub * 16 + (lane & 15);
    const unsigned char scale_byte = base[half * 8 + group * 2 + sub];
    const float scale = d * (float)(scale_byte & 15);
    const float offset = dmin * (float)(scale_byte >> 4);
    const int shift = 2 * group;
    for (int k = 0; k < 8; ++k)
        out[k] = scale * (float)((quants[k] >> shift) & 3) - offset;
}

// Q4_0 by octet: iq4nl_octet's traversal -- same 18-byte flat block of 32 and
// the same nibble order -- over the linear (code - 8) levels instead of the
// IQ4_NL codebook. `block` arrives as the caller's 256-element unit, so the
// absolute octet is recomputed rather than assumed.
__device__ __forceinline__ void q40_octet(
    const unsigned char* packed, int block, int octet, float* out
) {
    const int absolute_octet = block * 32 + octet;
    const unsigned char* base = packed + (absolute_octet >> 2) * 18;
    const float d = __half2float(*((const __half*)base));
    const int part = absolute_octet & 3;
    const unsigned char* quants = base + 2 + (part & 1) * 8;
    const int high = part >> 1;
    for (int k = 0; k < 8; ++k) {
        const unsigned char byte = quants[k];
        out[k] = d * (float)((high ? (byte >> 4) : (byte & 15)) - 8);
    }
}

// Q2_0 (ggml type 42): 18-byte flat blocks of 64 -- an f16 scale then 16
// bytes of two-bit codes, element j at bits 2*(j%4) of byte j/4, code q
// meaning (q-1)*d. An octet is two consecutive bytes. Indexed in 256-element
// terms like iq4nl_octet, so the 64-block is re-derived from the absolute
// octet; rows need only be a multiple of 64 (qwen4exp's 640-wide down rows).
__device__ __forceinline__ void q20_octet(
    const unsigned char* packed, int block, int octet, float* out
) {
    const int absolute_octet = block * 32 + octet;
    const unsigned char* base = packed + (absolute_octet >> 3) * 18;
    const float d = __half2float(*((const __half*)base));
    const unsigned char* codes = base + 2 + (absolute_octet & 7) * 2;
    for (int k = 0; k < 8; ++k)
        out[k] = d * (float)(((codes[k >> 2] >> (2 * (k & 3))) & 3) - 1);
}

// Q2_0 by element, for the reconstruct-in-float rows matmul.
__device__ __forceinline__ float q20_value(
    const unsigned char* packed, long long absolute
) {
    const unsigned char* base = packed + (absolute >> 6) * 18;
    const int within = (int)(absolute & 63);
    const float d = __half2float(*((const __half*)base));
    return d * (float)(((base[2 + (within >> 2)] >> (2 * (within & 3))) & 3) - 1);
}

extern "C" __global__
void f32_grouped_swiglu(
    const unsigned long long* gate_ptrs, const unsigned long long* up_ptrs,
    const float* vector, float* activated,
    const int input_size, const int output_size, const int experts
) {
    const int row = blockIdx.x;
    const int expert = blockIdx.y;
    if (row >= output_size || expert >= experts) return;
    const float* gate_row = ((const float*)gate_ptrs[expert]) + (long long)row * input_size;
    const float* up_row = ((const float*)up_ptrs[expert]) + (long long)row * input_size;
    float gate = 0.0f, up = 0.0f;
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        const float v = vector[i];
        gate += gate_row[i] * v;
        up += up_row[i] * v;
    }
    gate = block_reduce_sum(gate);
    up = block_reduce_sum(up);
    if (threadIdx.x == 0)
        activated[expert * output_size + row] =
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}

extern "C" __global__
void f32_grouped_swiglu_rows(
    const unsigned long long* gate_ptrs, const unsigned long long* up_ptrs,
    const int* counts, const float* vectors, float* activated,
    const int input_size, const int output_size, const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int rank = route - token * top_k;
    if (row >= output_size || token >= rows || rank >= counts[token]) return;
    const float* gate_row = ((const float*)gate_ptrs[route]) + (long long)row * input_size;
    const float* up_row = ((const float*)up_ptrs[route]) + (long long)row * input_size;
    const float* vector = vectors + token * input_size;
    float gate = 0.0f, up = 0.0f;
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        const float v = vector[i];
        gate += gate_row[i] * v;
        up += up_row[i] * v;
    }
    gate = block_reduce_sum(gate);
    up = block_reduce_sum(up);
    if (threadIdx.x == 0)
        activated[route * output_size + row] =
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}

extern "C" __global__
void f32_grouped_relu2(
    const unsigned long long* up_ptrs,
    const float* vector, float* activated,
    const int input_size, const int output_size, const int experts
) {
    const int row = blockIdx.x;
    const int expert = blockIdx.y;
    if (row >= output_size || expert >= experts) return;
    const float* up_row = ((const float*)up_ptrs[expert]) + (long long)row * input_size;
    float up = 0.0f;
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        up += up_row[i] * vector[i];
    }
    up = block_reduce_sum(up);
    if (threadIdx.x == 0) {
        const float val = fmaxf(0.0f, up);
        activated[expert * output_size + row] = val * val;
    }
}

extern "C" __global__
void f32_grouped_relu2_rows(
    const unsigned long long* up_ptrs,
    const int* counts, const float* vectors, float* activated,
    const int input_size, const int output_size, const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int rank = route - token * top_k;
    if (row >= output_size || token >= rows || rank >= counts[token]) return;
    const float* up_row = ((const float*)up_ptrs[route]) + (long long)row * input_size;
    const float* vector = vectors + token * input_size;
    float up = 0.0f;
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        up += up_row[i] * vector[i];
    }
    up = block_reduce_sum(up);
    if (threadIdx.x == 0) {
        const float val = fmaxf(0.0f, up);
        activated[route * output_size + row] = val * val;
    }
}

extern "C" __global__
void f32_grouped_accumulate(
    const unsigned long long* down_ptrs, const float* activated,
    float* output, const float* weights,
    const int input_size, const int output_size, const int experts
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int expert = 0; expert < experts; ++expert) {
        const float weight = weights[expert];
        if (weight == 0.0f) continue;
        const float* down_row = ((const float*)down_ptrs[expert]) + (long long)row * input_size;
        const float* act = activated + expert * input_size;
        for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
            partial += weight * down_row[i] * act[i];
        }
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] += partial;
}

extern "C" __global__
void f32_grouped_accumulate_rows(
    const unsigned long long* down_ptrs, const float* activated,
    float* output, const float* weights, const int* counts,
    const int input_size, const int output_size, const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int token = blockIdx.y;
    if (row >= output_size || token >= rows) return;
    const int base = token * top_k;
    const int count = counts[token];
    float partial = 0.0f;
    for (int rank = 0; rank < count; ++rank) {
        const int route = base + rank;
        const float weight = weights[route];
        if (weight == 0.0f) continue;
        const float* down_row = ((const float*)down_ptrs[route]) + (long long)row * input_size;
        const float* act = activated + route * input_size;
        for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
            partial += weight * down_row[i] * act[i];
        }
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[token * output_size + row] += partial;
}

#define FLYWEIGHT_GROUPED_EXPERTS(prefix, octet_at)                                    \
extern "C" __global__                                                           \
void prefix##_grouped_swiglu(                                                   \
    const unsigned long long* gate_ptrs, const unsigned long long* up_ptrs,     \
    const float* vector, float* activated,                                      \
    const int input_size, const int output_size, const int experts             \
) {                                                                             \
    const int row = blockIdx.x;                                                 \
    const int expert = blockIdx.y;                                              \
    if (row >= output_size || expert >= experts) return;                        \
    const unsigned char* gate_packed = (const unsigned char*)gate_ptrs[expert]; \
    const unsigned char* up_packed = (const unsigned char*)up_ptrs[expert];     \
    const int octets = input_size >> 3;                                         \
    const long long row_base = (long long)row * input_size;                     \
    float gate = 0.0f, up = 0.0f, g[8], u[8];                                   \
    for (int octet = threadIdx.x; octet < octets; octet += blockDim.x) {        \
        const long long absolute = row_base + (long long)octet * 8;             \
        const int block = (int)(absolute >> 8);                                 \
        const int within = (int)((absolute & 255) >> 3);                        \
        octet_at(gate_packed, block, within, g);                                \
        octet_at(up_packed, block, within, u);                                  \
        const float* values = vector + octet * 8;                               \
        for (int k = 0; k < 8; ++k) {                                           \
            gate += g[k] * values[k];                                           \
            up += u[k] * values[k];                                             \
        }                                                                       \
    }                                                                           \
    gate = block_reduce_sum(gate);                                              \
    up = block_reduce_sum(up);                                                  \
    if (threadIdx.x == 0)                                                       \
        activated[expert * output_size + row] =                                 \
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;    \
}                                                                               \
extern "C" __global__                                                           \
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(void prefix##_grouped_swiglu_rows(                                              \
    const unsigned long long* gate_ptrs, const unsigned long long* up_ptrs,     \
    const int* counts, const float* vectors, float* activated,                  \
    const int input_size, const int output_size, const int top_k,               \
    const int rows                                                              \
) {                                                                             \
    const int row = blockIdx.x;                                                 \
    const int route = blockIdx.y;                                               \
    const int token = route / top_k;                                            \
    const int rank = route - token * top_k;                                     \
    if (row >= output_size || token >= rows || rank >= counts[token]) return;   \
    const unsigned char* gate_packed = (const unsigned char*)gate_ptrs[route];  \
    const unsigned char* up_packed = (const unsigned char*)up_ptrs[route];      \
    const float* vector = vectors + token * input_size;                         \
    const int octets = input_size >> 3;                                         \
    const long long row_base = (long long)row * input_size;                     \
    float gate = 0.0f, up = 0.0f, g[8], u[8];                                   \
    for (int octet = threadIdx.x; octet < octets; octet += blockDim.x) {        \
        const long long absolute = row_base + (long long)octet * 8;             \
        const int block = (int)(absolute >> 8);                                 \
        const int within = (int)((absolute & 255) >> 3);                        \
        octet_at(gate_packed, block, within, g);                                \
        octet_at(up_packed, block, within, u);                                  \
        const float* values = vector + octet * 8;                               \
        for (int k = 0; k < 8; ++k) {                                           \
            gate += g[k] * values[k];                                           \
            up += u[k] * values[k];                                             \
        }                                                                       \
    }                                                                           \
    gate = block_reduce_sum(gate);                                              \
    up = block_reduce_sum(up);                                                  \
    if (threadIdx.x == 0)                                                       \
        activated[route * output_size + row] =                                  \
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;    \
}                                                                               \
extern "C" __global__                                                           \
void prefix##_grouped_relu2(                                                    \
    const unsigned long long* up_ptrs,                                          \
    const float* vector, float* activated,                                      \
    const int input_size, const int output_size, const int experts              \
) {                                                                             \
    const int row = blockIdx.x;                                                 \
    const int expert = blockIdx.y;                                              \
    if (row >= output_size || expert >= experts) return;                        \
    const unsigned char* up_packed = (const unsigned char*)up_ptrs[expert];     \
    const int octets = input_size >> 3;                                         \
    const long long row_base = (long long)row * input_size;                     \
    float up = 0.0f, u[8];                                                      \
    for (int octet = threadIdx.x; octet < octets; octet += blockDim.x) {        \
        const long long absolute = row_base + (long long)octet * 8;             \
        const int block = (int)(absolute >> 8);                                 \
        const int within = (int)((absolute & 255) >> 3);                        \
        octet_at(up_packed, block, within, u);                                  \
        const float* values = vector + octet * 8;                               \
        for (int k = 0; k < 8; ++k) up += u[k] * values[k];                     \
    }                                                                           \
    up = block_reduce_sum(up);                                                  \
    if (threadIdx.x == 0) {                                                     \
        const float val = fmaxf(0.0f, up);                                      \
        activated[expert * output_size + row] = val * val;                      \
    }                                                                           \
}                                                                               \
extern "C" __global__                                                           \
void prefix##_grouped_relu2_rows(                                               \
    const unsigned long long* up_ptrs,                                          \
    const int* counts, const float* vectors, float* activated,                  \
    const int input_size, const int output_size, const int top_k,               \
    const int rows                                                              \
) {                                                                             \
    const int row = blockIdx.x;                                                 \
    const int route = blockIdx.y;                                               \
    const int token = route / top_k;                                            \
    const int rank = route - token * top_k;                                     \
    if (row >= output_size || token >= rows || rank >= counts[token]) return;   \
    const unsigned char* up_packed = (const unsigned char*)up_ptrs[route];      \
    const float* vector = vectors + token * input_size;                         \
    const int octets = input_size >> 3;                                         \
    const long long row_base = (long long)row * input_size;                     \
    float up = 0.0f, u[8];                                                      \
    for (int octet = threadIdx.x; octet < octets; octet += blockDim.x) {        \
        const long long absolute = row_base + (long long)octet * 8;             \
        const int block = (int)(absolute >> 8);                                 \
        const int within = (int)((absolute & 255) >> 3);                        \
        octet_at(up_packed, block, within, u);                                  \
        const float* values = vector + octet * 8;                               \
        for (int k = 0; k < 8; ++k) up += u[k] * values[k];                     \
    }                                                                           \
    up = block_reduce_sum(up);                                                  \
    if (threadIdx.x == 0) {                                                     \
        const float val = fmaxf(0.0f, up);                                      \
        activated[route * output_size + row] = val * val;                       \
    }                                                                           \
}                                                                               \
extern "C" __global__                                                           \
void prefix##_grouped_accumulate(                                               \
    const unsigned long long* down_ptrs, const float* activated,                \
    float* output, const float* weights,                                        \
    const int input_size, const int output_size, const int experts             \
) {                                                                             \
    const int row = blockIdx.x;                                                 \
    if (row >= output_size) return;                                             \
    const int octets = input_size >> 3;                                         \
    const long long row_base = (long long)row * input_size;                     \
    float partial = 0.0f, w[8];                                                 \
    for (int octet = threadIdx.x; octet < octets; octet += blockDim.x) {        \
        const long long absolute = row_base + (long long)octet * 8;             \
        const int block = (int)(absolute >> 8);                                 \
        const int within = (int)((absolute & 255) >> 3);                        \
        for (int expert = 0; expert < experts; ++expert) {                      \
            octet_at((const unsigned char*)down_ptrs[expert], block, within, w);\
            const float weight = weights[expert];                               \
            const float* values = activated + expert * input_size + octet * 8;  \
            for (int k = 0; k < 8; ++k) partial += weight * w[k] * values[k];   \
        }                                                                       \
    }                                                                           \
    partial = block_reduce_sum(partial);                                        \
    if (threadIdx.x == 0) output[row] += partial;                               \
}                                                                               \
extern "C" __global__                                                           \
void prefix##_grouped_accumulate_rows(                                          \
    const unsigned long long* down_ptrs, const float* activated,                \
    float* output, const float* weights, const int* counts,                     \
    const int input_size, const int output_size, const int top_k,               \
    const int rows                                                              \
) {                                                                             \
    const int row = blockIdx.x;                                                 \
    const int token = blockIdx.y;                                               \
    if (row >= output_size || token >= rows) return;                            \
    const int base = token * top_k;                                             \
    const int count = counts[token];                                            \
    const int octets = input_size >> 3;                                         \
    const long long row_base = (long long)row * input_size;                     \
    float partial = 0.0f, w[8];                                                 \
    for (int octet = threadIdx.x; octet < octets; octet += blockDim.x) {        \
        const long long absolute = row_base + (long long)octet * 8;             \
        const int block = (int)(absolute >> 8);                                 \
        const int within = (int)((absolute & 255) >> 3);                        \
        for (int rank = 0; rank < count; ++rank) {                              \
            const int route = base + rank;                                      \
            octet_at((const unsigned char*)down_ptrs[route], block, within, w); \
            const float weight = weights[route];                                \
            const float* values = activated + route * input_size + octet * 8;   \
            for (int k = 0; k < 8; ++k) partial += weight * w[k] * values[k];   \
        }                                                                       \
    }                                                                           \
    partial = block_reduce_sum(partial);                                        \
    if (threadIdx.x == 0) output[token * output_size + row] += partial;         \
}

FLYWEIGHT_GROUPED_EXPERTS(iq2xs, iq2xs_octet)
FLYWEIGHT_GROUPED_EXPERTS(iq3xxs, iq3xxs_octet)
FLYWEIGHT_GROUPED_EXPERTS(iq3s, iq3s_octet)
FLYWEIGHT_GROUPED_EXPERTS(iq4xs, iq4xs_octet)
FLYWEIGHT_GROUPED_EXPERTS(iq1s, iq1s_octet)
FLYWEIGHT_GROUPED_EXPERTS(iq4nl, iq4nl_octet)
FLYWEIGHT_GROUPED_EXPERTS(iq2xxs, iq2xxs_octet)
// The K-quant/flat pair a Q2_K MoE checkpoint needs: Q2_K gate/up, Q4_0 down.
FLYWEIGHT_GROUPED_EXPERTS(q2k, q2k_octet)
FLYWEIGHT_GROUPED_EXPERTS(q40, q40_octet)
// GSQ-RCO qwen4exp: IQ2_S and IQ1_M gate/up stacks, Q2_0 down stacks.
// IQ1_M's octet is qwen_iq1m_value over eight lanes. The macro's octet index
// is (absolute & 255) >> 3, which is the 32-value sub-block times four plus
// the group of eight inside it.
__device__ __forceinline__ void iq1m_octet(
    const unsigned char* packed, int block, int octet, float* out
) {
    const unsigned char* base = packed + block * 56;
    unsigned short sc[4];
    memcpy(sc, base + 48, 8);
    const int ib = octet >> 2;
    const int group = octet & 3;
    const unsigned char qh = base[32 + ib * 2 + group / 2];
    const unsigned int index = (unsigned int)base[ib * 4 + group] |
        (((unsigned int)qh << ((group & 1) ? 4 : 8)) & 0x700u);
    const float delta = (qh & ((group & 1) ? 0x80 : 0x08)) ? -0.125f : 0.125f;
    const int shift = 6 * (ib & 1) + (group < 2 ? 0 : 3);
    const float scale =
        iq1m_scale(base) * (float)(2 * ((sc[ib / 2] >> shift) & 7) + 1);
    const unsigned long long entry = kIq1sGrid[index];
    for (int k = 0; k < 8; ++k)
        out[k] = scale *
            ((float)(signed char)((entry >> (8 * k)) & 0xffULL) + delta);
}

FLYWEIGHT_GROUPED_EXPERTS(iq2s, iq2s_octet)
FLYWEIGHT_GROUPED_EXPERTS(iq1m, iq1m_octet)
FLYWEIGHT_GROUPED_EXPERTS(q20, q20_octet)

#undef FLYWEIGHT_GROUPED_EXPERTS
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Fused block-major MoE, the shape neither existing path has.
//
// The grouped kernels above are route-major: one CUDA block per (output row,
// route), so an expert's weight row is re-decoded once per routed token. The
// streaming path avoids that by staging an expert and running a GEMM per expert
// -- ~8 launches each, 153,440 for a 784-token prompt at 5 CUDA blocks apiece,
// which cannot fill the device.
//
// This is route-major over BLOCKS instead: routes arrive grouped by expert and
// padded to kMoeBlock (flyweight_v2_moe_align.hpp), so one CUDA block covers one
// output row for up to kMoeBlock tokens that share an expert. The weight row is
// decoded once and dotted against all of them, and the whole layer is ONE launch
// of ~1495*output_size blocks rather than thousands of 5-block launches.
//
// Block size is 8 by measurement, not taste: at this model's ~20 routes per
// expert, padding waste is 14.4% at 8 and 69% at 64, which is why the existing
// 64/128-token MMQ tiles are the wrong instrument here.
// MUST match flyweight::v2::moe::kBlockSize in flyweight_v2_moe_align.hpp.
#define FLYWEIGHT_MOE_BLOCK 8
#define FLYWEIGHT_IQ_BLOCK_SWIGLU(prefix, octet_at)                               \
extern "C" __global__ void prefix##_block_swiglu(                               \
    const unsigned long long* gate_ptrs, const unsigned long long* up_ptrs,     \
    const int* block_experts, const int* sorted_routes,                         \
    const float* vectors, float* activated,                                     \
    const int input_size, const int output_size,                                \
    const int top_k, const int blocks                                           \
) {                                                                             \
    const int row = blockIdx.x;                                                 \
    const int block = blockIdx.y;                                               \
    if (row >= output_size || block >= blocks) return;                          \
    const int slot_base = block * FLYWEIGHT_MOE_BLOCK;                            \
    const int slot = block_experts[block];                                      \
    const unsigned char* gate_packed = (const unsigned char*)gate_ptrs[slot];   \
    const unsigned char* up_packed = (const unsigned char*)up_ptrs[slot];       \
    const int octets = input_size >> 3;                                         \
    const long long row_base = (long long)row * input_size;                     \
    float gate[FLYWEIGHT_MOE_BLOCK], up[FLYWEIGHT_MOE_BLOCK], g[8], u[8];           \
    for (int s = 0; s < FLYWEIGHT_MOE_BLOCK; ++s) { gate[s] = 0.0f; up[s] = 0.0f; }\
    for (int octet = threadIdx.x; octet < octets; octet += blockDim.x) {        \
        const long long absolute = row_base + (long long)octet * 8;             \
        const int qblock = (int)(absolute >> 8);                                \
        const int within = (int)((absolute & 255) >> 3);                        \
        octet_at(gate_packed, qblock, within, g);                               \
        octet_at(up_packed, qblock, within, u);                                 \
        for (int s = 0; s < FLYWEIGHT_MOE_BLOCK; ++s) {                           \
            const int route = sorted_routes[slot_base + s];                     \
            if (route < 0) continue;                                            \
            const float* values =                                               \
                vectors + (long long)(route / top_k) * input_size + octet * 8;  \
            float ga = 0.0f, ua = 0.0f;                                         \
            for (int k = 0; k < 8; ++k) {                                       \
                ga += g[k] * values[k];                                         \
                ua += u[k] * values[k];                                         \
            }                                                                   \
            gate[s] += ga; up[s] += ua;                                         \
        }                                                                       \
    }                                                                           \
    for (int s = 0; s < FLYWEIGHT_MOE_BLOCK; ++s) {                               \
        const float gs = block_reduce_sum(gate[s]);                             \
        const float us = block_reduce_sum(up[s]);                               \
        const int route = sorted_routes[slot_base + s];                         \
        if (threadIdx.x == 0 && route >= 0)                                     \
            activated[(long long)(slot_base + s) * output_size + row] =         \
                (gs / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gs))))) * us;    \
    }                                                                           \
}
FLYWEIGHT_IQ_BLOCK_SWIGLU(iq1s, iq1s_octet)
FLYWEIGHT_IQ_BLOCK_SWIGLU(iq4nl, iq4nl_octet)
FLYWEIGHT_IQ_BLOCK_SWIGLU(iq2xxs, iq2xxs_octet)
#undef FLYWEIGHT_IQ_BLOCK_SWIGLU
// The down twin. Block-major like the swiglu above, but it CANNOT accumulate
// straight into the token's output row: several blocks (different experts) feed
// the same token, and this corpus has no atomicAdd -- nothing here uses one, and
// the CPU-emulation generator does not model it. So each slot writes its own
// weighted row and a scatter folds them into tokens afterwards, which is what the
// streaming path already does with qwen_scatter_add_rows.
//
// Padded slots write 0.0 rather than being skipped, so a scatter may process them
// unconditionally (adding zero) instead of needing a branch or a sentinel index.
#define FLYWEIGHT_IQ_BLOCK_ACCUMULATE(prefix, octet_at)                           \
extern "C" __global__ void prefix##_block_accumulate(                           \
    const unsigned long long* down_ptrs, const int* block_experts,              \
    const int* sorted_routes, const float* activated, float* down_out,          \
    const float* weights, const int input_size, const int output_size,          \
    const int blocks                                                            \
) {                                                                             \
    const int row = blockIdx.x;                                                 \
    const int block = blockIdx.y;                                               \
    if (row >= output_size || block >= blocks) return;                          \
    const int slot_base = block * FLYWEIGHT_MOE_BLOCK;                            \
    const unsigned char* down_packed =                                          \
        (const unsigned char*)down_ptrs[block_experts[block]];                  \
    const int octets = input_size >> 3;                                         \
    const long long row_base = (long long)row * input_size;                     \
    float partial[FLYWEIGHT_MOE_BLOCK], w[8];                                     \
    for (int s = 0; s < FLYWEIGHT_MOE_BLOCK; ++s) partial[s] = 0.0f;              \
    for (int octet = threadIdx.x; octet < octets; octet += blockDim.x) {        \
        const long long absolute = row_base + (long long)octet * 8;             \
        const int qblock = (int)(absolute >> 8);                                \
        const int within = (int)((absolute & 255) >> 3);                        \
        octet_at(down_packed, qblock, within, w);                               \
        for (int s = 0; s < FLYWEIGHT_MOE_BLOCK; ++s) {                           \
            if (sorted_routes[slot_base + s] < 0) continue;                     \
            const float* values =                                               \
                activated + (long long)(slot_base + s) * input_size + octet * 8;\
            float a = 0.0f;                                                     \
            for (int k = 0; k < 8; ++k) a += w[k] * values[k];                  \
            partial[s] += a;                                                    \
        }                                                                       \
    }                                                                           \
    for (int s = 0; s < FLYWEIGHT_MOE_BLOCK; ++s) {                               \
        const float total = block_reduce_sum(partial[s]);                       \
        const int route = sorted_routes[slot_base + s];                         \
        if (threadIdx.x == 0)                                                   \
            down_out[(long long)(slot_base + s) * output_size + row] =          \
                route >= 0 ? total * weights[route] : 0.0f;                     \
    }                                                                           \
}
FLYWEIGHT_IQ_BLOCK_ACCUMULATE(iq1s, iq1s_octet)
FLYWEIGHT_IQ_BLOCK_ACCUMULATE(iq4nl, iq4nl_octet)
FLYWEIGHT_IQ_BLOCK_ACCUMULATE(iq2xxs, iq2xxs_octet)
#undef FLYWEIGHT_IQ_BLOCK_ACCUMULATE



__device__ __forceinline__ float q2k_value(
    const unsigned char* packed, int absolute
) {
    // Q2_K: 84 bytes per 256 values -> scales[16] qs[64] d(2) dmin(2). Each
    // scales byte packs a 4-bit scale (low nibble) and a 4-bit min (high
    // nibble) for one 16-element group. The 256 values are two 128-element
    // halves; within a half the 2-bit quants for group j sit at bit offset
    // 2*j of that half's 32 qs bytes.
    const int block = absolute / 256;
    const int within = absolute & 255;
    const unsigned char* base = packed + block * 84;
    const float d = __half2float(*((const __half*)(base + 80)));
    const float dmin = __half2float(*((const __half*)(base + 82)));
    const int half = within / 128;
    const int rest = within & 127;
    const int group = rest / 32;
    const int lane = rest & 31;
    const int sub = lane / 16;
    const int element = lane & 15;
    const int quant = (base[16 + half * 32 + sub * 16 + element] >> (2 * group)) & 3;
    const unsigned char scale_byte = base[half * 8 + group * 2 + sub];
    return d * (float)(scale_byte & 15) * (float)quant
        - dmin * (float)(scale_byte >> 4);
}

// The sixteen 6-bit Q3_K scales are packed into 12 bytes: the low and high
// nibbles of bytes 0..7 carry each scale's low 4 bits, and bytes 8..11 supply
// the top 2 bits.
__device__ __forceinline__ int q3k_scale(
    const unsigned char* scales, int index
) {
    const int group = index / 4;
    const int byte = index & 3;
    const int packed_low = scales[(group & 1) ? 4 + byte : byte];
    const int nibble = (group < 2) ? (packed_low & 15) : (packed_low >> 4);
    return nibble | (((scales[8 + byte] >> (2 * group)) & 3) << 4);
}

__device__ __forceinline__ float q3k_value(
    const unsigned char* packed, int absolute
) {
    // Q3_K: 110 bytes per 256 values -> hmask[32] qs[64] scales[12] d(2). The
    // quant is a 2-bit low part from qs plus an inverted high bit from hmask
    // (a set mask bit means "do not subtract 4"), giving a signed 3-bit value.
    const int block = absolute / 256;
    const int within = absolute & 255;
    const unsigned char* base = packed + block * 110;
    const float d = __half2float(*((const __half*)(base + 108)));
    const int half = within / 128;
    const int rest = within & 127;
    const int group = rest / 32;
    const int lane = rest & 31;
    const int sub = lane / 16;
    const int element = lane & 15;
    const int low = (base[32 + half * 32 + sub * 16 + element] >> (2 * group)) & 3;
    const int high = (base[lane] & (1 << (half * 4 + group))) ? 0 : 4;
    const int scale = q3k_scale(base + 96, half * 8 + group * 2 + sub);
    return d * (float)(scale - 32) * (float)(low - high);
}


extern "C" __global__
void q2k_matvec_transposed(
    const unsigned char* packed,
    const float* vector,
    float* output,
    const int input_size,
    const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x)
        partial += q2k_value(packed, row * input_size + input) * vector[input];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

extern "C" __global__
void q3k_matvec_transposed(
    const unsigned char* packed,
    const float* vector,
    float* output,
    const int input_size,
    const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x)
        partial += q3k_value(packed, row * input_size + input) * vector[input];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

__device__ __forceinline__ float q4k_value(
    const unsigned char* packed, int absolute
) {
    // Q4_K: like Q5_K but with no 5th-bit (qh) array, so qs starts at +16 and
    // the quant is a plain 4-bit nibble. Shares Q5_K's 6-bit scale/min packing.
    const int block = absolute / 256;
    const int within = absolute & 255;
    const unsigned char* base = packed + block * 144;
    const float d = __half2float(*((const __half*)(base)));
    const float dmin = __half2float(*((const __half*)(base + 2)));
    const unsigned char* scales = base + 4;
    const int group = within / 64;
    const int offset = within & 63;
    const int sub = offset / 32;
    const int qindex = group * 32 + (offset & 31);
    const unsigned char low = base[16 + qindex];
    const int quant = (offset < 32) ? (low & 15) : (low >> 4);
    int scale, minimum;
    q5k_scale_min(scales, group * 2 + sub, &scale, &minimum);
    return d * (float)scale * (float)quant - dmin * (float)minimum;
}

// Q2_K against a Q8-blocked activation. A 32-value Q8 block spans two of
// Q2_K's 16-element scale groups, so each block carries two (scale, min)
// pairs and the affine reconstruction splits into two halves of four DP4A
// pairs. Both halves read the same 2-bit field of the same 32 qs bytes.
__device__ __forceinline__ float q2k_q8_group(
    const unsigned char* row_data,
    const signed char* vector,
    const __half* vector_scales,
    const int linear_group
) {
    float partial = 0.0f;

        const int block = linear_group >> 3;
        const int sub_block = linear_group & 7;
        const int half = sub_block >> 2;
        const int group = sub_block & 3;
        const unsigned char* base = row_data + block * 84;
        const unsigned char* quants = base + 16 + half * 32;
        const int shift = 2 * group;
        const signed char* activations = vector + linear_group * 32;

        // An 84-byte super-block leaves qs only 4-byte aligned, so the weights
        // stay on 32-bit loads; the activation block is 32-byte aligned and
        // moves to int4, cutting the per-group load count from 16 to 10.
        const int4* activation_vectors = (const int4*)activations;
        int dot[2] = {0, 0}, total[2] = {0, 0};
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int4 activation_quads = activation_vectors[part];
            const int acts[4] = {activation_quads.x, activation_quads.y,
                                 activation_quads.z, activation_quads.w};
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                unsigned int word;
                memcpy(&word, quants + (part * 4 + step) * 4, 4);
                const int weights = (int)((word >> shift) & 0x03030303u);
                dot[part] = __dp4a(weights, acts[step], dot[part]);
                total[part] = __dp4a(0x01010101, acts[step], total[part]);
            }
        }
        const float d = __half2float(*((const __half*)(base + 80)));
        const float dmin = __half2float(*((const __half*)(base + 82)));
        const unsigned char* scale_bytes = base + half * 8 + group * 2;
        float sum = 0.0f;
        #pragma unroll
        for (int index = 0; index < 2; ++index) {
            const unsigned char scale_byte = scale_bytes[index];
            sum += d * (float)(scale_byte & 15) * (float)dot[index]
                 - dmin * (float)(scale_byte >> 4) * (float)total[index];
        }
        partial += __half2float(vector_scales[linear_group]) * sum;
    return partial;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(FLYWEIGHT_Q8_MATVEC(q2k_q8_matvec_transposed_warp, q2k_q8_group, 84)
FLYWEIGHT_Q8_LM_HEAD(q2k_q8_lm_head_argmax_warp, q2k_q8_group, 84)

// q2k_q8_group with the dot lifted out. Unlike Q4_K and Q5_K the sub-block is
// 16 values, so a group spans two of them and the halves carry different
// scales and minima -- which is what the low/high split in the decode contract
// is for.
__device__ __forceinline__ void q2k_q8_decode(
    const unsigned char* row_data, const int linear_group, int* words,
    float* scale_low, float* scale_high,
    float* offset_low, float* offset_high) {
    const int block = linear_group >> 3;
    const int sub_block = linear_group & 7;
    const int half = sub_block >> 2;
    const int group = sub_block & 3;
    const unsigned char* base = row_data + block * 84;
    const unsigned char* quants = base + 16 + half * 32;
    const int shift = 2 * group;
    #pragma unroll
    for (int quad = 0; quad < 8; ++quad) {
        unsigned int word;
        memcpy(&word, quants + quad * 4, 4);
        words[quad] = (int)((word >> shift) & 0x03030303u);
    }
    const float d = __half2float(*((const __half*)(base + 80)));
    const float dmin = __half2float(*((const __half*)(base + 82)));
    const unsigned char* scale_bytes = base + half * 8 + group * 2;
    *scale_low = d * (float)(scale_bytes[0] & 15);
    *offset_low = dmin * (float)(scale_bytes[0] >> 4);
    *scale_high = d * (float)(scale_bytes[1] & 15);
    *offset_high = dmin * (float)(scale_bytes[1] >> 4);
}

FLYWEIGHT_Q8_MATVEC_ROWS_MIN(q2k_q8_matvec_transposed_rows, q2k_q8_decode, 84)
FLYWEIGHT_Q8_LM_HEAD_ROWS_MIN(q2k_q8_lm_head_argmax_warp, q2k_q8_decode, 84)
FLYWEIGHT_Q8_MMQ_MIN(q2k_q8_mmq, q2k_q8_decode, 84)
FLYWEIGHT_Q8_WMMA_MIN(q2k_q8_mmq_wmma, q2k_q8_decode, 84, false)
FLYWEIGHT_Q8_MMQ_MIN_ROUTED(q2k_q8_mmq_routed, q2k_q8_decode, 84)
FLYWEIGHT_Q8_MMQ_MIN_ROUTED_WIDE(q2k_q8_mmq_routed_w, q2k_q8_decode, 84)


// Q3_K against a Q8-blocked activation. The signed 3-bit weight is a 2-bit low
// part minus 4 unless the hmask bit is set, so a whole quad reconstructs with
// byte-wise SIMD -- low + 4*mask_bit - 4 -- and feeds DP4A directly. Q3_K has
// no min term, so only the weight dot is needed. Like Q2_K a 32-value Q8 block
// straddles two 16-element scale groups.
__device__ __forceinline__ float q3k_q8_group(
    const unsigned char* row_data,
    const signed char* vector,
    const __half* vector_scales,
    const int linear_group
) {
    float partial = 0.0f;

        const int block = linear_group >> 3;
        const int sub_block = linear_group & 7;
        const int half = sub_block >> 2;
        const int group = sub_block & 3;
        const unsigned char* base = row_data + block * 110;
        const unsigned char* quants = base + 32 + half * 32;
        const int shift = 2 * group;
        const int mask_shift = half * 4 + group;
        const signed char* activations = vector + linear_group * 32;

        // 110-byte super-blocks keep qs and hmask on 32-bit loads; only the
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(        // 32-byte aligned activation block can widen to int4.
        const int4* activation_vectors = (const int4*)activations;
        int dot[2] = {0, 0};
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int4 activation_quads = activation_vectors[part];
            const int acts[4] = {activation_quads.x, activation_quads.y,
                                 activation_quads.z, activation_quads.w};
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int quad = part * 4 + step;
                unsigned int word, mask_word;
                memcpy(&word, quants + quad * 4, 4);
                memcpy(&mask_word, base + quad * 4, 4);
                const unsigned int low = (word >> shift) & 0x03030303u;
                const unsigned int high =
                    ((mask_word >> mask_shift) & 0x01010101u) << 2;
                const int weights =
                    __vsub4((int)__vadd4((int)low, (int)high), 0x04040404);
                dot[part] = __dp4a(weights, acts[step], dot[part]);
            }
        }
        const float d = __half2float(*((const __half*)(base + 108)));
        const int scale_base = half * 8 + group * 2;
        const float sum =
            (float)(q3k_scale(base + 96, scale_base) - 32) * (float)dot[0]
          + (float)(q3k_scale(base + 96, scale_base + 1) - 32) * (float)dot[1];
        partial += __half2float(vector_scales[linear_group]) * d * sum;
    return partial;
}

FLYWEIGHT_Q8_MATVEC(q3k_q8_matvec_transposed_warp, q3k_q8_group, 110)
FLYWEIGHT_Q8_LM_HEAD(q3k_q8_lm_head_argmax_warp, q3k_q8_group, 110)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(// The same unpacking as q3k_q8_group, stopping one step earlier: the decoded
// weights come back in registers instead of being dotted against one
// activation vector on the spot.
//
// That split is the whole difference between decode-shaped and prompt-shaped
// work. The fused form re-reads the weight matrix for every token, which makes
// prefill a memory-bound repeat of decode -- measured at 384 GiB/s of weight
// traffic on a 27B, or 45 tok/s. The batched kernels this feeds reuse one
// decode across 8, 32 or 64 tokens.
//
// Only the symmetric K-quants can be served this way. Q2_K, Q4_K and Q5_K
// reconstruct as `d*scale*q - dmin*min`, and that per-sub-block offset needs a
// term the dot product here has no place for; Q3_K and Q6_K are `d*scale*q`
// and fit the contract exactly, two 16-element sub-block scales to a group.
__device__ __forceinline__ void q3k_q8_decode(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high) {
    const int block = linear_group >> 3;
    const int sub_block = linear_group & 7;
    const int half = sub_block >> 2;
    const int group = sub_block & 3;
    const unsigned char* base = row_data + block * 110;
    const unsigned char* quants = base + 32 + half * 32;
    const int shift = 2 * group;
    const int mask_shift = half * 4 + group;
    #pragma unroll
    for (int quad = 0; quad < 8; ++quad) {
        unsigned int word, mask_word;
        memcpy(&word, quants + quad * 4, 4);
        memcpy(&mask_word, base + quad * 4, 4);
        const unsigned int low = (word >> shift) & 0x03030303u;
        // A set mask bit is the high bit of a 3-bit code, and the -4 below is
        // what makes the result signed.
        const unsigned int high = ((mask_word >> mask_shift) & 0x01010101u) << 2;
        words[quad] = __vsub4((int)__vadd4((int)low, (int)high), 0x04040404);
    }
    const float d = __half2float(*((const __half*)(base + 108)));
    const int scale_base = half * 8 + group * 2;
    *scale_low = d * (float)(q3k_scale(base + 96, scale_base) - 32);
    *scale_high = d * (float)(q3k_scale(base + 96, scale_base + 1) - 32);
}

FLYWEIGHT_Q8_MATVEC_ROWS(q3k_q8_matvec_transposed_rows, q3k_q8_decode, 110)
FLYWEIGHT_Q8_LM_HEAD_ROWS(q3k_q8_lm_head_argmax_warp, q3k_q8_decode, 110)
FLYWEIGHT_Q8_MATMUL_TILED(q3k_q8_matmul_tiled, q3k_q8_decode, 110)
FLYWEIGHT_Q8_MMQ(q3k_q8_mmq, q3k_q8_decode, 110)
FLYWEIGHT_Q8_WMMA(q3k_q8_mmq_wmma, q3k_q8_decode, 110, false)
FLYWEIGHT_Q8_MMQ_ROUTED(q3k_q8_mmq_routed, q3k_q8_decode, 110, 8, 3)
FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(q3k_q8_mmq_routed_w, q3k_q8_decode, 110, 8, 3, FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS)


extern "C" __global__
void q4k_grouped_swiglu(
    const unsigned long long* gate_ptrs,
    const unsigned long long* up_ptrs,
    const float* vector,
    float* activated,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int row = blockIdx.x;
    const int expert = blockIdx.y;
    if (row >= output_size || expert >= experts) return;
    const unsigned char* gate_packed =
        (const unsigned char*)gate_ptrs[expert];
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[expert];
    float gate = 0.0f;
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const float value = vector[input];
        const int absolute = row * input_size + input;
        gate += q4k_value(gate_packed, absolute) * value;
        up += q4k_value(up_packed, absolute) * value;
    }
    gate = block_reduce_sum(gate);
    up = block_reduce_sum(up);
    if (threadIdx.x == 0)
        activated[expert * output_size + row] =
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}

extern "C" __global__
void q4k_grouped_swiglu_rows(
    const unsigned long long* gate_ptrs,
    const unsigned long long* up_ptrs,
    const int* counts,
    const float* vectors,
    float* activated,
    const int input_size,
    const int output_size,
    const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int rank = route - token * top_k;
    if (row >= output_size || token >= rows || rank >= counts[token]) return;
    const unsigned char* gate_packed =
        (const unsigned char*)gate_ptrs[route];
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[route];
    const float* vector = vectors + token * input_size;
    float gate = 0.0f;
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const float value = vector[input];
        const int absolute = row * input_size + input;
        gate += q4k_value(gate_packed, absolute) * value;
        up += q4k_value(up_packed, absolute) * value;
    }
    gate = block_reduce_sum(gate);
    up = block_reduce_sum(up);
    if (threadIdx.x == 0)
        activated[route * output_size + row] =
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}

extern "C" __global__
void q4k_grouped_relu2(
    const unsigned long long* up_ptrs,
    const float* vector,
    float* activated,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int row = blockIdx.x;
    const int expert = blockIdx.y;
    if (row >= output_size || expert >= experts) return;
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[expert];
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const float value = vector[input];
        const int absolute = row * input_size + input;
        up += q4k_value(up_packed, absolute) * value;
    }
    up = block_reduce_sum(up);
    if (threadIdx.x == 0) {
        const float val = fmaxf(0.0f, up);
        activated[expert * output_size + row] = val * val;
    }
}

extern "C" __global__
void q4k_grouped_relu2_rows(
    const unsigned long long* up_ptrs,
    const int* counts,
    const float* vectors,
    float* activated,
    const int input_size,
    const int output_size,
    const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int rank = route - token * top_k;
    if (row >= output_size || token >= rows || rank >= counts[token]) return;
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[route];
    const float* vector = vectors + token * input_size;
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const float value = vector[input];
        const int absolute = row * input_size + input;
        up += q4k_value(up_packed, absolute) * value;
    }
    up = block_reduce_sum(up);
    if (threadIdx.x == 0) {
        const float val = fmaxf(0.0f, up);
        activated[route * output_size + row] = val * val;
    }
}

extern "C" __global__
void q4k_grouped_accumulate(
    const unsigned long long* down_ptrs,
    const float* activated,
    float* output,
    const float* weights,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        float combined = 0.0f;
        for (int expert = 0; expert < experts; ++expert) {
            const unsigned char* packed =
                (const unsigned char*)down_ptrs[expert];
            combined += weights[expert]
                * q4k_value(packed, row * input_size + input)
                * activated[expert * input_size + input];
        }
        partial += combined;
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] += partial;
}

extern "C" __global__
void q4k_grouped_accumulate_rows(
    const unsigned long long* down_ptrs,
    const float* activated,
    float* output,
    const float* weights,
    const int* counts,
    const int input_size,
    const int output_size,
    const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int token = blockIdx.y;
    if (row >= output_size || token >= rows) return;
    const int base = token * top_k;
    const int count = counts[token];
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        float combined = 0.0f;
        for (int rank = 0; rank < count; ++rank) {
            const int route = base + rank;
            const unsigned char* packed =
                (const unsigned char*)down_ptrs[route];
            combined += weights[route]
                * q4k_value(packed, row * input_size + input)
                * activated[route * input_size + input];
        }
        partial += combined;
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[token * output_size + row] += partial;
}

extern "C" __global__
void q4k_matvec_transposed(
    const unsigned char* packed,
    const float* vector,
    float* output,
    const int input_size,
    const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x)
        partial += q4k_value(packed, row * input_size + input) * vector[input];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

extern "C" __global__
void q4k_lm_head_argmax_warp(
    const unsigned char* packed,
    const float* vector,
    unsigned long long* winners,
    const int input_size,
    const int output_size
) {
    __shared__ unsigned long long warp_best[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (lane == 0) warp_best[warp] = 0ull;
    __syncthreads();
    if (row < output_size) {
        float partial = 0.0f;
        for (int input = lane; input < input_size; input += 32)
            partial += q4k_value(packed, row * input_size + input) * vector[input];
        for (int offset = 16; offset > 0; offset >>= 1)
            partial += __shfl_down_sync(0xffffffff, partial, offset);
        if (lane == 0) {
            const unsigned int bits = __float_as_uint(partial);
            const unsigned int ordered = bits ^ (
                ((int)bits < 0) ? 0xffffffffu : 0x80000000u
            );
            warp_best[warp] =
                ((unsigned long long)ordered << 32)
                | (unsigned int)(0xffffffffu - (unsigned int)row);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long best = warp_best[0];
        for (int i = 1; i < 8; ++i) best = max(best, warp_best[i]);
        atomicMax(winners, best);
    }
}




__device__ __forceinline__ float q6k_value(
    const unsigned char* packed, int absolute
) {
    const int block = absolute / 256;
    const int within = absolute & 255;
    const unsigned char* base = packed + block * 210;
    const unsigned char* ql = base;
    const unsigned char* qh = base + 128;
    const signed char* scales = (const signed char*)(base + 192);
    const float d = __half2float(*((const __half*)(base + 208)));
    const int half = within / 128;
    const int offset = within & 127;
    const int lane = offset / 32;
    const int l = offset & 31;
    const int qindex = l + ((lane == 0 || lane == 2) ? 0 : 32);
    const unsigned char qbyte = ql[half * 64 + qindex];
    const unsigned char high = qh[half * 32 + l];
    const int nibble = (lane == 0 || lane == 1) ? (qbyte & 15) : (qbyte >> 4);
    const int quant = (nibble | (((high >> (lane * 2)) & 3) << 4)) - 32;
    const int scale_index = half * 8 + (l / 16) + lane * 2;
    return d * (float)scales[scale_index] * (float)quant;
}

// Q6_K against a Q8-blocked activation. A 32-value Q8 block is one (half, lane)
// pair, so it reads 32 consecutive ql bytes and the 32 shared qh bytes with a
// fixed nibble and bit position. The quant is a plain 6-bit value biased by 32,
// so the whole quad reconstructs with an OR and one byte-wise subtract. Q6_K has
// no min term; the two 16-element scale groups split the block in half.
__device__ __forceinline__ float q6k_q8_group(
    const unsigned char* row_data,
    const signed char* vector,
    const __half* vector_scales,
    const int linear_group
) {
    float partial = 0.0f;

        const int block = linear_group >> 3;
        const int sub_block = linear_group & 7;
        const int half = sub_block >> 2;
        const int lane_group = sub_block & 3;
        const unsigned char* base = row_data + block * 210;
        const unsigned char* lows =
            base + half * 64 + ((lane_group & 1) ? 32 : 0);
        const unsigned char* highs = base + 128 + half * 32;
        const int shift = (lane_group >> 1) * 4;
        const int bit_shift = lane_group * 2;
        const signed char* activations = vector + linear_group * 32;

        // 210-byte super-blocks are only 2-byte aligned, so ql/qh stay on
        // 32-bit loads and just the activation block widens to int4.
        const int4* activation_vectors = (const int4*)activations;
        int dot[2] = {0, 0};
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int4 activation_quads = activation_vectors[part];
            const int acts[4] = {activation_quads.x, activation_quads.y,
                                 activation_quads.z, activation_quads.w};
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int quad = part * 4 + step;
                unsigned int word, high_word;
                memcpy(&word, lows + quad * 4, 4);
                memcpy(&high_word, highs + quad * 4, 4);
                const unsigned int weights = ((word >> shift) & 0x0f0f0f0fu)
                    | (((high_word >> bit_shift) & 0x03030303u) << 4);
                const int biased = __vsub4((int)weights, 0x20202020);
                dot[part] = __dp4a(biased, acts[step], dot[part]);
            }
        }
        const float d = __half2float(*((const __half*)(base + 208)));
        const signed char* scales = (const signed char*)(base + 192);
        const int scale_base = half * 8 + lane_group * 2;
        partial += __half2float(vector_scales[linear_group]) * d
            * ((float)scales[scale_base] * (float)dot[0]
               + (float)scales[scale_base + 1] * (float)dot[1]);
    return partial;
}

FLYWEIGHT_Q8_MATVEC(q6k_q8_matvec_transposed_warp, q6k_q8_group, 210)
FLYWEIGHT_Q8_LM_HEAD(q6k_q8_lm_head_argmax_warp, q6k_q8_group, 210)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(// q6k_q8_group with the dot product lifted out; see q3k_q8_decode for why the
// split matters and which K-quants can be served by it.
__device__ __forceinline__ void q6k_q8_decode(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high) {
    const int block = linear_group >> 3;
    const int sub_block = linear_group & 7;
    const int half = sub_block >> 2;
    const int lane_group = sub_block & 3;
    const unsigned char* base = row_data + block * 210;
    const unsigned char* lows = base + half * 64 + ((lane_group & 1) ? 32 : 0);
    const unsigned char* highs = base + 128 + half * 32;
    const int shift = (lane_group >> 1) * 4;
    const int bit_shift = lane_group * 2;
    #pragma unroll
    for (int quad = 0; quad < 8; ++quad) {
        unsigned int word, high_word;
        memcpy(&word, lows + quad * 4, 4);
        memcpy(&high_word, highs + quad * 4, 4);
        const unsigned int weights = ((word >> shift) & 0x0f0f0f0fu)
            | (((high_word >> bit_shift) & 0x03030303u) << 4);
        words[quad] = __vsub4((int)weights, 0x20202020);
    }
    const float d = __half2float(*((const __half*)(base + 208)));
    const signed char* scales = (const signed char*)(base + 192);
    const int scale_base = half * 8 + lane_group * 2;
    *scale_low = d * (float)scales[scale_base];
    *scale_high = d * (float)scales[scale_base + 1];
}

FLYWEIGHT_Q8_MATVEC_ROWS(q6k_q8_matvec_transposed_rows, q6k_q8_decode, 210)
FLYWEIGHT_Q8_LM_HEAD_ROWS(q6k_q8_lm_head_argmax_warp, q6k_q8_decode, 210)
FLYWEIGHT_Q8_MATMUL_TILED(q6k_q8_matmul_tiled, q6k_q8_decode, 210)
FLYWEIGHT_Q8_MMQ(q6k_q8_mmq, q6k_q8_decode, 210)
FLYWEIGHT_Q8_WMMA(q6k_q8_mmq_wmma, q6k_q8_decode, 210, false)
FLYWEIGHT_Q8_MMQ_ROUTED(q6k_q8_mmq_routed, q6k_q8_decode, 210, 8, 3)
FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(q6k_q8_mmq_routed_w, q6k_q8_decode, 210, 8, 3, FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Grouped routed-expert SwiGLU over a Q8-blocked activation, for the K-quant
// expert stacks. The float kernels (q4k_grouped_swiglu and its _rows twin)
// reconstruct every weight with q4k_value and ran the 35B-A3B's gate/up at
// ~160 GB/s; these decode a 32-weight group to int8 once and take dp4a, the
// path the dense K-quant projections already use.
//
// One kernel serves both callers. Decode passes counts == nullptr: blockIdx.y
// is the expert, every expert reads activation row 0. The rows forward (MTP
// verify) passes its per-token counts: blockIdx.y is token * top_k + rank, the
// activation row is the token's, and an empty rank returns. Activation scales
// sit `scale_stride` halves apart (the rows layout pads them to float stride).
// Like the float kernels, the gate/up role scales are not applied: they are
// 1 for every K-quant stack.
#define FLYWEIGHT_Q8_GROUPED_SWIGLU_BODY(STRIDE, DECODE_GATE, DECODE_UP, DOT, SCALE) \
    const int row = blockIdx.x;                                                 \
    const int route = blockIdx.y;                                               \
    int token = 0;                                                              \
    if (counts) {                                                               \
        token = route / top_k;                                                  \
        if (token >= rows || route - token * top_k >= counts[token]) return;   \
    } else if (route >= experts) return;                                        \
    if (row >= output_size) return;                                            \
    const unsigned char* gate_row = q8_weight_row(                              \
        (const unsigned char*)gate_ptrs[route], row, input_size, STRIDE);       \
    const unsigned char* up_row = q8_weight_row(                                \
        (const unsigned char*)up_ptrs[route], row, input_size, STRIDE);         \
    const signed char* act = vectors + (long long)token * input_size;           \
    const __half* act_scales = vector_scales + (long long)token * scale_stride; \
    const int groups = input_size >> 5;                                         \
    float gate = 0.0f, up = 0.0f;                                               \
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {                    \
        const int4* av = (const int4*)(act + (long long)g * 32);                \
        const int4 lo = av[0], hi = av[1];                                      \
        const int acts[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};   \
        const float a_scale = __half2float(act_scales[g]);                      \
        int words[8];                                                           \
        DECODE_GATE                                                             \
        gate += DOT * a_scale;                                                  \
        DECODE_UP                                                               \
        up += DOT * a_scale;                                                    \
    }                                                                           \
    const int lane = threadIdx.x & 31;                                          \
    const int warp = threadIdx.x >> 5;                                          \
    for (int offset = 16; offset > 0; offset >>= 1) {                           \
        gate += __shfl_down_sync(0xffffffffu, gate, offset);                    \
        up += __shfl_down_sync(0xffffffffu, up, offset);                        \
    }                                                                           \
    __shared__ float gate_sums[4], up_sums[4];                                  \
    if (lane == 0) { gate_sums[warp] = gate; up_sums[warp] = up; }              \
    __syncthreads();                                                            \
    if (warp != 0) return;                                                      \
    const int warps = (int)(blockDim.x >> 5);                                   \
    gate = lane < warps ? gate_sums[lane] : 0.0f;                               \
    up = lane < warps ? up_sums[lane] : 0.0f;                                   \
    for (int offset = 16; offset > 0; offset >>= 1) {                           \
        gate += __shfl_down_sync(0xffffffffu, gate, offset);                    \
        up += __shfl_down_sync(0xffffffffu, up, offset);                        \
    }                                                                           \
    SCALE                                                                       \
    if (lane == 0)                                                              \
        activated[(long long)route * output_size + row] =                       \
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;

#define FLYWEIGHT_Q8_GROUPED_SWIGLU_SIGNATURE(name)                             \
extern "C" __global__ void name(                                                \
    const unsigned long long* gate_ptrs, const unsigned long long* up_ptrs,     \
    const signed char* vectors, const __half* vector_scales,                    \
    float* activated, const int input_size, const int output_size,              \
    const int experts, const int* counts, const int top_k, const int rows,      \
    const int scale_stride)

// Symmetric formats: decode_fn(row, g, words, &scale_low, &scale_high).
#define FLYWEIGHT_Q8_GROUPED_SWIGLU(name, decode_fn, stride)                    \
FLYWEIGHT_Q8_GROUPED_SWIGLU_SIGNATURE(name) {                                   \
    float s_lo, s_hi;                                                           \
    FLYWEIGHT_Q8_GROUPED_SWIGLU_BODY(stride,                                    \
        decode_fn(gate_row, g, words, &s_lo, &s_hi);,                           \
        decode_fn(up_row, g, words, &s_lo, &s_hi);,                             \
        q8_group_dot_sym(words, acts, s_lo, s_hi), )                            \
}
// Asymmetric K-quants (Q2_K/Q4_K/Q5_K): a per-half minimum, folded through the
// activation sums as in FLYWEIGHT_Q8_MATVEC_ROWS_MIN.
#define FLYWEIGHT_Q8_GROUPED_SWIGLU_MIN(name, decode_fn, stride)                \
FLYWEIGHT_Q8_GROUPED_SWIGLU_SIGNATURE(name) {                                   \
    float s_lo, s_hi, o_lo, o_hi;                                               \
    FLYWEIGHT_Q8_GROUPED_SWIGLU_BODY(stride,                                    \
        decode_fn(gate_row, g, words, &s_lo, &s_hi, &o_lo, &o_hi);,             \
        decode_fn(up_row, g, words, &s_lo, &s_hi, &o_lo, &o_hi);,               \
        q8_group_dot_min(words, acts, s_lo, s_hi, o_lo, o_hi), )                \
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(// Symmetric formats with a per-expert role scale (NVFP4's weight_scale_2):
// gate and up are scaled before the SiLU, as nvfp4_grouped_swiglu does. The
// tables are indexed like the pointer tables (route); the host folds the down
// scale into up_scales, so the down kernel needs none.
#define FLYWEIGHT_Q8_GROUPED_SWIGLU_SCALED(name, decode_fn, stride)             \
extern "C" __global__ void name(                                                \
    const unsigned long long* gate_ptrs, const unsigned long long* up_ptrs,     \
    const signed char* vectors, const __half* vector_scales,                    \
    float* activated, const int input_size, const int output_size,              \
    const int experts, const int* counts, const int top_k, const int rows,      \
    const int scale_stride, const float* gate_scales, const float* up_scales) { \
    float s_lo, s_hi;                                                           \
    FLYWEIGHT_Q8_GROUPED_SWIGLU_BODY(stride,                                    \
        decode_fn(gate_row, g, words, &s_lo, &s_hi);,                           \
        decode_fn(up_row, g, words, &s_lo, &s_hi);,                             \
        q8_group_dot_sym(words, acts, s_lo, s_hi),                              \
        if (gate_scales) gate *= gate_scales[route];                            \
        if (up_scales) up *= up_scales[route];)                                 \
}

__device__ __forceinline__ float q8_group_dot_sym(
    const int* words, const int* acts, float scale_low, float scale_high) {
    int dot_low = 0, dot_high = 0;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        int dot = __dp4a(words[step * 2], acts[step * 2], 0);
        dot = __dp4a(words[step * 2 + 1], acts[step * 2 + 1], dot);
        if (step < 2) dot_low += dot; else dot_high += dot;
    }
    return (float)dot_low * scale_low + (float)dot_high * scale_high;
}

__device__ __forceinline__ float q8_group_dot_min(
    const int* words, const int* acts, float scale_low, float scale_high,
    float offset_low, float offset_high) {
    int dot_low = 0, dot_high = 0, sum_low = 0, sum_high = 0;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        int dot = __dp4a(words[step * 2], acts[step * 2], 0);
        dot = __dp4a(words[step * 2 + 1], acts[step * 2 + 1], dot);
        int sum = __dp4a(0x01010101, acts[step * 2], 0);
        sum = __dp4a(0x01010101, acts[step * 2 + 1], sum);
        if (step < 2) { dot_low += dot; sum_low += sum; }
        else { dot_high += dot; sum_high += sum; }
    }
    return (float)dot_low * scale_low - (float)sum_low * offset_low
         + (float)dot_high * scale_high - (float)sum_high * offset_high;
}

FLYWEIGHT_Q8_GROUPED_SWIGLU_MIN(q4k_q8_grouped_swiglu, q4k_q8_decode, 144)
FLYWEIGHT_Q8_GROUPED_SWIGLU_MIN(q5k_q8_grouped_swiglu, q5k_q8_decode, 176)
FLYWEIGHT_Q8_GROUPED_SWIGLU(q6k_q8_grouped_swiglu, q6k_q8_decode, 210)

// The down projection over Q8-blocked activated rows: output[row] += sum over
// the token's experts of weight * down_expert[row] . activated_expert. Decode
// passes counts == nullptr (one token, `experts` entries); the rows forward
// passes its per-token counts and grid.y = rows. Activated row r's blocks sit
// at vectors + r * input_size, its scales `scale_stride` halves apart.
#define FLYWEIGHT_Q8_GROUPED_DOWN_SIGNATURE(name)                               \
extern "C" __global__ void name(                                                \
    const unsigned long long* down_ptrs, const signed char* vectors,           \
    const __half* vector_scales, float* output, const float* weights,          \
    const int* counts, const int input_size, const int output_size,            \
    const int top_k, const int experts, const int scale_stride)

#define FLYWEIGHT_Q8_GROUPED_DOWN_BODY(STRIDE, DECODE, DOT)                     \
    const int row = blockIdx.x;                                                 \
    const int token = blockIdx.y;                                               \
    if (row >= output_size) return;                                            \
    const int base = counts ? token * top_k : 0;                                \
    const int count = counts ? counts[token] : experts;                         \
    const int groups = input_size >> 5;                                         \
    float partial = 0.0f;                                                       \
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {                    \
        for (int rank = 0; rank < count; ++rank) {                              \
            const int entry = base + rank;                                      \
            const unsigned char* down_row = q8_weight_row(                      \
                (const unsigned char*)down_ptrs[entry], row, input_size,        \
                STRIDE);                                                        \
            const int4* av = (const int4*)(vectors                              \
                + (long long)entry * input_size + (long long)g * 32);           \
            const int4 lo = av[0], hi = av[1];                                  \
            const int acts[8] = {lo.x, lo.y, lo.z, lo.w,                        \
                                 hi.x, hi.y, hi.z, hi.w};                       \
            int words[8];                                                       \
            DECODE                                                              \
            partial += weights[entry] * DOT * __half2float(                     \
                vector_scales[(long long)entry * scale_stride + g]);            \
        }                                                                       \
    }                                                                           \
    const int lane = threadIdx.x & 31;                                          \
    const int warp = threadIdx.x >> 5;                                          \
    for (int offset = 16; offset > 0; offset >>= 1)                             \
        partial += __shfl_down_sync(0xffffffffu, partial, offset);              \
    __shared__ float down_sums[4];                                              \
    if (lane == 0) down_sums[warp] = partial;                                   \
    __syncthreads();                                                            \
    if (warp != 0) return;                                                      \
    partial = lane < (int)(blockDim.x >> 5) ? down_sums[lane] : 0.0f;           \
    for (int offset = 16; offset > 0; offset >>= 1)                             \
        partial += __shfl_down_sync(0xffffffffu, partial, offset);              \
    if (lane == 0)                                                              \
        output[(long long)(counts ? token : 0) * output_size + row] += partial;

#define FLYWEIGHT_Q8_GROUPED_DOWN(name, decode_fn, stride)                      \
FLYWEIGHT_Q8_GROUPED_DOWN_SIGNATURE(name) {                                     \
    float s_lo, s_hi;                                                           \
    FLYWEIGHT_Q8_GROUPED_DOWN_BODY(stride,                                      \
        decode_fn(down_row, g, words, &s_lo, &s_hi);,                           \
        q8_group_dot_sym(words, acts, s_lo, s_hi))                              \
}
#define FLYWEIGHT_Q8_GROUPED_DOWN_MIN(name, decode_fn, stride)                  \
FLYWEIGHT_Q8_GROUPED_DOWN_SIGNATURE(name) {                                     \
    float s_lo, s_hi, o_lo, o_hi;                                               \
    FLYWEIGHT_Q8_GROUPED_DOWN_BODY(stride,                                      \
        decode_fn(down_row, g, words, &s_lo, &s_hi, &o_lo, &o_hi);,             \
        q8_group_dot_min(words, acts, s_lo, s_hi, o_lo, o_hi))                  \
}

FLYWEIGHT_Q8_GROUPED_DOWN_MIN(q4k_q8_grouped_down, q4k_q8_decode, 144)
FLYWEIGHT_Q8_GROUPED_DOWN_MIN(q5k_q8_grouped_down, q5k_q8_decode, 176)
FLYWEIGHT_Q8_GROUPED_DOWN(q6k_q8_grouped_down, q6k_q8_decode, 210)

// The codebook and flat formats, whose float grouped kernels decode an octet
// at a time and run compute-bound at ~90 GB/s (an IQ3_XXS 2560x640 gate+up
// pair took ~13 us). Row bases go through q8_weight_row, so the flat formats'
// 640-wide down rows (Q2_0, IQ4_NL) fit as well as the super-block ones.
FLYWEIGHT_Q8_GROUPED_SWIGLU(iq2xxs_q8_grouped_swiglu, iq2xxs_q8_decode, 66)
FLYWEIGHT_Q8_GROUPED_SWIGLU(iq2xs_q8_grouped_swiglu, iq2xs_q8_decode, 74)
FLYWEIGHT_Q8_GROUPED_SWIGLU(iq2s_q8_grouped_swiglu, iq2s_q8_decode, 82)
FLYWEIGHT_Q8_GROUPED_SWIGLU(iq3xxs_q8_grouped_swiglu, iq3xxs_q8_decode, 98)
FLYWEIGHT_Q8_GROUPED_SWIGLU(iq3s_q8_grouped_swiglu, iq3s_q8_decode, 110)
FLYWEIGHT_Q8_GROUPED_SWIGLU(iq4xs_q8_grouped_swiglu, iq4xs_q8_decode, 136)
FLYWEIGHT_Q8_GROUPED_SWIGLU(iq4nl_q8_grouped_swiglu, iq4nl_q8_decode, 144)
FLYWEIGHT_Q8_GROUPED_SWIGLU(iq1s_q8_grouped_swiglu, iq1s_q8_decode, 50)
FLYWEIGHT_Q8_GROUPED_SWIGLU(iq1m_q8_grouped_swiglu, iq1m_q8_decode, 56)
FLYWEIGHT_Q8_GROUPED_SWIGLU(q20_q8_grouped_swiglu, q20_q8_decode, 72)
FLYWEIGHT_Q8_GROUPED_DOWN(iq2xxs_q8_grouped_down, iq2xxs_q8_decode, 66)
FLYWEIGHT_Q8_GROUPED_DOWN(iq2xs_q8_grouped_down, iq2xs_q8_decode, 74)
FLYWEIGHT_Q8_GROUPED_DOWN(iq2s_q8_grouped_down, iq2s_q8_decode, 82)
FLYWEIGHT_Q8_GROUPED_DOWN(iq3xxs_q8_grouped_down, iq3xxs_q8_decode, 98)
FLYWEIGHT_Q8_GROUPED_DOWN(iq3s_q8_grouped_down, iq3s_q8_decode, 110)
FLYWEIGHT_Q8_GROUPED_DOWN(iq4xs_q8_grouped_down, iq4xs_q8_decode, 136)
FLYWEIGHT_Q8_GROUPED_DOWN(iq4nl_q8_grouped_down, iq4nl_q8_decode, 144)
FLYWEIGHT_Q8_GROUPED_DOWN(iq1s_q8_grouped_down, iq1s_q8_decode, 50)
FLYWEIGHT_Q8_GROUPED_DOWN(iq1m_q8_grouped_down, iq1m_q8_decode, 56)
FLYWEIGHT_Q8_GROUPED_DOWN(q20_q8_grouped_down, q20_q8_decode, 72)
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(


// Q8_0 against a Q8-blocked activation. A 34-byte block (fp16 d, 32 int8) is
// only 2-byte aligned, so the weights are read from the 4-byte grid and
// realigned with byte_perm: a 4-byte-aligned block starts two bytes into a
// word, a 2-mod-4 block starts on one. Nine or eight 32-bit loads per 32
// weights, against the 34 byte loads plus 32 half loads of the per-element
// kernel that served every Q8_0 dense tensor before -- the LM head an NVFP4
// build requantizes to Q8_0 among them.
//
// The dense stride is 272 (eight blocks), so a row of 256k values starts
// 16-byte aligned and group parity matches the address. The routed kernel's
// stride is one block, 34, so row r starts 2-mod-4 whenever r and the block
// count are both odd (and whenever the expert pointer itself is 2-mod-4).
// Keying the load off group parity then reads the neighboring word. The
// address bit is the same test on an aligned row and the right one otherwise.
__device__ __forceinline__ void q80_q8_decode(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high) {
    const unsigned char* base = row_data + (long long)linear_group * 34;
    unsigned int scale_bits;
    if (((uintptr_t)base & 2) == 0) {
        const unsigned int* stream = (const unsigned int*)base;
        unsigned int prev = stream[0];
        scale_bits = prev & 0xffffu;
        #pragma unroll
        for (int quad = 0; quad < 8; ++quad) {
            const unsigned int next = stream[quad + 1];
            words[quad] = (int)__byte_perm(prev, next, 0x5432);
            prev = next;
        }
    } else {
        // The scale is the two bytes at base; the 32 weights at base+2 are
        // 4-byte aligned. Reading them as stream[-1] would pull two bytes
        // from before this block, which is outside the expert when the
        // pointer itself is only 2-mod-4.
        unsigned short scale_half = 0;
        memcpy(&scale_half, base, sizeof(scale_half));
        scale_bits = scale_half;
        const unsigned int* stream = (const unsigned int*)(base + 2);
        #pragma unroll
        for (int quad = 0; quad < 8; ++quad) words[quad] = (int)stream[quad];
    }
    const float d = __half2float(__ushort_as_half((unsigned short)scale_bits));
    *scale_low = d;
    *scale_high = d;
}

__device__ __forceinline__ float q80_q8_group(
    const unsigned char* row_data,
    const signed char* vector,
    const __half* vector_scales,
    const int linear_group
) {
    int words[8];
    float d = 0.0f, unused = 0.0f;
    q80_q8_decode(row_data, linear_group, words, &d, &unused);
    const int4* activation_vectors = (const int4*)(vector + linear_group * 32);
    const int4 low = activation_vectors[0];
    const int4 high = activation_vectors[1];
    // Two half-group sums combined the way the rows kernel combines them,
    // so a token prefilled by rows and one decoded alone see the same value.
    int dot_low = 0, dot_high = 0;
    dot_low = __dp4a(words[0], low.x, dot_low);
    dot_low = __dp4a(words[1], low.y, dot_low);
    dot_low = __dp4a(words[2], low.z, dot_low);
    dot_low = __dp4a(words[3], low.w, dot_low);
    dot_high = __dp4a(words[4], high.x, dot_high);
    dot_high = __dp4a(words[5], high.y, dot_high);
    dot_high = __dp4a(words[6], high.z, dot_high);
    dot_high = __dp4a(words[7], high.w, dot_high);
    return ((float)dot_low * d + (float)dot_high * d)
        * __half2float(vector_scales[linear_group]);
}

FLYWEIGHT_Q8_MATVEC(q80_q8_matvec_transposed_warp, q80_q8_group, 272)
FLYWEIGHT_Q8_LM_HEAD(q80_q8_lm_head_argmax_warp, q80_q8_group, 272)
FLYWEIGHT_Q8_MATVEC_ROWS(q80_q8_matvec_transposed_rows, q80_q8_decode, 272)
FLYWEIGHT_Q8_LM_HEAD_ROWS(q80_q8_lm_head_argmax_warp, q80_q8_decode, 272)
FLYWEIGHT_Q8_MATMUL_TILED(q80_q8_matmul_tiled, q80_q8_decode, 272)
FLYWEIGHT_Q8_MMQ_ONE(q80_q8_mmq, q80_q8_decode, 272)
FLYWEIGHT_Q8_MMQ_ONE_SHAPED(q80_q8_mmq_k32, q80_q8_decode, 34, 5, 0)
FLYWEIGHT_Q8_WMMA(q80_q8_mmq_wmma, q80_q8_decode, 272, true)
// Flat 32-element blocks, same (5, 0) shape as IQ4_NL. Stride 34 is not a
// multiple of 4; q80_q8_decode keys its word loads off the address so a row
// that starts 2-mod-4 still decodes the block it was handed.
FLYWEIGHT_Q8_MMQ_ROUTED(q80_q8_mmq_routed, q80_q8_decode, 34, 5, 0)
FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(q80_q8_mmq_routed_w, q80_q8_decode, 34, 5, 0, FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS)
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// q80_q8_gemm: the dense Q8_0 x Q8 prefill GEMM, a drop-in for q80_q8_mmq
// (same arguments), about 2x its throughput on qwen4exp's projections.
//
// What bounds a Q8_0 x Q8 GEMM on the int8 MMA is not the MMA. Each 32-group
// carries a scale on both sides, so every m16n8k32 needs per-output float
// work, and the operand loads that feed it compete with that work for issue
// slots and shared-memory bandwidth. The choices, all measured on an RTX 5070
// Ti Laptop against q80_q8_mmq's 42-45 TOPS at 2048 tokens:
// - Two FFMAs per output per group: the MMA starts from the bits of
//   1.5 * 2^23 (Q80_GEMM_BIAS), so its int32 sum reads as that float
//   plus the dot, and fma(bits, d_w, -1.5 * 2^23 * d_w) is dot * d_w rounded
//   once (the product of the constant with an fp16 scale is exact in fp32).
//   The second FFMA applies the activation scale. No I2F, no scale product.
// - A 64-row x 32-token warp tile, 8 warps over a 128x128 block: half the
//   fragment loads per MMA of the old 32x32 tile.
// - cp.async straight from the GGUF bytes, two stages, issued in four slices
//   between the MMA groups so the copies never stall every warp at once.
//   Weights move as nine 16-byte copies per row and step: a K step's 136
//   bytes sit 8-aligned, so the copy takes the 16-aligned 144-byte window
//   around them (starting 8 bytes early on odd steps) and the reads offset.
// - Weight fragments come straight from the staged Q8_0 blocks. A block
//   starts 4-aligned on even groups, which puts its quants at 2 mod 4, so
//   those take two aligned words and a byte permute; odd groups read direct.
// Against q80_q8_mmq only rounding differs (dot * d_w is rounded before the
// activation scale, where the MMQ rounds d_w * d_a's exact product into it).
//
// Requires input_size % 256 == 0 (rows on the dense stride, 16-aligned),
// the matrix and activations 16-byte aligned and the scales 8-byte aligned.
// 256 threads, grid (ceil(outputs / 128), ceil(rows / 128)),
// 2 * Q80_GEMM_STAGE_BYTES (75776) bytes of dynamic shared memory. sm_80 and
// up; elsewhere the kernel does not exist and the host keeps q80_q8_mmq.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define Q80_GEMM_ROWS 128
#define Q80_GEMM_TOKENS 128
// 1.5 * 2^23 as bits: exact for |dot| < 2^22, and a k32 group's is under 2^19.
#define Q80_GEMM_BIAS 0x4B400000
// Bytes per staged row: the 144-byte weight window, or 128 activation bytes
// padded so the eight rows an ldmatrix reads start in eight bank groups.
#define Q80_GEMM_RS 144
#define Q80_GEMM_STAGE_BYTES (Q80_GEMM_ROWS * Q80_GEMM_RS + Q80_GEMM_TOKENS * Q80_GEMM_RS + Q80_GEMM_TOKENS * 8)

__device__ __forceinline__ void q80_gemm_cp16(void* destination, const void* source) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
        :: "r"((unsigned int)__cvta_generic_to_shared(destination)), "l"(source));
}
__device__ __forceinline__ void q80_gemm_cp8(void* destination, const void* source) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
        :: "r"((unsigned int)__cvta_generic_to_shared(destination)), "l"(source));
}
__device__ __forceinline__ void q80_gemm_ldmatrix_x4(int* d, const void* source) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"((unsigned int)__cvta_generic_to_shared(source)));
}

extern "C" __global__ __launch_bounds__(256, 1)
void q80_q8_gemm(
    const unsigned char* packed, const signed char* vectors,
    const __half* vector_scales, float* outputs,
    const int input_size, const int output_size,
    const int rows_total, const int scale_stride) {
    const int row_base = blockIdx.x * Q80_GEMM_ROWS;
    const int token_base = blockIdx.y * Q80_GEMM_TOKENS;
    if (row_base >= output_size || token_base >= rows_total) return;
    const int rows = min(Q80_GEMM_TOKENS, rows_total - token_base);
    vectors += (long long)token_base * input_size;
    vector_scales += (long long)token_base * scale_stride;
    outputs += (long long)token_base * output_size;
    const long long row_bytes = (long long)(input_size >> 5) * 34;
    const int steps = input_size >> 7;
    extern __shared__ __align__(16) unsigned char q80_gemm_shared[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_row = (warp >> 2) * 64;
    const int warp_token = (warp & 3) * 32;
    const int quad = lane >> 2;
    const int tig = lane & 3;
    // Stage b: weight windows, activation rows, then 8 bytes of activation
    // scales (this step's four halves) per token.
    #define Q80_GEMM_W(b) (q80_gemm_shared + (b) * Q80_GEMM_STAGE_BYTES)
    #define Q80_GEMM_A(b) (Q80_GEMM_W(b) + Q80_GEMM_ROWS * Q80_GEMM_RS)
    #define Q80_GEMM_S(b) (Q80_GEMM_A(b) + Q80_GEMM_TOKENS * Q80_GEMM_RS)
    // One quarter of a step's copies. Rows past the matrix and tokens past
    // the batch copy the last real one: their outputs are never stored.
    auto issue = [&](const int step, const int b, const int part) {
        unsigned char* w = Q80_GEMM_W(b);
        const long long window = (long long)step * 136 - (step & 1) * 8;
        for (int i = tid + part * 256; i < Q80_GEMM_ROWS * 9; i += 1024) {
            const int r = i / 9;
            const int piece = i - r * 9;
            const int row = min(row_base + r, output_size - 1);
            q80_gemm_cp16(w + r * Q80_GEMM_RS + piece * 16,
                          packed + row * row_bytes + window + piece * 16);
        }
        unsigned char* a = Q80_GEMM_A(b);
        for (int i = tid + part * 256; i < Q80_GEMM_TOKENS * 8; i += 1024) {
            const int t = min(i >> 3, rows - 1);
            q80_gemm_cp16(a + (i >> 3) * Q80_GEMM_RS + (i & 7) * 16,
                          vectors + (long long)t * input_size + step * 128 + (i & 7) * 16);
        }
        if (part == 0 && tid < Q80_GEMM_TOKENS) {
            const int t = min(tid, rows - 1);
            q80_gemm_cp8(Q80_GEMM_S(b) + tid * 8,
                         vector_scales + (long long)t * scale_stride + step * 4);
        }
    };
    float acc[4][4][4];
    #pragma unroll
    for (int rf = 0; rf < 4; ++rf)
        #pragma unroll
        for (int tf = 0; tf < 4; ++tf)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[rf][tf][i] = 0.0f;
    // ldmatrix rows for the activations: tokens 0-7 at bytes 0-15 and 16-31,
    // then tokens 8-15, which is two n8 fragments' b0/b1 per load.
    const int b_token = (lane & 7) + ((lane >> 4) << 3);
    const int b_unit = (lane >> 3) & 1;
    for (int part = 0; part < 4; ++part) issue(0, 0, part);
    asm volatile("cp.async.commit_group;");
    for (int step = 0; step < steps; ++step) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        const int b = step & 1;
        const unsigned char* w = Q80_GEMM_W(b) + (step & 1) * 8;
        const unsigned char* a = Q80_GEMM_A(b);
        // This thread's eight tokens' scales, all four groups of the step.
        uint2 a_raw[4][2];
        #pragma unroll
        for (int tf = 0; tf < 4; ++tf)
            #pragma unroll
            for (int k = 0; k < 2; ++k)
                a_raw[tf][k] = *(const uint2*)(Q80_GEMM_S(b) + (warp_token + tf * 8 + tig * 2 + k) * 8);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (step + 1 < steps) issue(step + 1, b ^ 1, g);
            int b_frag[2][4];
            #pragma unroll
            for (int tp = 0; tp < 2; ++tp)
                q80_gemm_ldmatrix_x4(b_frag[tp],
                    a + (warp_token + tp * 16 + b_token) * Q80_GEMM_RS + (g * 2 + b_unit) * 16);
            float2 a_s[4];
            #pragma unroll
            for (int tf = 0; tf < 4; ++tf) {
                const unsigned int s0 = (g < 2) ? a_raw[tf][0].x : a_raw[tf][0].y;
                const unsigned int s1 = (g < 2) ? a_raw[tf][1].x : a_raw[tf][1].y;
                a_s[tf].x = __half2float(__ushort_as_half((unsigned short)((g & 1) ? (s0 >> 16) : (s0 & 0xffffu))));
                a_s[tf].y = __half2float(__ushort_as_half((unsigned short)((g & 1) ? (s1 >> 16) : (s1 & 0xffffu))));
            }
            #pragma unroll
            for (int rf = 0; rf < 4; ++rf) {
                const unsigned char* r0 = w + (warp_row + rf * 16 + quad) * Q80_GEMM_RS + g * 34;
                const unsigned char* r1 = r0 + 8 * Q80_GEMM_RS;
                int af[4];
                if (g & 1) {
                    af[0] = *(const int*)(r0 + 2 + 4 * tig);
                    af[1] = *(const int*)(r1 + 2 + 4 * tig);
                    af[2] = *(const int*)(r0 + 18 + 4 * tig);
                    af[3] = *(const int*)(r1 + 18 + 4 * tig);
                } else {
                    const int* p0 = (const int*)(r0 + 4 * tig);
                    const int* p1 = (const int*)(r1 + 4 * tig);
                    af[0] = (int)__byte_perm(p0[0], p0[1], 0x5432);
                    af[1] = (int)__byte_perm(p1[0], p1[1], 0x5432);
                    af[2] = (int)__byte_perm(p0[4], p0[5], 0x5432);
                    af[3] = (int)__byte_perm(p1[4], p1[5], 0x5432);
                }
                const float d0 = __half2float(*(const __half*)r0);
                const float d1 = __half2float(*(const __half*)r1);
                const float m0 = -12582912.0f * d0;
                const float m1 = -12582912.0f * d1;
                #pragma unroll
                for (int tf = 0; tf < 4; ++tf) {
                    int dot[4] = {Q80_GEMM_BIAS, Q80_GEMM_BIAS, Q80_GEMM_BIAS, Q80_GEMM_BIAS};
                    mma_m16n8k32_s8(dot, &af[0], &af[2],
                                    b_frag[tf >> 1][(tf & 1) * 2],
                                    b_frag[tf >> 1][(tf & 1) * 2 + 1]);
                    acc[rf][tf][0] = fmaf(fmaf(__int_as_float(dot[0]), d0, m0), a_s[tf].x, acc[rf][tf][0]);
                    acc[rf][tf][1] = fmaf(fmaf(__int_as_float(dot[1]), d0, m0), a_s[tf].y, acc[rf][tf][1]);
                    acc[rf][tf][2] = fmaf(fmaf(__int_as_float(dot[2]), d1, m1), a_s[tf].x, acc[rf][tf][2]);
                    acc[rf][tf][3] = fmaf(fmaf(__int_as_float(dot[3]), d1, m1), a_s[tf].y, acc[rf][tf][3]);
                }
            }
        }
        asm volatile("cp.async.commit_group;");
    }
    #undef Q80_GEMM_W
    #undef Q80_GEMM_A
    #undef Q80_GEMM_S
    #pragma unroll
    for (int rf = 0; rf < 4; ++rf) {
        const int r0 = row_base + warp_row + rf * 16 + quad;
        #pragma unroll
        for (int tf = 0; tf < 4; ++tf) {
            const int t0 = warp_token + tf * 8 + tig * 2;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = r0 + (i >> 1) * 8;
                const int t = t0 + (i & 1);
                if (r < output_size && t < rows)
                    outputs[(long long)t * output_size + r] = acc[rf][tf][i];
            }
        }
    }
}
#endif
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// q80_q8_skinny: Q8_0 x Q8 for a handful of output rows over many tokens --
// qwen4exp's 4-row hyper-connection inject (8192 x 4). A 128-row MMQ tile
// does 3% useful work there on 16 blocks; this is one pass over the
// activations instead. One warp per token and four output rows; lanes take
// every 32nd block, dp4a it against each row and a butterfly sums the lanes
// in a fixed order. Same arguments as q80_q8_mmq; 256 threads, grid
// (ceil(outputs / 4), ceil(rows / 8)). Any input_size % 32 == 0.
extern "C" __global__ __launch_bounds__(256)
void q80_q8_skinny(
    const unsigned char* packed, const signed char* vectors,
    const __half* vector_scales, float* outputs,
    const int input_size, const int output_size,
    const int rows_total, const int scale_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y * 8 + warp;
    if (t >= rows_total) return;
    const int r0 = blockIdx.x * 4;
    const int blocks = input_size >> 5;
    const long long row_bytes = (long long)blocks * 34;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const signed char* token = vectors + (long long)t * input_size;
    const __half* token_scales = vector_scales + (long long)t * scale_stride;
    for (int b = lane; b < blocks; b += 32) {
        const int4 low = *(const int4*)(token + b * 32);
        const int4 high = *((const int4*)(token + b * 32) + 1);
        const float d_a = __half2float(token_scales[b]);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = min(r0 + r, output_size - 1);
            int words[8];
            float d_w = 0.0f, unused = 0.0f;
            q80_q8_decode(packed + row * row_bytes, b, words, &d_w, &unused);
            int dot = __dp4a(words[0], low.x, 0);
            dot = __dp4a(words[1], low.y, dot);
            dot = __dp4a(words[2], low.z, dot);
            dot = __dp4a(words[3], low.w, dot);
            dot = __dp4a(words[4], high.x, dot);
            dot = __dp4a(words[5], high.y, dot);
            dot = __dp4a(words[6], high.z, dot);
            dot = __dp4a(words[7], high.w, dot);
            acc[r] = fmaf((float)dot * d_w, d_a, acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], offset);
    if (lane < 4 && r0 + lane < output_size) {
        const float value = lane == 0 ? acc[0] : lane == 1 ? acc[1] : lane == 2 ? acc[2] : acc[3];
        outputs[(long long)t * output_size + r0 + lane] = value;
    }
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(


// Decode one complete 256-value Q6_K super-block per warp.  The scalar helper
// above reloads ql/qh, d and the group scales for every reconstructed value.
// Keeping a lane fixed at l=[0,31] lets it reuse two low bytes and one high
// byte for each 128-value half, while the warp loads the 16 group scales and
// the common multiplier exactly once.
__device__ __forceinline__ float q6k_row_dot_warp(
    const unsigned char* packed,
    const float* vector,
    const int row,
    const int input_size,
    const int lane
) {
    // GGML K-quant matrix rows used by Qwen are block aligned. Retain the
    // scalar path for an unusual non-aligned width so this remains a general
    // matvec entry point rather than silently changing its addressing.
    if (input_size & 255) {
        float partial = 0.0f;
        for (int input = lane; input < input_size; input += 32)
            partial += q6k_value(
                packed, row * input_size + input) * vector[input];
        return partial;
    }

    const int blocks_per_row = input_size >> 8;
    const unsigned char* row_data =
        packed + (unsigned long long)row * blocks_per_row * 210ull;
    float partial = 0.0f;
    for (int block = 0; block < blocks_per_row; ++block) {
        const unsigned char* base = row_data + block * 210;
        const signed char* scales = (const signed char*)(base + 192);
        const int scale_value = lane < 16 ? (int)scales[lane] : 0;
        const float d = __shfl_sync(
            0xffffffffu,
            lane == 0 ? __half2float(*((const __half*)(base + 208))) : 0.0f,
            0);

        const unsigned char low_0 = base[lane];
        const unsigned char low_1 = base[32 + lane];
        const unsigned char high_0 = base[128 + lane];
        const unsigned char low_2 = base[64 + lane];
        const unsigned char low_3 = base[96 + lane];
        const unsigned char high_1 = base[160 + lane];
        const int input_base = block << 8;
        const int scale_group = lane >> 4;
        float block_partial = 0.0f;

        #pragma unroll
        for (int segment = 0; segment < 4; ++segment) {
            const unsigned char low =
                (segment & 1) ? low_1 : low_0;
            const int nibble =
                segment < 2 ? (low & 15) : (low >> 4);
            const int quant =
                (nibble | (((high_0 >> (segment * 2)) & 3) << 4)) - 32;
            const int scale = __shfl_sync(
                0xffffffffu, scale_value, scale_group + segment * 2);
            block_partial = fmaf(
                (float)(scale * quant),
                vector[input_base + segment * 32 + lane],
                block_partial);
        }
        #pragma unroll
        for (int segment = 0; segment < 4; ++segment) {
            const unsigned char low =
                (segment & 1) ? low_3 : low_2;
            const int nibble =
                segment < 2 ? (low & 15) : (low >> 4);
            const int quant =
                (nibble | (((high_1 >> (segment * 2)) & 3) << 4)) - 32;
            const int scale = __shfl_sync(
                0xffffffffu, scale_value, 8 + scale_group + segment * 2);
            block_partial = fmaf(
                (float)(scale * quant),
                vector[input_base + 128 + segment * 32 + lane],
                block_partial);
        }
        partial = fmaf(d, block_partial, partial);
    }
    return partial;
}

FLYWEIGHT_LM_HEAD_ARGMAX(f32_lm_head_argmax_warp, f32_head_value)
FLYWEIGHT_LM_HEAD_ARGMAX(q2k_lm_head_argmax_warp, q2k_value)
FLYWEIGHT_LM_HEAD_ARGMAX(q3k_lm_head_argmax_warp, q3k_value)
FLYWEIGHT_LM_HEAD_ARGMAX(q5k_lm_head_argmax_warp, q5k_value)
FLYWEIGHT_LM_HEAD_ARGMAX(iq2xxs_lm_head_argmax_warp, iq2xxs_value)
FLYWEIGHT_LM_HEAD_ARGMAX(iq3xxs_lm_head_argmax_warp, iq3xxs_value)
FLYWEIGHT_LM_HEAD_ARGMAX(iq2s_lm_head_argmax_warp, iq2s_value)
FLYWEIGHT_LM_HEAD_ARGMAX(iq3s_lm_head_argmax_warp, iq3s_value)
FLYWEIGHT_LM_HEAD_ARGMAX(iq2xs_lm_head_argmax_warp, iq2xs_value)
FLYWEIGHT_LM_HEAD_ARGMAX(iq4xs_lm_head_argmax_warp, iq4xs_value)
FLYWEIGHT_LM_HEAD_ARGMAX(iq4nl_lm_head_argmax_warp, iq4nl_value)
FLYWEIGHT_LM_HEAD_ARGMAX(iq1s_lm_head_argmax_warp, iq1s_value)

#undef FLYWEIGHT_LM_HEAD_ARGMAX



extern "C" __global__
void q6k_matvec_transposed(
    const unsigned char* packed, const float* vector, float* output,
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(    const int input_size, const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x)
        partial += q6k_value(packed, row * input_size + input) * vector[input];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

extern "C" __global__
void q6k_matvec_transposed_warp(
    const unsigned char* packed, const float* vector, float* output,
    const int input_size, const int output_size
) {
    // Warp per row, eight rows per block. Q6_K's 210-byte blocks interleave
    // low nibbles, high bits and scales, so there is no 128-bit load to be
    // had here; the win is dropping the shared-memory reduction and barriers.
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= output_size) return;
    float partial =
        q6k_row_dot_warp(packed, vector, row, input_size, lane);
    for (int offset = 16; offset > 0; offset >>= 1)
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0) output[row] = partial;
}

extern "C" __global__
void q6k_lm_head_argmax_warp(
    const unsigned char* packed,
    const float* vector,
    unsigned long long* winners,
    const int input_size,
    const int output_size
) {
    __shared__ unsigned long long warp_best[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (lane == 0) warp_best[warp] = 0ull;
    __syncthreads();
    if (row < output_size) {
        float partial =
            q6k_row_dot_warp(packed, vector, row, input_size, lane);
        for (int offset = 16; offset > 0; offset >>= 1)
            partial += __shfl_down_sync(0xffffffff, partial, offset);
        if (lane == 0) {
            const unsigned int bits = __float_as_uint(partial);
            const unsigned int ordered = bits ^ (
                ((int)bits < 0) ? 0xffffffffu : 0x80000000u
            );
            warp_best[warp] =
                ((unsigned long long)ordered << 32)
                | (unsigned int)(0xffffffffu - (unsigned int)row);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long best = warp_best[0];
        for (int i = 1; i < 8; ++i) best = max(best, warp_best[i]);
        atomicMax(winners, best);
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// The Q6_K counterpart of q5k_quad: four weights per call with the superblock
// scale and `d` resolved once instead of once per weight. `ds` is the same
// `d * scales[...]` product the scalar path formed, so each weight still
// decodes to the same float and only the accumulation order moves.
//
// No word loads here, unlike q5k_quad. A Q6_K superblock is 210 bytes, which is
// not a multiple of four, so every odd block lands 2-byte aligned and a 32-bit
// load of its nibble plane would be misaligned. The preamble hoist is the large
// half of the win anyway; the byte loads stay.
//
// Four consecutive weights share a scale because the scale index moves with
// l/16 and l is a multiple of four, so a quad never straddles the boundary.
__device__ __forceinline__ float q6k_quad(
    const unsigned char* base, int within, const float* vec
) {
    const unsigned char* ql = base;
    const unsigned char* qh = base + 128;
    const signed char* scales = (const signed char*)(base + 192);
    const float d = __half2float(*((const __half*)(base + 208)));
    const int half = within >> 7;
    const int offset = within & 127;
    const int lane = offset >> 5;
    const int l = offset & 31;
    const int qindex = l + ((lane == 0 || lane == 2) ? 0 : 32);
    const float ds = d * (float)scales[half * 8 + (l >> 4) + lane * 2];
    const unsigned char* qbase = ql + half * 64 + qindex;
    const unsigned char* hbase = qh + half * 32 + l;
    const int shift = lane * 2;
    const bool low_nibble = (lane == 0 || lane == 1);
    float sum = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const unsigned char qbyte = qbase[b];
        const unsigned char high = hbase[b];
        const int nibble = low_nibble ? (qbyte & 15) : (qbyte >> 4);
        const int quant = (nibble | (((high >> shift) & 3) << 4)) - 32;
        sum += (ds * (float)quant) * vec[b];
    }
    return sum;
}

extern "C" __global__
void q6k_grouped_swiglu(
    const unsigned long long* gate_ptrs,
    const unsigned long long* up_ptrs,
    const float* vector,
    float* activated,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int row = blockIdx.x;
    const int expert = blockIdx.y;
    if (row >= output_size || expert >= experts) return;
    const unsigned char* gate_packed =
        (const unsigned char*)gate_ptrs[expert];
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[expert];
    float gate = 0.0f;
    float up = 0.0f;
    for (int input = threadIdx.x << 2; input < input_size;
         input += blockDim.x << 2) {
        const long long absolute = (long long)row * input_size + input;
        const long long block = absolute >> 8;
        const int within = (int)(absolute & 255);
        const float* vec = vector + input;
        gate += q6k_quad(gate_packed + block * 210, within, vec);
        up += q6k_quad(up_packed + block * 210, within, vec);
    }
    gate = block_reduce_sum(gate);
    up = block_reduce_sum(up);
    if (threadIdx.x == 0)
        activated[expert * output_size + row] =
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(

extern "C" __global__
void q6k_grouped_swiglu_rows(
    const unsigned long long* gate_ptrs,
    const unsigned long long* up_ptrs,
    const int* counts,
    const float* vectors,
    float* activated,
    const int input_size,
    const int output_size,
    const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int rank = route - token * top_k;
    if (row >= output_size || token >= rows || rank >= counts[token]) return;
    const unsigned char* gate_packed =
        (const unsigned char*)gate_ptrs[route];
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[route];
    const float* vector = vectors + token * input_size;
    float gate = 0.0f;
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const float value = vector[input];
        const int absolute = row * input_size + input;
        gate += q6k_value(gate_packed, absolute) * value;
        up += q6k_value(up_packed, absolute) * value;
    }
    gate = block_reduce_sum(gate);
    up = block_reduce_sum(up);
    if (threadIdx.x == 0)
        activated[route * output_size + row] =
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}

extern "C" __global__
void q6k_grouped_relu2(
    const unsigned long long* up_ptrs,
    const float* vector,
    float* activated,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int row = blockIdx.x;
    const int expert = blockIdx.y;
    if (row >= output_size || expert >= experts) return;
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[expert];
    float up = 0.0f;
    for (int input = threadIdx.x << 2; input < input_size;
         input += blockDim.x << 2) {
        const long long absolute = (long long)row * input_size + input;
        const long long block = absolute >> 8;
        const int within = (int)(absolute & 255);
        const float* vec = vector + input;
        up += q6k_quad(up_packed + block * 210, within, vec);
    }
    up = block_reduce_sum(up);
    if (threadIdx.x == 0) {
        const float val = fmaxf(0.0f, up);
        activated[expert * output_size + row] = val * val;
    }
}

extern "C" __global__
void q6k_grouped_relu2_rows(
    const unsigned long long* up_ptrs,
    const int* counts,
    const float* vectors,
    float* activated,
    const int input_size,
    const int output_size,
    const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int rank = route - token * top_k;
    if (row >= output_size || token >= rows || rank >= counts[token]) return;
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[route];
    const float* vector = vectors + token * input_size;
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const float value = vector[input];
        const int absolute = row * input_size + input;
        up += q6k_value(up_packed, absolute) * value;
    }
    up = block_reduce_sum(up);
    if (threadIdx.x == 0) {
        const float val = fmaxf(0.0f, up);
        activated[route * output_size + row] = val * val;
    }
}

extern "C" __global__
void q6k_accumulate_transposed(
    const unsigned char* packed,
    const float* vector,
    float* output,
    const float* weights,
    const int weight_index,
    const int input_size,
    const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x)
        partial += q6k_value(packed, row * input_size + input) * vector[input];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] += weights[weight_index] * partial;
}

extern "C" __global__
void q6k_grouped_accumulate(
    const unsigned long long* down_ptrs,
    const float* activated,
    float* output,
    const float* weights,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    // See q5k_grouped_accumulate: same restructuring, Q6_K's 210-byte stride.
    for (int input = threadIdx.x << 2; input < input_size;
         input += blockDim.x << 2) {
        const long long absolute = (long long)row * input_size + input;
        const long long block = absolute >> 8;
        const int within = (int)(absolute & 255);
        float combined = 0.0f;
        for (int expert = 0; expert < experts; ++expert) {
            const unsigned char* packed =
                (const unsigned char*)down_ptrs[expert] + block * 210;
            combined += weights[expert] * q6k_quad(
                packed, within,
                activated + (long long)expert * input_size + input);
        }
        partial += combined;
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] += partial;
}

extern "C" __global__
void q6k_grouped_accumulate_rows(
    const unsigned long long* down_ptrs,
    const float* activated,
    float* output,
    const float* weights,
    const int* counts,
    const int input_size,
    const int output_size,
    const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int token = blockIdx.y;
    if (row >= output_size || token >= rows) return;
    const int base = token * top_k;
    const int count = counts[token];
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        float combined = 0.0f;
        for (int rank = 0; rank < count; ++rank) {
            const int route = base + rank;
            const unsigned char* packed =
                (const unsigned char*)down_ptrs[route];
            combined += weights[route]
                * q6k_value(packed, row * input_size + input)
                * activated[route * input_size + input];
        }
        partial += combined;
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[token * output_size + row] += partial;
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(

extern "C" __global__
void q8_grouped_swiglu(
    const unsigned long long* gate_ptrs,
    const unsigned long long* up_ptrs,
    const float* vector,
    float* activated,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int row = blockIdx.x;
    const int expert = blockIdx.y;
    if (row >= output_size || expert >= experts) return;
    const unsigned char* gate_packed =
        (const unsigned char*)gate_ptrs[expert];
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[expert];
    float gate = 0.0f;
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const int absolute = row * input_size + input;
        const int block = absolute >> 5;
        const int within = absolute & 31;
        const float gate_scale = __half2float(
            *((const __half*)(gate_packed + block * 34))
        );
        const float up_scale = __half2float(
            *((const __half*)(up_packed + block * 34))
        );
        const signed char gate_value = *((const signed char*)(
            gate_packed + block * 34 + 2 + within
        ));
        const signed char up_value = *((const signed char*)(
            up_packed + block * 34 + 2 + within
        ));
        const float input_value = vector[input];
        gate += ((float)gate_value * gate_scale) * input_value;
        up += ((float)up_value * up_scale) * input_value;
    }
    gate = block_reduce_sum(gate);
    up = block_reduce_sum(up);
    if (threadIdx.x == 0)
        activated[expert * output_size + row] =
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}

extern "C" __global__
void q8_grouped_swiglu_rows(
    const unsigned long long* gate_ptrs,
    const unsigned long long* up_ptrs,
    const int* counts,
    const float* vectors,
    float* activated,
    const int input_size,
    const int output_size,
    const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int rank = route - token * top_k;
    if (row >= output_size || token >= rows || rank >= counts[token]) return;
    const unsigned char* gate_packed =
        (const unsigned char*)gate_ptrs[route];
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[route];
    const float* vector = vectors + token * input_size;
    float gate = 0.0f;
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const int absolute = row * input_size + input;
        const int block = absolute >> 5;
        const int within = absolute & 31;
        const float gate_scale = __half2float(
            *((const __half*)(gate_packed + block * 34))
        );
        const float up_scale = __half2float(
            *((const __half*)(up_packed + block * 34))
        );
        const signed char gate_value = *((const signed char*)(
            gate_packed + block * 34 + 2 + within
        ));
        const signed char up_value = *((const signed char*)(
            up_packed + block * 34 + 2 + within
        ));
        const float input_value = vector[input];
        gate += ((float)gate_value * gate_scale) * input_value;
        up += ((float)up_value * up_scale) * input_value;
    }
    gate = block_reduce_sum(gate);
    up = block_reduce_sum(up);
    if (threadIdx.x == 0)
        activated[route * output_size + row] =
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}

extern "C" __global__
void q8_grouped_relu2(
    const unsigned long long* up_ptrs,
    const float* vector,
    float* activated,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int row = blockIdx.x;
    const int expert = blockIdx.y;
    if (row >= output_size || expert >= experts) return;
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[expert];
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const int absolute = row * input_size + input;
        const int block = absolute >> 5;
        const int within = absolute & 31;
        const float up_scale = __half2float(
            *((const __half*)(up_packed + block * 34))
        );
        const signed char up_value = *((const signed char*)(
            up_packed + block * 34 + 2 + within
        ));
        const float input_value = vector[input];
        up += ((float)up_value * up_scale) * input_value;
    }
    up = block_reduce_sum(up);
    if (threadIdx.x == 0) {
        const float val = fmaxf(0.0f, up);
        activated[expert * output_size + row] = val * val;
    }
}

extern "C" __global__
void q8_grouped_relu2_rows(
    const unsigned long long* up_ptrs,
    const int* counts,
    const float* vectors,
    float* activated,
    const int input_size,
    const int output_size,
    const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int rank = route - token * top_k;
    if (row >= output_size || token >= rows || rank >= counts[token]) return;
    const unsigned char* up_packed =
        (const unsigned char*)up_ptrs[route];
    const float* vector = vectors + token * input_size;
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const int absolute = row * input_size + input;
        const int block = absolute >> 5;
        const int within = absolute & 31;
        const float up_scale = __half2float(
            *((const __half*)(up_packed + block * 34))
        );
        const signed char up_value = *((const signed char*)(
            up_packed + block * 34 + 2 + within
        ));
        const float input_value = vector[input];
        up += ((float)up_value * up_scale) * input_value;
    }
    up = block_reduce_sum(up);
    if (threadIdx.x == 0) {
        const float val = fmaxf(0.0f, up);
        activated[route * output_size + row] = val * val;
    }
}

extern "C" __global__
void q8_grouped_accumulate(
    const unsigned long long* down_ptrs,
    const float* activated,
    float* output,
    const float* weights,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const int absolute = row * input_size + input;
        const int block = absolute >> 5;
        const int within = absolute & 31;
        float combined = 0.0f;
        for (int expert = 0; expert < experts; ++expert) {
            const unsigned char* packed =
                (const unsigned char*)down_ptrs[expert];
            const float scale = __half2float(
                *((const __half*)(packed + block * 34))
            );
            const signed char value = *((const signed char*)(
                packed + block * 34 + 2 + within
            ));
            combined += weights[expert] * ((float)value * scale)
                * activated[expert * input_size + input];
        }
        partial += combined;
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] += partial;
}

extern "C" __global__
void q8_grouped_accumulate_rows(
    const unsigned long long* down_ptrs,
    const float* activated,
    float* output,
    const float* weights,
    const int* counts,
    const int input_size,
    const int output_size,
    const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int token = blockIdx.y;
    if (row >= output_size || token >= rows) return;
    const int base = token * top_k;
    const int count = counts[token];
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const int absolute = row * input_size + input;
        const int block = absolute >> 5;
        const int within = absolute & 31;
        float combined = 0.0f;
        for (int rank = 0; rank < count; ++rank) {
            const int route = base + rank;
            const unsigned char* packed =
                (const unsigned char*)down_ptrs[route];
            const float scale = __half2float(
                *((const __half*)(packed + block * 34))
            );
            const signed char value = *((const signed char*)(
                packed + block * 34 + 2 + within
            ));
            combined += weights[route] * ((float)value * scale)
                * activated[route * input_size + input];
        }
        partial += combined;
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[token * output_size + row] += partial;
}

// ---- NVFP4 (GGML type 40): E2M1 4-bit float (1 sign + 2 exp + 1 mantissa, bias=1) -
// 36 bytes per 64 elements: d[4] E4M3 scales then qs[32] packed nibbles, with
// scale i governing bytes 4+8i..11+8i (16 elements). Nibbles are split-half like
// q4_0/q4_K: qs[lane] holds element `lane` low, `lane+8` high, within the
// sub-block. Must stay in lockstep with qwen_nvfp4_value() in v2_runtime.cpp.
__device__ __forceinline__ float ue4m3_to_float(unsigned char bits) {
    // OCP FN E4M3: e==0xF is finite (max 448 at 0x7E); only 0x7F/0xFF are NaN.
    // Real checkpoints do use e==0xF, so decoding it as infinity yields NaN rows.
    const int s = (bits >> 7) & 1;
    const int e = (bits >> 3) & 0xF;
    const int m = bits & 7;
    if (e == 0) {
        const float val = (float)m * (1.0f / 512.0f);
        return s ? -val : val;
    }
    // E4M3's three mantissa bits map directly to the high three f32 mantissa
    // bits. Avoid ldexpf in every weight decode.
    unsigned int widened = ((unsigned int)s << 31)
        | ((unsigned int)(e + 120) << 23) | ((unsigned int)m << 20);
    if (e == 0xF && m == 7)
        widened = ((unsigned int)s << 31) | 0x7fc00000u;
    return __uint_as_float(widened);
}
// S(1) E(2) M(1) -> float, bias 1:
//   0x0=0.0  0x1=0.5  0x2=1.0  0x3=1.5  0x4=2.0  0x5=3.0  0x6=4.0  0x7=6.0
// This was a `const float lut[16]` local to nvfp4_value, which nvcc placed in
// local memory and re-initialised on every call -- four st.local.v4 (64 B)
// per decoded weight, inside the expert GEMV inner loop. Assembling the f32
// bits instead keeps it in registers. Verify with `nvcc -ptx` that no NVFP4
// kernel contains `.local` before changing this.
__device__ __forceinline__ float fp4_e2m1_to_float(int val) {
    const unsigned int magnitude = (unsigned int)(val & 7);
    const unsigned int exponent = magnitude >> 1;
    // exponent==0 is the subnormal pair {0.0, 0.5}; otherwise the f32 exponent
    // is (exponent - 1) + 127 and the mantissa bit selects the x1.5 variant.
    const unsigned int bits = exponent
        ? (((exponent + 126u) << 23) | ((magnitude & 1u) << 22))
        : (magnitude ? 0x3F000000u : 0u);
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(    return __uint_as_float(bits | ((unsigned int)(val & 8) << 28));
}

__device__ __forceinline__ float nvfp4_value(
    const unsigned char* packed, int absolute
) {
    const int block = absolute >> 6;
    const int offset = absolute & 63;
    const int sub = offset >> 4;
    const int within = offset & 15;
    const unsigned char* base = packed + block * 36;
    // Every caller walks a row with one contiguous warp: each 16-lane
    // half-warp shares one E4M3 scale and each pair eight lanes apart shares
    // one packed byte. Broadcast those values instead of issuing 16 duplicate
    // scale loads/conversions and two duplicate nibble-byte loads.
    const int lane = threadIdx.x & 31;
    const int half_lane = lane & 15;
    int scale_bits = half_lane == 0 ? (int)base[sub] : 0;
    scale_bits = __shfl_sync(0xffffffffu, scale_bits, lane & 16);
    int byte = (half_lane & 8) == 0
        ? (int)base[4 + sub * 8 + (within & 7)] : 0;
    byte = __shfl_sync(0xffffffffu, byte, lane & ~8);
    const float scale = ue4m3_to_float((unsigned char)scale_bits);
    const int val = (within < 8) ? (byte & 0x0F) : (byte >> 4);
    return scale * fp4_e2m1_to_float(val);
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// NVFP4 for the routed MMQ. Twice an E2M1 code is an integer in 0..12, so a
// sub-block decodes exactly to int8 with half its UE4M3 scale, and the int8
// tensor-core MMQ runs it like any other block format: one launch per role
// and tile instead of a cuBLASLt GEMM (and an operand repack) per expert. A
// 36-byte block is four scale bytes then four 8-byte sub-blocks of 16 values,
// element j of a sub-block in the low nibble of byte j for j < 8 and the high
// nibble of byte j-8 otherwise. 64 values make two Q8 groups: the (6, 1)
// shifts, and each group's two k16 halves are one sub-block each, so the
// decode's low/high scales are exactly NVFP4's per-16 scales. weight_scale_2
// is not in the block: it reaches the kernel as the expert_scales argument.
__device__ const signed char kFp4E2m1x2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// Four bytes of codes, one nibble of each (shift 0 the low, 4 the high),
// as four packed int8 in byte order.
__device__ __forceinline__ int nvfp4_x2_word(const unsigned int bytes, const int shift) {
    return ((int)(unsigned char)kFp4E2m1x2[(bytes >> shift) & 15])
        | ((int)(unsigned char)kFp4E2m1x2[(bytes >> (shift + 8)) & 15] << 8)
        | ((int)(unsigned char)kFp4E2m1x2[(bytes >> (shift + 16)) & 15] << 16)
        | ((int)(unsigned char)kFp4E2m1x2[(bytes >> (shift + 24)) & 15] << 24);
}

__device__ __forceinline__ void nvfp4_q8_decode(
    const unsigned char* row_data, const int linear_group,
    int* words, float* scale_low, float* scale_high) {
    const unsigned char* base = row_data + (linear_group >> 1) * 36;
    const int first = (linear_group & 1) * 2;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        unsigned int low_bytes, high_bytes;
        memcpy(&low_bytes, base + 4 + (first + half) * 8, 4);
        memcpy(&high_bytes, base + 8 + (first + half) * 8, 4);
        words[half * 4 + 0] = nvfp4_x2_word(low_bytes, 0);   // elements 0..3
        words[half * 4 + 1] = nvfp4_x2_word(high_bytes, 0);  // 4..7
        words[half * 4 + 2] = nvfp4_x2_word(low_bytes, 4);   // 8..11
        words[half * 4 + 3] = nvfp4_x2_word(high_bytes, 4);  // 12..15
    }
    *scale_low = 0.5f * ue4m3_to_float(base[first]);
    *scale_high = 0.5f * ue4m3_to_float(base[first + 1]);
}

FLYWEIGHT_Q8_MMQ_ROUTED(nvfp4_q8_mmq_routed, nvfp4_q8_decode, 36, 6, 1)
FLYWEIGHT_Q8_MMQ_ROUTED_SHAPED(nvfp4_q8_mmq_routed_w, nvfp4_q8_decode, 36, 6, 1, FLYWEIGHT_MOE_MMQ_WIDE_TOKEN_FRAGS)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// NVFP4 experts on the decode step's Q8 grouped kernels. The float twins
// (nvfp4_grouped_swiglu / nvfp4_grouped_accumulate) decode one nibble per
// thread per step against f32 activations and ran at ~85 GB/s on the
// Qwen4-35B-A3B NVFP4 decode, 6 ms of a 24 ms token; these decode a 32-value
// group to int8 once (nvfp4_q8_decode, exact: twice an E2M1 code is an
// integer) and take dp4a, as the K-quant stacks do. Stride 144 is four
// 36-byte blocks per 256 values, and q8_weight_row's 32-value tail is half a
// block, 18 bytes. weight_scale_2 rides in the swiglu's role-scale tables.
FLYWEIGHT_Q8_GROUPED_SWIGLU_SCALED(nvfp4_q8_grouped_swiglu, nvfp4_q8_decode, 144)
FLYWEIGHT_Q8_GROUPED_DOWN(nvfp4_q8_grouped_down, nvfp4_q8_decode, 144)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// ---- NVFP4 activations (W4A4) for the routed NVFP4 experts ----------------
// Rows quantized to NVFP4 the way the weights are, so the block-scaled FP4
// tensor cores take both operands as they stand: a per-row FP32 scale
// g = amax / (6 * 448), per 16 values a UE4M3 scale of block_amax / (6 g)
// (at most 448), and E2M1 codes of x / (scale * g) rounded to nearest even.
// A row of `columns` values (a multiple of 16) leaves as codes[row][columns/2]
// -- a 16-value sub-block's 8 bytes hold value j in the low nibble of byte j
// and value j + 8 in the high one, the weights' own layout, so the MMA pairs
// activation and weight values element for element -- scales[row][columns/16]
// and globals[row]. A block whose scale rounds to zero (under 2^-10 of the
// row's peak) quantizes to zero. One warp a row, 256 threads.
extern "C" __global__
void nvfp4_quantize_rows(
    const float* input, unsigned char* codes, unsigned char* scales,
    float* globals, const int rows, const int columns
) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
    if (row >= rows) return;
    const float* in = input + (long long)row * columns;
    const int subs = columns >> 4;
    float peak = 0.0f;
    for (int sub = lane; sub < subs; sub += 32) {
        const float4* source = (const float4*)(in + sub * 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = source[i];
            peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                                     fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    for (int offset = 16; offset; offset >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
    const float global = peak * (1.0f / (6.0f * 448.0f));
    if (lane == 0) globals[row] = global;
    unsigned char* row_codes = codes + (long long)row * (columns >> 1);
    unsigned char* row_scales = scales + (long long)row * subs;
    for (int sub = lane; sub < subs; sub += 32) {
        float v[16];
        const float4* source = (const float4*)(in + sub * 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 q = source[i];
            v[4 * i] = q.x; v[4 * i + 1] = q.y; v[4 * i + 2] = q.z; v[4 * i + 3] = q.w;
        }
        float block_peak = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) block_peak = fmaxf(block_peak, fabsf(v[i]));
        unsigned char scale_code = 0;
        float inverse = 0.0f;
        if (global > 0.0f && block_peak > 0.0f) {
            const __nv_fp8_e4m3 scale(block_peak / (6.0f * global));
            const float decoded = static_cast<float>(scale);
            if (decoded > 0.0f) {
                scale_code = scale.__x;
                inverse = 1.0f / (decoded * global);
            }
        }
        row_scales[sub] = scale_code;
        unsigned int low = 0u, high = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            low |= (unsigned int)fp4x2_e2m1_encode(v[j] * inverse, v[j + 8] * inverse) << (8 * j);
            high |= (unsigned int)fp4x2_e2m1_encode(v[j + 4] * inverse, v[j + 12] * inverse) << (8 * j);
        }
        *(uint2*)(row_codes + sub * 8) = make_uint2(low, high);
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// The routed NVFP4 expert product on the block-scaled FP4 tensor cores
// (mma.m16n8k64 kind::mxf4nvf4, sm_120a / sm_121a only: elsewhere these
// kernels do not exist and the int8 MMQ above runs). The dispatch is the
// routed MMQ's -- blockIdx.y a route block of one expert (32 slots, or 128 for
// the _w kernels), its tokens from `sorted_routes`, slot-major outputs, padded
// slots stored as 0 -- but both operands stay 4-bit: the activations are
// nvfp4_quantize_rows planes, the weights the GGUF blocks in place (four UE4M3
// scales then 32 code bytes per 64 values), and the hardware applies both
// block scales. The epilogue applies the row's FP32 scale and the expert's
// weight_scale_2.
//
// 256 threads: two warps over the slots and four over 128 weight rows, each
// warp 16 (or 64) slots x 32 rows. The _swiglu kernels take 64 gate rows and
// the same 64 up rows, a warp's n-tiles 0-1 gate and 2-3 up for the same 16
// outputs, and leave silu_mul's SwiGLU of the pair. K steps 128 values (two
// NVFP4 blocks) a stage through a cp.async ring; shared rows are padded to 80
// bytes so ldmatrix and the fragment loads are free of bank conflicts.
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define FLYWEIGHT_NVFP4_FP4_MMA 1
// MUST match qwen_nvfp4_fp4_shared_bytes() in v2_mtp_verifier.inc.
#define FLYWEIGHT_NVFP4_FP4_STAGES 3

__device__ __forceinline__ void fp4_mma_m16n8k64(
    float* c, const unsigned* a, const unsigned b0, const unsigned b1,
    const unsigned scale_a, const unsigned scale_b
) {
    const unsigned short zero = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col"
        ".f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(scale_a), "h"(zero), "h"(zero), "r"(scale_b), "h"(zero), "h"(zero));
}

__device__ __forceinline__ void fp4_cp_async16(void* destination, const void* source) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"((unsigned)__cvta_generic_to_shared(destination)), "l"(source));
}
__device__ __forceinline__ void fp4_cp_async8(void* destination, const void* source) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :: "r"((unsigned)__cvta_generic_to_shared(destination)), "l"(source));
}

__device__ __forceinline__ float fp4_routed_swiglu(const float gate, const float up) {
    // silu_mul's arithmetic.
    const float exponential = gate >= 0.0f ? expf(-gate) : expf(gate);
    const float sigmoid = gate >= 0.0f
        ? 1.0f / (1.0f + exponential)
        : exponential / (1.0f + exponential);
    return gate * sigmoid * up;
}

template <int TOKENS, bool SWIGLU>
__device__ __forceinline__ void nvfp4_fp4_routed_impl(
    const unsigned long long* first_ptrs, const unsigned long long* second_ptrs,
    const int* block_experts, const int* sorted_routes,
    const unsigned char* codes, const unsigned char* scales, const float* globals,
    float* outputs, const int input_size, const int output_size, const int top_k,
    const int blocks, const float* first_scales, const float* second_scales
) {
    constexpr int STAGES = FLYWEIGHT_NVFP4_FP4_STAGES;
    constexpr int ROW = 80;                      // 64 code bytes / 72 block bytes, padded
    constexpr int A_CODES = TOKENS * ROW;
    constexpr int A_SCALES = TOKENS * 8;
    constexpr int STAGE = A_CODES + A_SCALES + 128 * ROW;
    constexpr int MT = TOKENS / 32;              // m16 tiles a warp
    extern __shared__ __align__(16) unsigned char fp4_stages[];
    __shared__ int token_of[TOKENS];
    const int columns = SWIGLU ? 64 : 128;
    const int column_base = blockIdx.x * columns;
    const int route_block = blockIdx.y;
    if (column_base >= output_size || route_block >= blocks) return;
    const int expert = block_experts[route_block];
    const int slot_base = route_block * TOKENS;
    const unsigned char* first = (const unsigned char*)first_ptrs[expert];
    const unsigned char* second = SWIGLU ? (const unsigned char*)second_ptrs[expert] : first;
    const long long row_bytes = (long long)(input_size >> 6) * 36;
    const int code_stride = input_size >> 1, scale_stride = input_size >> 4;
    const int k_tiles = input_size >> 7;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const int group = lane >> 2, tig = lane & 3;
    for (int t = threadIdx.x; t < TOKENS; t += blockDim.x) {
        const int route = sorted_routes[slot_base + t];
        token_of[t] = route < 0 ? -1 : top_k > 0 ? route / top_k : slot_base + t;
    }
    __syncthreads();
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
    // One stage: the slots' 128 activation values (64 code bytes, 8 scale
    // bytes; a padded slot is zeros) and the 128 weight rows' two blocks.
    auto load_stage = [&](const int stage, const int k_tile) {
        unsigned char* base = fp4_stages + stage * STAGE;
        for (int i = threadIdx.x; i < TOKENS * 4; i += blockDim.x) {
            const int t = i >> 2, chunk = i & 3;
            unsigned char* destination = base + t * ROW + chunk * 16;
            const int token = token_of[t];
            if (token >= 0)
                fp4_cp_async16(destination, codes + (long long)token * code_stride
                               + k_tile * 64 + chunk * 16);
            else
                *(uint4*)destination = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int t = threadIdx.x; t < TOKENS; t += blockDim.x) {
            unsigned char* destination = base + A_CODES + t * 8;
            const int token = token_of[t];
            if (token >= 0)
                fp4_cp_async8(destination, scales + (long long)token * scale_stride + k_tile * 8);
            else
                *(uint2*)destination = make_uint2(0u, 0u);
        }
        for (int i = threadIdx.x; i < 128 * 9; i += blockDim.x) {
            const int r = i / 9, chunk = i - r * 9;
            const unsigned char* row = SWIGLU
                ? (r < 64 ? first + (long long)(column_base + r) * row_bytes
                          : second + (long long)(column_base + r - 64) * row_bytes)
                : first + (long long)(column_base + r) * row_bytes;
            fp4_cp_async8(base + A_CODES + A_SCALES + r * ROW + chunk * 8,
                          row + (long long)k_tile * 72 + chunk * 8);
        }
    };
    float acc[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][r][i] = 0.0f;
    // ldmatrix rows: lanes 0-7 and 16-23 the tile's slots 0-7, 8-15 and 24-31
    // its slots 8-15; lanes 16-31 the k64 step's second 16 bytes. A slot's
    // block scales come from lanes with tig 0 (slot g) and 1 (slot g + 8).
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_column = (lane >> 4) << 4;
    const int scale_row = ((lane & 1) << 3) | (lane >> 2);
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_tiles) load_stage(s, s);
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2));
        __syncthreads();
        const int next = k_tile + STAGES - 1;
        if (next < k_tiles) load_stage(next % STAGES, next);
        asm volatile("cp.async.commit_group;\n" ::);
        const unsigned char* a_codes = fp4_stages + (k_tile % STAGES) * STAGE;
        const unsigned char* a_scales = a_codes + A_CODES;
        const unsigned char* b_rows = a_scales + A_SCALES;
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            unsigned b0[4], b1[4], b_scale[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int n = SWIGLU
                    ? (r >> 1) * 64 + warp_n * 16 + (r & 1) * 8 + group
                    : warp_n * 32 + r * 8 + group;
                const unsigned char* block = b_rows + n * ROW + step * 36;
                // UE4M3 has no sign: bit 7 is dropped, and 0x7f (NaN to the
                // hardware) is taken as 0, as ue4m3_to_float decodes it.
                const unsigned raw = *(const unsigned*)block & 0x7f7f7f7fu;
                b_scale[r] = raw & ~__vcmpeq4(raw, 0x7f7f7f7fu);
                b0[r] = *(const unsigned*)(block + 4 + 4 * tig);
                b1[r] = *(const unsigned*)(block + 20 + 4 * tig);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int row = warp_m * (TOKENS / 2) + mt * 16;
                unsigned a[4];
                const unsigned address = (unsigned)__cvta_generic_to_shared(
                    a_codes + (row + a_row) * ROW + step * 32 + a_column);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(address));
                const unsigned a_scale =
                    *(const unsigned*)(a_scales + (row + scale_row) * 8 + 4 * step);
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    fp4_mma_m16n8k64(acc[mt][r], a, b0[r], b1[r], a_scale, b_scale[r]);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    const float first_scale = first_scales ? first_scales[expert] : 1.0f;
    const float second_scale = SWIGLU && second_scales ? second_scales[expert] : 1.0f;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = warp_m * (TOKENS / 2) + mt * 16 + group + 8 * h;
            const int token = token_of[t];
            const float global = token >= 0 ? globals[token] : 0.0f;
            float* out = outputs + (long long)(slot_base + t) * output_size;
            if (SWIGLU) {
                const float gate_factor = global * first_scale;
                const float up_factor = global * second_scale;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int c = column_base + warp_n * 16 + r * 8 + 2 * tig;
                    *(float2*)(out + c) = token >= 0
                        ? make_float2(
                            fp4_routed_swiglu(acc[mt][r][2 * h] * gate_factor,
                                              acc[mt][r + 2][2 * h] * up_factor),
                            fp4_routed_swiglu(acc[mt][r][2 * h + 1] * gate_factor,
                                              acc[mt][r + 2][2 * h + 1] * up_factor))
                        : make_float2(0.0f, 0.0f);
                }
            } else {
                const float factor = global * first_scale;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int c = column_base + warp_n * 32 + r * 8 + 2 * tig;
                    *(float2*)(out + c) = token >= 0
                        ? make_float2(acc[mt][r][2 * h] * factor, acc[mt][r][2 * h + 1] * factor)
                        : make_float2(0.0f, 0.0f);
                }
            }
        }
}

#define FLYWEIGHT_NVFP4_FP4_ROUTED(name, tokens, swiglu)                        \
extern "C" __global__ __launch_bounds__(256, 1)                                 \
void name(                                                                      \
    const unsigned long long* first_ptrs, const unsigned long long* second_ptrs,\
    const int* block_experts, const int* sorted_routes,                         \
    const unsigned char* codes, const unsigned char* scales,                    \
    const float* globals, float* outputs, const int input_size,                 \
    const int output_size, const int top_k, const int blocks,                   \
    const float* first_scales, const float* second_scales                       \
) {                                                                             \
    nvfp4_fp4_routed_impl<tokens, swiglu>(first_ptrs, second_ptrs,              \
        block_experts, sorted_routes, codes, scales, globals, outputs,          \
        input_size, output_size, top_k, blocks, first_scales, second_scales);   \
}
FLYWEIGHT_NVFP4_FP4_ROUTED(nvfp4_fp4_routed, 32, false)
FLYWEIGHT_NVFP4_FP4_ROUTED(nvfp4_fp4_routed_w, 128, false)
FLYWEIGHT_NVFP4_FP4_ROUTED(nvfp4_fp4_routed_swiglu, 32, true)
FLYWEIGHT_NVFP4_FP4_ROUTED(nvfp4_fp4_routed_swiglu_w, 128, true)
#endif

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// cuBLASLt's block-scaled FP4 Tensor Core path consumes E2M1 values and
// UE4M3 scales in separate arrays. GGUF type 40 interleaves four scales with
// 32 value bytes for every 64 weights, so split it on-device before GEMM.
// Scale factors use the 128x4 tiled layout required by
// CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3.
__device__ __forceinline__ unsigned long long nvfp4_scale_offset(
    int outer, int inner, int inner_scales
) {
    const int outer_tile = outer >> 7;
    const int inner_tile = inner >> 2;
    const int outer_in_tile = outer & 127;
    const unsigned long long tile =
        (unsigned long long)(outer_tile * ((inner_scales + 3) >> 2) + inner_tile);
    return tile * 512ull
        + (unsigned long long)(outer_in_tile & 31) * 16ull
        + (unsigned long long)(outer_in_tile >> 5) * 4ull
        + (unsigned long long)(inner & 3);
}

// GGUF stores each 16-value sub-block as eight bytes pairing lanes (i, i+8).
// CUDA FP4 GEMM operands instead store adjacent values in each byte: (2i,2i+1).
// Reorder the nibbles while separating GGUF's four leading scale bytes.
__device__ __forceinline__ void nvfp4_copy_gguf_values_cublaslt(
    const unsigned char* source,
    unsigned char* destination
) {
    for (int sub = 0; sub < 4; ++sub) {
        const unsigned char* packed = source + 4 + sub * 8;
        for (int pair = 0; pair < 8; ++pair) {
            const int first_index = pair * 2;
            const int second_index = first_index + 1;
            const unsigned char first_byte = packed[first_index & 7];
            const unsigned char second_byte = packed[second_index & 7];
            const unsigned char first = first_index < 8
                ? first_byte & 0x0f : first_byte >> 4;
            const unsigned char second = second_index < 8
                ? second_byte & 0x0f : second_byte >> 4;
            destination[sub * 8 + pair] =
                static_cast<unsigned char>(first | (second << 4));
        }
    }
}

extern "C" __global__
void nvfp4_repack_cublaslt(
    const unsigned char* gguf,
    unsigned char* values,
    unsigned char* scales,
    const int rows,
    const int columns
) {
    const int blocks_per_row = columns >> 6;
    const int block_count = rows * blocks_per_row;
    for (int block = blockIdx.x * blockDim.x + threadIdx.x;
         block < block_count; block += blockDim.x * gridDim.x) {
        const int row = block / blocks_per_row;
        const int column_block = block - row * blocks_per_row;
        const unsigned char* source = gguf + (unsigned long long)block * 36ull;
        unsigned char* destination =
            values + (unsigned long long)row * (columns >> 1)
            + (unsigned long long)column_block * 32ull;
        nvfp4_copy_gguf_values_cublaslt(source, destination);
        const int inner_scales = columns >> 4;
        for (int sub = 0; sub < 4; ++sub) {
            const int inner = column_block * 4 + sub;
            scales[nvfp4_scale_offset(row, inner, inner_scales)] = source[sub];
        }
    }
}

extern "C" __global__
void nvfp4_quantize_cublaslt(
    const float* input,
    unsigned char* values,
    unsigned char* scales,
    const int rows,
    const int columns
) {
    const int scaled_block = blockIdx.x;
    const int blocks_per_row = columns >> 4;
    const int row = scaled_block / blocks_per_row;
    const int inner = scaled_block - row * blocks_per_row;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    float value = lane < 16
        ? input[(unsigned long long)row * columns + inner * 16 + lane] : 0.0f;
    float maximum = fabsf(value);
    for (int offset = 16; offset; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
    maximum = __shfl_sync(0xffffffff, maximum, 0);

    unsigned int scale_code = 0;
    float quant_scale = 1.0f;
    if (lane == 0 && maximum > 0.0f) {
        __nv_fp8_e4m3 encoded(maximum * (1.0f / 6.0f));
        scale_code = encoded.__x;
        quant_scale = static_cast<float>(encoded);
        if (quant_scale == 0.0f) {
            scale_code = 1;
            __nv_fp8_e4m3 smallest;
            smallest.__x = 1;
            quant_scale = static_cast<float>(smallest);
        }
    }
    scale_code = __shfl_sync(0xffffffff, scale_code, 0);
    quant_scale = __shfl_sync(0xffffffff, quant_scale, 0);
    if (lane == 0)
        scales[nvfp4_scale_offset(row, inner, blocks_per_row)] =
            static_cast<unsigned char>(scale_code);

    if (lane < 8) {
        const float first = input[
            (unsigned long long)row * columns + inner * 16 + lane * 2];
        const float second = input[
            (unsigned long long)row * columns + inner * 16 + lane * 2 + 1];
        const float inverse = scale_code ? 1.0f / quant_scale : 0.0f;
        values[(unsigned long long)row * (columns >> 1) + inner * 8 + lane] =
            fp4x2_e2m1_encode(first * inverse, second * inverse);
    }
}

// Stack routed gate matrices followed by routed up matrices into one tall
// matrix. A single M=(2*experts*intermediate), N=1 Tensor Core GEMM then
// replaces sixteen independent matvec launches for the usual top-8 route.
extern "C" __global__
void nvfp4_repack_stacked_moe_cublaslt(
    const unsigned long long* gate_ptrs,
    const unsigned long long* up_ptrs,
    unsigned char* values,
    unsigned char* scales,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int rows = 2 * experts * output_size;
    const int blocks_per_row = input_size >> 6;
    const int block_count = rows * blocks_per_row;
    for (int block = blockIdx.x * blockDim.x + threadIdx.x;
         block < block_count; block += blockDim.x * gridDim.x) {
        const int stacked_row = block / blocks_per_row;
        const int column_block = block - stacked_row * blocks_per_row;
        const int matrix = stacked_row / output_size;
        const int row = stacked_row - matrix * output_size;
        const int expert = matrix < experts ? matrix : matrix - experts;
        const unsigned char* source_matrix = reinterpret_cast<const unsigned char*>(
            matrix < experts ? gate_ptrs[expert] : up_ptrs[expert]);
        const unsigned char* source = source_matrix
            + ((unsigned long long)row * blocks_per_row + column_block) * 36ull;
        unsigned char* destination = values
            + (unsigned long long)stacked_row * (input_size >> 1)
            + (unsigned long long)column_block * 32ull;
        nvfp4_copy_gguf_values_cublaslt(source, destination);
        const int inner_scales = input_size >> 4;
        for (int sub = 0; sub < 4; ++sub) {
            const int inner = column_block * 4 + sub;
            scales[nvfp4_scale_offset(
                stacked_row, inner, inner_scales)] = source[sub];
        }
    }
}

extern "C" __global__
void nvfp4_stacked_moe_swiglu(
    const float* projected,
    float* activated,
    const int output_size,
    const int experts,
    const float* gate_scales,
    const float* up_scales,
    const float* down_scales
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int elements = experts * output_size;
    if (index >= elements) return;
    const int expert = index / output_size;
    float gate = projected[index];
    float up = projected[elements + index];
    if (gate_scales) gate *= gate_scales[expert];
    if (up_scales) {
        const float down_scale = down_scales ? down_scales[expert] : 1.0f;
        up *= down_scale != 0.0f
            ? up_scales[expert] / down_scale : up_scales[expert];
    }
    activated[index] =
        (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}

// Persistent-cache variant. The grouped gate/up GEMM has
// [experts*2*output_size,16] column-major output. Only column zero is consumed
// by single-token decode.
extern "C" __global__
void nvfp4_persistent_moe_swiglu(
    const float* projected,
    float* activated,
    const int output_size,
    const int experts,
    const float* gate_scales,
    const float* up_scales,
    const float* down_scales,
    const int grouped_layout
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int elements = experts * output_size;
    if (index >= elements) return;
    const int expert = index / output_size;
    const int row = index - expert * output_size;
    const float* expert_projected = projected +
        (unsigned long long)expert * 2ull * output_size *
            (grouped_layout ? 1ull : 16ull);
    float gate = expert_projected[row];
    float up = expert_projected[output_size + row];
    if (gate_scales) gate *= gate_scales[expert];
    if (up_scales) {
        const float down_scale = down_scales ? down_scales[expert] : 1.0f;
        up *= down_scale != 0.0f
            ? up_scales[expert] / down_scale : up_scales[expert];
    }
    activated[index] =
        (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}

extern "C" __global__
void nvfp4_concat_native_gate_up_cublaslt(
    const unsigned long long* native_ptrs,
    unsigned char* values,
    unsigned char* scales,
    const unsigned long long value_bytes,
    const unsigned long long scale_bytes,
    const int experts
) {
    const unsigned long long value_total = value_bytes * experts;
    const unsigned long long scale_total = scale_bytes * experts;
    const unsigned long long count =
        value_total > scale_total ? value_total : scale_total;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < count;
         index += (unsigned long long)blockDim.x * gridDim.x) {
        if (index < value_total) {
            const int expert = (int)(index / value_bytes);
            const unsigned long long offset =
                index - (unsigned long long)expert * value_bytes;
            const unsigned char* source =
                reinterpret_cast<const unsigned char*>(native_ptrs[expert]);
            values[index] = source[offset];
        }
        if (index < scale_total) {
            const int expert = (int)(index / scale_bytes);
            const unsigned long long offset =
                index - (unsigned long long)expert * scale_bytes;
            const unsigned char* source =
                reinterpret_cast<const unsigned char*>(native_ptrs[expert])
                + value_bytes;
            scales[index] = source[offset];
        }
    }
}

extern "C" __global__
void nvfp4_concat_native_down_cublaslt(
    const unsigned long long* native_ptrs,
    unsigned char* values,
    unsigned char* scales,
    const int input_size,
    const int output_size,
    const int experts,
    const unsigned long long down_offset,
    const unsigned long long down_scale_offset
) {
    const int source_value_bytes = input_size >> 1;
    const int combined_value_bytes = experts * source_value_bytes;
    const unsigned long long value_count =
        (unsigned long long)output_size * combined_value_bytes;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < value_count;
         index += (unsigned long long)blockDim.x * gridDim.x) {
        const int row = (int)(index / combined_value_bytes);
        const int combined = (int)(index -
            (unsigned long long)row * combined_value_bytes);
        const int expert = combined / source_value_bytes;
        const int offset = combined - expert * source_value_bytes;
        const unsigned char* source =
            reinterpret_cast<const unsigned char*>(native_ptrs[expert])
            + down_offset;
        values[index] =
            source[(unsigned long long)row * source_value_bytes + offset];
    }
    const int source_inner_scales = input_size >> 4;
    const int combined_inner_scales = experts * source_inner_scales;
    const unsigned long long scale_count =
        (unsigned long long)output_size * combined_inner_scales;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < scale_count;
         index += (unsigned long long)blockDim.x * gridDim.x) {
        const int row = (int)(index / combined_inner_scales);
        const int combined = (int)(index -
            (unsigned long long)row * combined_inner_scales);
        const int expert = combined / source_inner_scales;
        const int inner = combined - expert * source_inner_scales;
        const unsigned char* source =
            reinterpret_cast<const unsigned char*>(native_ptrs[expert])
            + down_scale_offset;
        scales[nvfp4_scale_offset(row, combined, combined_inner_scales)] =
            source[nvfp4_scale_offset(row, inner, source_inner_scales)];
    }
}

extern "C" __global__
void nvfp4_validate_stacked_projection(
    const unsigned long long* gate_ptrs,
    const unsigned long long* up_ptrs,
    const float* input,
    const float* projected,
    float* stats,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int index = blockIdx.x;
    const int elements = experts * output_size;
    if (index >= 2 * elements) return;
    const int expert = index < elements
        ? index / output_size : (index - elements) / output_size;
    const int row = index % output_size;
    const unsigned char* packed = reinterpret_cast<const unsigned char*>(
        index < elements ? gate_ptrs[expert] : up_ptrs[expert]);
    float reference = 0.0f;
    for (int column = threadIdx.x; column < input_size; column += blockDim.x)
        reference += nvfp4_value(packed, row * input_size + column)
            * input[column];
    reference = block_reduce_sum(reference);
    if (threadIdx.x == 0) {
        const float actual = projected[index];
        atomicMax(reinterpret_cast<unsigned int*>(stats),
                  __float_as_uint(fabsf(reference)));
        atomicMax(reinterpret_cast<unsigned int*>(stats + 1),
                  __float_as_uint(fabsf(actual)));
        atomicMax(reinterpret_cast<unsigned int*>(stats + 2),
                  __float_as_uint(fabsf(reference - actual)));
        if (index == 0) {
            stats[3] = reference;
            stats[4] = actual;
        }
    }
}

// Tensor Core FP4 heuristics require an aligned N dimension. Materialize a
// 16-row activation matrix with the real token in row zero and zero padding in
// the other rows. Column zero of the GEMM result remains the desired matvec.
extern "C" __global__
void nvfp4_quantize_broadcast16_cublaslt(
    const float* input,
    unsigned char* values,
    unsigned char* scales,
    const int columns
) {
    const int blocks_per_row = columns >> 4;
    const int scaled_block = blockIdx.x;
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(    const int row = scaled_block / blocks_per_row;
    const int inner = scaled_block - row * blocks_per_row;
    if (row >= 16) return;
    const int lane = threadIdx.x & 31;
    const float value = row == 0 && lane < 16
        ? input[inner * 16 + lane] : 0.0f;
    float maximum = fabsf(value);
    for (int offset = 16; offset; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
    maximum = __shfl_sync(0xffffffff, maximum, 0);
    unsigned int scale_code = 0;
    float quant_scale = 1.0f;
    if (lane == 0 && maximum > 0.0f) {
        __nv_fp8_e4m3 encoded(maximum * (1.0f / 6.0f));
        scale_code = encoded.__x;
        quant_scale = static_cast<float>(encoded);
        if (quant_scale == 0.0f) {
            scale_code = 1;
            __nv_fp8_e4m3 smallest;
            smallest.__x = 1;
            quant_scale = static_cast<float>(smallest);
        }
    }
    scale_code = __shfl_sync(0xffffffff, scale_code, 0);
    quant_scale = __shfl_sync(0xffffffff, quant_scale, 0);
    if (lane == 0)
        scales[nvfp4_scale_offset(row, inner, blocks_per_row)] =
            static_cast<unsigned char>(scale_code);
    if (lane < 8) {
        const float inverse = scale_code ? 1.0f / quant_scale : 0.0f;
        const float first = row == 0 ? input[inner * 16 + lane * 2] : 0.0f;
        const float second =
            row == 0 ? input[inner * 16 + lane * 2 + 1] : 0.0f;
        values[(unsigned long long)row * (columns >> 1) + inner * 8 + lane] =
            fp4x2_e2m1_encode(first * inverse, second * inverse);
    }
}

// Concatenate each routed down matrix along K. Multiplying that matrix by the
// concatenated, route-weighted expert activations produces the final weighted
// expert sum directly, without an E-way post-GEMM reduction.
extern "C" __global__
void nvfp4_repack_concat_down_cublaslt(
    const unsigned long long* down_ptrs,
    unsigned char* values,
    unsigned char* scales,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int source_blocks_per_row = input_size >> 6;
    const int blocks_per_row = experts * source_blocks_per_row;
    const int block_count = output_size * blocks_per_row;
    const int combined_input = experts * input_size;
    for (int block = blockIdx.x * blockDim.x + threadIdx.x;
         block < block_count; block += blockDim.x * gridDim.x) {
        const int row = block / blocks_per_row;
        const int combined_block = block - row * blocks_per_row;
        const int expert = combined_block / source_blocks_per_row;
        const int column_block =
            combined_block - expert * source_blocks_per_row;
        const unsigned char* source_matrix =
            reinterpret_cast<const unsigned char*>(down_ptrs[expert]);
        const unsigned char* source = source_matrix
            + ((unsigned long long)row * source_blocks_per_row + column_block)
                * 36ull;
        unsigned char* destination = values
            + (unsigned long long)row * (combined_input >> 1)
            + (unsigned long long)combined_block * 32ull;
        nvfp4_copy_gguf_values_cublaslt(source, destination);
        const int inner_scales = combined_input >> 4;
        for (int sub = 0; sub < 4; ++sub) {
            const int inner = combined_block * 4 + sub;
            scales[nvfp4_scale_offset(row, inner, inner_scales)] = source[sub];
        }
    }
}

extern "C" __global__
void nvfp4_quantize_weighted_moe_cublaslt(
    const float* activated,
    const float* weights,
    const float* down_scales,
    unsigned char* values,
    unsigned char* scales,
    const int input_size,
    const int experts
) {
    // Per-expert down scales are around 3e-5, below UE4M3's minimum subnormal
    // once folded into the activation's per-16 scale. Shift them into the
    // representable range here; the GEMM alpha applies the exact reciprocal.
    constexpr float down_scale_compensation = 32768.0f;
    const int scaled_block = blockIdx.x;
    const int blocks_per_expert = input_size >> 4;
    const int blocks_per_row = experts * blocks_per_expert;
    const int row = scaled_block / blocks_per_row;
    const int row_block = scaled_block - row * blocks_per_row;
    const int expert = row_block / blocks_per_expert;
    const int expert_block = row_block - expert * blocks_per_expert;
    if (row >= 16 || expert >= experts) return;
    const int lane = threadIdx.x & 31;
    const int base = expert * input_size + expert_block * 16;
    const float route_weight =
        weights[expert] * (down_scales ? down_scales[expert] : 1.0f)
        * down_scale_compensation;
    float value = row == 0 && lane < 16
        ? activated[base + lane] * route_weight : 0.0f;
    float maximum = fabsf(value);
    for (int offset = 16; offset; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
    maximum = __shfl_sync(0xffffffff, maximum, 0);
    unsigned int scale_code = 0;
    float quant_scale = 1.0f;
    if (lane == 0 && maximum > 0.0f) {
        __nv_fp8_e4m3 encoded(maximum * (1.0f / 6.0f));
        scale_code = encoded.__x;
        quant_scale = static_cast<float>(encoded);
        if (quant_scale == 0.0f) {
            scale_code = 1;
            __nv_fp8_e4m3 smallest;
            smallest.__x = 1;
            quant_scale = static_cast<float>(smallest);
        }
    }
    scale_code = __shfl_sync(0xffffffff, scale_code, 0);
    quant_scale = __shfl_sync(0xffffffff, quant_scale, 0);
    const int inner = expert * blocks_per_expert + expert_block;
    if (lane == 0)
        scales[nvfp4_scale_offset(
            row, inner, experts * blocks_per_expert)] =
            static_cast<unsigned char>(scale_code);
    if (lane < 8) {
        const float inverse = scale_code ? 1.0f / quant_scale : 0.0f;
        const float first = row == 0
            ? activated[base + lane * 2] * route_weight : 0.0f;
        const float second = row == 0
            ? activated[base + lane * 2 + 1] * route_weight : 0.0f;
        values[(unsigned long long)row * (experts * input_size >> 1)
               + expert * (input_size >> 1) + expert_block * 8 + lane] =
                   fp4x2_e2m1_encode(first * inverse, second * inverse);
    }
}

extern "C" __global__
void nvfp4_moe_add_first_column(
    const float* matrix,
    float* output,
    const int elements
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elements) output[index] += matrix[index];
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// GGML MXFP4 (type 39) is E2M1 nibbles with one E8M0 scale per 32 values.
// Its codebook is the E2M1 codebook doubled and its scale is 2^(e-128), which
// is the same number as a hardware E2M1 times a UE8M0 scale 2^(e-127). The
// nibble bits can therefore be handed to the FP4 tensor cores once they are
// reordered into adjacent pairs. sm_120 cuBLAS accepts that GEMM only as
// VEC16_UE4M3, so each 32-wide scale is stored twice, once per 16 values, as
// the nearest in-range UE4M3 power of two. Byte 0 of a block is the scale.
// Bytes 1..16 hold element i in the low nibble and element i+16 in the high.
__device__ __forceinline__ void mxfp4_copy_gguf_values_cublaslt(
    const unsigned char* nibbles, unsigned char* destination
) {
    for (int pair = 0; pair < 8; ++pair) {
        const unsigned char first = nibbles[pair * 2] & 0x0f;
        const unsigned char second = nibbles[pair * 2 + 1] & 0x0f;
        destination[pair] = (unsigned char)(first | (second << 4));
        const unsigned char high_first = nibbles[pair * 2] >> 4;
        const unsigned char high_second = nibbles[pair * 2 + 1] >> 4;
        destination[8 + pair] =
            (unsigned char)(high_first | (high_second << 4));
    }
}

// UE8M0 byte e means 2^(e-127). UE4M3 holds powers of two from 2^-9 to 2^7.
__device__ __forceinline__ unsigned char mxfp4_ue8m0_as_ue4m3(
    unsigned char ue8m0
) {
    if (ue8m0 == 0) return 0;
    int power = (int)ue8m0 - 127;
    if (power > 7) power = 7;
    if (power < -9) return 0;
    __nv_fp8_e4m3 encoded(ldexpf(1.0f, power));
    return encoded.__x;
}

__device__ __forceinline__ void mxfp4_store_split_scales(
    unsigned char* scales, int outer, int block32, int inner_scales,
    unsigned char ue8m0
) {
    const unsigned char encoded = mxfp4_ue8m0_as_ue4m3(ue8m0);
    const int inner = block32 << 1;
    scales[nvfp4_scale_offset(outer, inner, inner_scales)] = encoded;
    scales[nvfp4_scale_offset(outer, inner + 1, inner_scales)] = encoded;
}

extern "C" __global__
void mxfp4_repack_stacked_moe_cublaslt(
    const unsigned long long* gate_ptrs,
    const unsigned long long* up_ptrs,
    unsigned char* values,
    unsigned char* scales,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int rows = 2 * experts * output_size;
    const int blocks_per_row = input_size >> 5;
    const int block_count = rows * blocks_per_row;
    for (int block = blockIdx.x * blockDim.x + threadIdx.x;
         block < block_count; block += blockDim.x * gridDim.x) {
        const int stacked_row = block / blocks_per_row;
        const int column_block = block - stacked_row * blocks_per_row;
        const int matrix = stacked_row / output_size;
        const int row = stacked_row - matrix * output_size;
        const int expert = matrix < experts ? matrix : matrix - experts;
        const unsigned char* source_matrix = (const unsigned char*)(
            matrix < experts ? gate_ptrs[expert] : up_ptrs[expert]);
        const unsigned char* source = source_matrix
            + ((unsigned long long)row * blocks_per_row + column_block) * 17ull;
        unsigned char* destination = values
            + (unsigned long long)stacked_row * (input_size >> 1)
            + (unsigned long long)column_block * 16ull;
        mxfp4_copy_gguf_values_cublaslt(source + 1, destination);
        mxfp4_store_split_scales(
            scales, stacked_row, column_block, input_size >> 4, source[0]);
    }
}

extern "C" __global__
void mxfp4_stacked_moe_swiglu(
    const float* projected,
    float* activated,
    const int output_size,
    const int experts,
    const float limit
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int elements = experts * output_size;
    if (index >= elements) return;
    float gate = fminf(fmaxf(projected[index], -limit), limit);
    float up = fminf(fmaxf(projected[elements + index], -limit), limit);
    activated[index] = (gate / (1.0f + expf(-gate))) * up;
}

extern "C" __global__
void mxfp4_repack_concat_down_cublaslt(
    const unsigned long long* down_ptrs,
    unsigned char* values,
    unsigned char* scales,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int source_blocks_per_row = input_size >> 5;
    const int blocks_per_row = experts * source_blocks_per_row;
    const int block_count = output_size * blocks_per_row;
    const int combined_input = experts * input_size;
    for (int block = blockIdx.x * blockDim.x + threadIdx.x;
         block < block_count; block += blockDim.x * gridDim.x) {
        const int row = block / blocks_per_row;
        const int combined_block = block - row * blocks_per_row;
        const int expert = combined_block / source_blocks_per_row;
        const int column_block =
            combined_block - expert * source_blocks_per_row;
        const unsigned char* source_matrix =
            (const unsigned char*)down_ptrs[expert];
        const unsigned char* source = source_matrix
            + ((unsigned long long)row * source_blocks_per_row + column_block)
                * 17ull;
        unsigned char* destination = values
            + (unsigned long long)row * (combined_input >> 1)
            + (unsigned long long)combined_block * 16ull;
        mxfp4_copy_gguf_values_cublaslt(source + 1, destination);
        mxfp4_store_split_scales(
            scales, row, combined_block, combined_input >> 4, source[0]);
    }
}

// Route weight only. MXFP4 down scales already live in the weight tensor, so
// the NVFP4 32768 shift is not applied here and the GEMM alpha stays 1.
extern "C" __global__
void mxfp4_quantize_weighted_moe_cublaslt(
    const float* activated,
    const float* weights,
    unsigned char* values,
    unsigned char* scales,
    const int input_size,
    const int experts
) {
    const int scaled_block = blockIdx.x;
    const int blocks_per_expert = input_size >> 4;
    const int blocks_per_row = experts * blocks_per_expert;
    const int row = scaled_block / blocks_per_row;
    const int row_block = scaled_block - row * blocks_per_row;
    const int expert = row_block / blocks_per_expert;
    const int expert_block = row_block - expert * blocks_per_expert;
    if (row >= 16 || expert >= experts) return;
    const int lane = threadIdx.x & 31;
    const int base = expert * input_size + expert_block * 16;
    const float route_weight = weights[expert];
    float value = row == 0 && lane < 16
        ? activated[base + lane] * route_weight : 0.0f;
    float maximum = fabsf(value);
    for (int offset = 16; offset; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
    maximum = __shfl_sync(0xffffffff, maximum, 0);
    unsigned int scale_code = 0;
    float quant_scale = 1.0f;
    if (lane == 0 && maximum > 0.0f) {
        __nv_fp8_e4m3 encoded(maximum * (1.0f / 6.0f));
        scale_code = encoded.__x;
        quant_scale = static_cast<float>(encoded);
        if (quant_scale == 0.0f) {
            scale_code = 1;
            __nv_fp8_e4m3 smallest;
            smallest.__x = 1;
            quant_scale = static_cast<float>(smallest);
        }
    }
    scale_code = __shfl_sync(0xffffffff, scale_code, 0);
    quant_scale = __shfl_sync(0xffffffff, quant_scale, 0);
    if (lane == 0)
        scales[nvfp4_scale_offset(row, row_block, blocks_per_row)] =
            (unsigned char)scale_code;
    if (lane < 8) {
        const float inverse = scale_code ? 1.0f / quant_scale : 0.0f;
        const float first = row == 0
            ? activated[base + lane * 2] * route_weight : 0.0f;
        const float second = row == 0
            ? activated[base + lane * 2 + 1] * route_weight : 0.0f;
        values[(unsigned long long)row * (experts * input_size >> 1)
               + expert * (input_size >> 1) + expert_block * 8 + lane] =
            fp4x2_e2m1_encode(first * inverse, second * inverse);
    }
}

extern "C" __global__
void nvfp4_validate_down_projection(
    const unsigned long long* down_ptrs,
    const float* activated,
    const float* weights,
    const float* down_scales,
    const float* projected,
    float* stats,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float reference = 0.0f;
    for (int column = threadIdx.x; column < input_size; column += blockDim.x) {
        for (int expert = 0; expert < experts; ++expert) {
            const unsigned char* packed =
                reinterpret_cast<const unsigned char*>(down_ptrs[expert]);
            reference += weights[expert] * down_scales[expert]
                * nvfp4_value(packed, row * input_size + column)
                * activated[expert * input_size + column];
        }
    }
    reference = block_reduce_sum(reference);
    if (threadIdx.x == 0) {
        const float actual = projected[row];
        atomicMax(reinterpret_cast<unsigned int*>(stats),
                  __float_as_uint(fabsf(reference)));
        atomicMax(reinterpret_cast<unsigned int*>(stats + 1),
                  __float_as_uint(fabsf(actual)));
        atomicMax(reinterpret_cast<unsigned int*>(stats + 2),
                  __float_as_uint(fabsf(reference - actual)));
        if (row == 0) {
            stats[3] = reference;
            stats[4] = actual;
        }
    }
}

extern "C" __global__
void nvfp4_matvec_transposed(
    const unsigned char* packed, const float* vector, float* output,
    const int input_size, const int output_size, const float scale
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x)
        partial += nvfp4_value(packed, row * input_size + input) * vector[input];
    partial = block_reduce_sum(partial);
    // `scale` is the tensor's weight_scale_2. It cannot be folded into the E4M3
    // block scales: it runs ~3e-5, far under E4M3's smallest subnormal (2^-9),
    // so folding would flush most blocks to zero. Apply it in f32 instead.
    if (threadIdx.x == 0) output[row] = partial * scale;
}

// Warp per row, eight rows per block -- the shape every dense matvec here
// uses. The block-per-row form above keeps the shared-expert launch sites
// working; this one serves the dense projections of an all-NVFP4 checkpoint,
// where a 256-thread block reduction per row was measured 17% off the whole
// decode. nvfp4_value's shuffle broadcasts want contiguous lanes on
// contiguous elements, which the lane-strided walk provides.
extern "C" __global__
void nvfp4_matvec_transposed_warp(
    const unsigned char* packed, const float* vector, float* output,
    const int input_size, const int output_size, const float scale
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= output_size) return;
    // One whole 16-element sub-block per lane per step: the scale is decoded
    // once per 16 values instead of once per value, and no cross-lane
    // broadcast is needed at all. nvfp4_value's shuffle form costs two
    // __shfl_sync per element, which made the naive walk ALU-bound -- dense
    // NVFP4 measured slower than the 1.89x-larger Q8_0 copy it replaced.
    const int subblocks = input_size >> 4;
    const long long row_blocks = (long long)row * (input_size >> 6);
    float partial = 0.0f;
    for (int sb = lane; sb < subblocks; sb += 32) {
        const unsigned char* base = packed + (row_blocks + (sb >> 2)) * 36;
        const int sub = sb & 3;
        const float block_scale = ue4m3_to_float(base[sub]);
        const float* v = vector + sb * 16;
        // A 36-byte block keeps its nibble bytes 4-aligned (36 = 4 mod 8, and
        // the arena base is 16-aligned), so the eight data bytes are two u32
        // loads; the 16 vector floats are four float4 loads.
        const unsigned int lo =
            *(const unsigned int*)(base + 4 + sub * 8);
        const unsigned int hi =
            *(const unsigned int*)(base + 8 + sub * 8);
        const float4 v0 = *(const float4*)(v);
        const float4 v1 = *(const float4*)(v + 4);
        const float4 v2 = *(const float4*)(v + 8);
        const float4 v3 = *(const float4*)(v + 12);
        float acc = 0.0f;
        acc += fp4_e2m1_to_float((int)(lo       ) & 15) * v0.x;
        acc += fp4_e2m1_to_float((int)(lo >>  8 ) & 15) * v0.y;
        acc += fp4_e2m1_to_float((int)(lo >> 16 ) & 15) * v0.z;
        acc += fp4_e2m1_to_float((int)(lo >> 24 ) & 15) * v0.w;
        acc += fp4_e2m1_to_float((int)(hi       ) & 15) * v1.x;
        acc += fp4_e2m1_to_float((int)(hi >>  8 ) & 15) * v1.y;
        acc += fp4_e2m1_to_float((int)(hi >> 16 ) & 15) * v1.z;
        acc += fp4_e2m1_to_float((int)(hi >> 24 ) & 15) * v1.w;
        acc += fp4_e2m1_to_float((int)(lo >>  4 ) & 15) * v2.x;
        acc += fp4_e2m1_to_float((int)(lo >> 12 ) & 15) * v2.y;
        acc += fp4_e2m1_to_float((int)(lo >> 20 ) & 15) * v2.z;
        acc += fp4_e2m1_to_float((int)(lo >> 28 ) & 15) * v2.w;
        acc += fp4_e2m1_to_float((int)(hi >>  4 ) & 15) * v3.x;
        acc += fp4_e2m1_to_float((int)(hi >> 12 ) & 15) * v3.y;
        acc += fp4_e2m1_to_float((int)(hi >> 20 ) & 15) * v3.z;
        acc += fp4_e2m1_to_float((int)(hi >> 28 ) & 15) * v3.w;
        partial += block_scale * acc;
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0) output[row] = partial * scale;
}

extern "C" __global__
void nvfp4_swiglu_transposed(
    const unsigned char* gate_packed,
    const unsigned char* up_packed,
    const float* vector,
    float* activated,
    const int input_size,
    const int output_size,
    const float gate_scale,
    const float up_scale
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float gate = 0.0f;
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const float value = vector[input];
        const int absolute = row * input_size + input;
        gate += nvfp4_value(gate_packed, absolute) * value;
        up += nvfp4_value(up_packed, absolute) * value;
    }
    gate = block_reduce_sum(gate);
    up = block_reduce_sum(up);
    // The scales must be applied before SiLU: the gate path is non-linear, so
    // they cannot be deferred to the down projection the way a plain factor can.
    gate *= gate_scale;
    up *= up_scale;
    if (threadIdx.x == 0)
        activated[row] = (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}

extern "C" __global__
void nvfp4_matmul_rows(
    const unsigned char* packed,
    const float* input,
    float* output,
    const int input_size,
    const int output_size,
    const int rows,
    const float scale
) {
    const int output_row = blockIdx.x;
    const int token = blockIdx.y;
    if (output_row >= output_size || token >= rows) return;
    const float* vector = input + (long long)token * (long long)input_size;
    float partial = 0.0f;
    for (int column = threadIdx.x; column < input_size; column += blockDim.x)
        partial += nvfp4_value(packed, output_row * input_size + column)
            * vector[column];
    partial = block_reduce_sum(partial);
    // weight_scale_2 in f32, same reason as nvfp4_matvec_transposed.
    if (threadIdx.x == 0)
        output[(long long)token * (long long)output_size + output_row] =
            partial * scale;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Shared-tile GEMM for the dense projections of an all-NVFP4 checkpoint,
// mirroring q8_matmul_tiled: a 32-row x 32-token block decodes each weight
// tile once into shared memory and reuses it across all 32 tokens. The
// per-token rows kernel re-read the whole matrix per token and measured
// prefill at half the Q8 build's speed; this shape restores the reuse.
// `scale` is weight_scale_2. Checkpoints that fold it into the E4M3 block
// scales pass 1. Ones that store it as a sibling `.scale` tensor (Muse
// Glimmer NVFP4) pass the f32 value: it sits near 1e-4, under E4M3's
// smallest subnormal, so it cannot be baked into the block scales. The
// decode avoids nvfp4_value on purpose: its __shfl_sync broadcasts assume
// contiguous lanes on contiguous elements of one row, and the tile fill
// walks (row, column) pairs instead.
extern "C" __global__
void nvfp4_matmul_tiled(
    const unsigned char* packed, const float* input, float* output,
    const int input_size, const int output_size, const int rows,
    const float scale
) {
    __shared__ float weight_tile[32][33];
    __shared__ float input_tile[32][33];
    const int row_base = blockIdx.x * 32;
    const int token_base = blockIdx.y * 32;
    const int lane_token = threadIdx.x & 31;
    const int row_group = threadIdx.x >> 5;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < input_size; k0 += 32) {
        for (int index = threadIdx.x; index < 32 * 32; index += 256) {
            const int local = index >> 5, k = index & 31;
            const int token = token_base + local;
            input_tile[local][k] = token < rows
                ? input[(long long)token * input_size + k0 + k] : 0.0f;
            const int row = row_base + local;
            if (row < output_size) {
                const long long absolute = (long long)row * input_size + k0 + k;
                const unsigned char* base = packed + (absolute >> 6) * 36;
                const int offset = (int)(absolute & 63);
                const int sub = offset >> 4;
                const int within = offset & 15;
                const int byte = base[4 + sub * 8 + (within & 7)];
                const int val = within < 8 ? (byte & 0x0F) : (byte >> 4);
                weight_tile[local][k] =
                    ue4m3_to_float(base[sub]) * fp4_e2m1_to_float(val);
            } else weight_tile[local][k] = 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float value = input_tile[lane_token][k];
            acc[0] += weight_tile[row_group * 4 + 0][k] * value;
            acc[1] += weight_tile[row_group * 4 + 1][k] * value;
            acc[2] += weight_tile[row_group * 4 + 2][k] * value;
            acc[3] += weight_tile[row_group * 4 + 3][k] * value;
        }
        __syncthreads();
    }
    const int token = token_base + lane_token;
    if (token >= rows) return;
    for (int r = 0; r < 4; ++r) {
        const int row = row_base + row_group * 4 + r;
        if (row < output_size)
            output[(long long)token * output_size + row] = acc[r] * scale;
    }
}

extern "C" __global__
void nvfp4_grouped_swiglu_tiled(
    const unsigned long long* gate_ptrs,
    const unsigned long long* up_ptrs,
    const float* vector,
    float* activated,
    const int input_size,
    const int output_size,
    const int experts,
    const float* gate_scales,
    const float* up_scales
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    const int expert = blockIdx.y;
    if (row >= output_size || expert >= experts) return;
    const unsigned char* gate_packed = (const unsigned char*)gate_ptrs[expert];
    const unsigned char* up_packed = (const unsigned char*)up_ptrs[expert];
    float gate = 0.0f;
    float up = 0.0f;
    for (int input = lane; input < input_size; input += 32) {
        const float value = vector[input];
        const int absolute = row * input_size + input;
        gate += nvfp4_value(gate_packed, absolute) * value;
        up += nvfp4_value(up_packed, absolute) * value;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate += __shfl_down_sync(0xffffffff, gate, offset);
        up += __shfl_down_sync(0xffffffff, up, offset);
    }
    // Per-expert weight_scale_2, indexed in lockstep with the pointer tables.
    // Applied here in f32 because E4M3 cannot represent it (see nvfp4_value).
    if (gate_scales) gate *= gate_scales[expert];
    if (up_scales) up *= up_scales[expert];
    if (lane == 0)
        activated[expert * output_size + row] =
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}

extern "C" __global__
void nvfp4_grouped_swiglu(
    const unsigned long long* gate_ptrs,
    const unsigned long long* up_ptrs,
    const float* vector,
    float* activated,
    const int input_size,
    const int output_size,
    const int experts,
    const float* gate_scales,
    const float* up_scales
) {
    const int row = blockIdx.x;
    const int expert = blockIdx.y;
    if (row >= output_size || expert >= experts) return;
    const unsigned char* gate_packed = (const unsigned char*)gate_ptrs[expert];
    const unsigned char* up_packed = (const unsigned char*)up_ptrs[expert];
    float gate = 0.0f;
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const float value = vector[input];
        const int absolute = row * input_size + input;
        gate += nvfp4_value(gate_packed, absolute) * value;
        up += nvfp4_value(up_packed, absolute) * value;
    }
    gate = block_reduce_sum(gate);
    up = block_reduce_sum(up);
    if (gate_scales) gate *= gate_scales[expert];
    if (up_scales) up *= up_scales[expert];
    if (threadIdx.x == 0)
        activated[expert * output_size + row] =
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}

extern "C" __global__
void nvfp4_grouped_swiglu_rows(
    const unsigned long long* gate_ptrs,
    const unsigned long long* up_ptrs,
    const int* counts,
    const float* vectors,
    float* activated,
    const int input_size,
    const int output_size,
    const int top_k,
    const int rows,
    const float* gate_scales,
    const float* up_scales
) {
    const int row = blockIdx.x;
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int rank = route - token * top_k;
    if (row >= output_size || token >= rows || rank >= counts[token]) return;
    const unsigned char* gate_packed = (const unsigned char*)gate_ptrs[route];
    const unsigned char* up_packed = (const unsigned char*)up_ptrs[route];
    const float* vector = vectors + token * input_size;
    float gate = 0.0f;
    float up = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const float value = vector[input];
        const int absolute = row * input_size + input;
        gate += nvfp4_value(gate_packed, absolute) * value;
        up += nvfp4_value(up_packed, absolute) * value;
    }
    gate = block_reduce_sum(gate);
    up = block_reduce_sum(up);
    // Per-route weight_scale_2 (see nvfp4_grouped_swiglu).
    if (gate_scales) gate *= gate_scales[route];
    if (up_scales) up *= up_scales[route];
    if (threadIdx.x == 0)
        activated[route * output_size + row] =
            (gate / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))))) * up;
}

extern "C" __global__
void nvfp4_grouped_accumulate_tiled(
    const unsigned long long* down_ptrs,
    const float* activated,
    float* output,
    const float* weights,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = lane; input < input_size; input += 32) {
        float combined = 0.0f;
        for (int expert = 0; expert < experts; ++expert) {
            const unsigned char* packed = (const unsigned char*)down_ptrs[expert];
            combined += weights[expert]
                * nvfp4_value(packed, row * input_size + input)
                * activated[expert * input_size + input];
        }
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(        partial += combined;
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0) output[row] += partial;
}

extern "C" __global__
void nvfp4_grouped_accumulate(
    const unsigned long long* down_ptrs,
    const float* activated,
    float* output,
    const float* weights,
    const int input_size,
    const int output_size,
    const int experts
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        float combined = 0.0f;
        for (int expert = 0; expert < experts; ++expert) {
            const unsigned char* packed = (const unsigned char*)down_ptrs[expert];
            combined += weights[expert]
                * nvfp4_value(packed, row * input_size + input)
                * activated[expert * input_size + input];
        }
        partial += combined;
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] += partial;
}

extern "C" __global__
void nvfp4_grouped_accumulate_rows(
    const unsigned long long* down_ptrs,
    const float* activated,
    float* output,
    const float* weights,
    const int* counts,
    const int input_size,
    const int output_size,
    const int top_k,
    const int rows
) {
    const int row = blockIdx.x;
    const int token = blockIdx.y;
    if (row >= output_size || token >= rows) return;
    const int base = token * top_k;
    const int count = counts[token];
    float partial = 0.0f;
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        float combined = 0.0f;
        for (int rank = 0; rank < count; ++rank) {
            const int route = base + rank;
            const unsigned char* packed = (const unsigned char*)down_ptrs[route];
            combined += weights[route]
                * nvfp4_value(packed, row * input_size + input)
                * activated[route * input_size + input];
        }
        partial += combined;
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[token * output_size + row] += partial;
}

// ---- KV cache element codecs (Phase 1: f32, f16) --------------------------
// Overloaded by cache pointer type so the templated kernels below read/write
// the K/V cache in whatever precision it was allocated at.
__device__ __forceinline__ float kv_ld(const float* p, long long i) { return p[i]; }
__device__ __forceinline__ float kv_ld(const __half* p, long long i) { return __half2float(p[i]); }
__device__ __forceinline__ float kv_ld(const __nv_bfloat16* p, long long i) { return __bfloat162float(p[i]); }
__device__ __forceinline__ void kv_st(float* p, long long i, float v) { p[i] = v; }
__device__ __forceinline__ void kv_st(__half* p, long long i, float v) { p[i] = __float2half(v); }
__device__ __forceinline__ void kv_st(__nv_bfloat16* p, long long i, float v) { p[i] = __float2bfloat16(v); }

// Store one (K or V) cache row for the current token; launched once per cache so
// K and V precisions are independent and each type is a single kernel (no KxV
// combinatorics). blockIdx.x = kv_head.
template<typename T>
__device__ void kv_store_impl(
    const float* current, T* cache,
    const int kv_heads, const int head_dim, const int position, const int capacity
) {
    const int head = blockIdx.x;
    if (head >= kv_heads) return;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        kv_st(cache, ((long long)head * capacity + position) * head_dim + d,
              current[head * head_dim + d]);
}
#define KV_STORE(name, T) \
extern "C" __global__ void name(const float* current, T* cache, \
    const int kv_heads, const int head_dim, const int position, const int capacity \
) { kv_store_impl<T>(current, cache, kv_heads, head_dim, position, capacity); }
KV_STORE(kv_store_f32, float)
KV_STORE(kv_store_f16, __half)
KV_STORE(kv_store_bf16, __nv_bfloat16)
#undef KV_STORE
// The batched twins: blockIdx.y is the token, its row `row_stride` floats
// after the previous one, its slot the next one in the ring. Prefill stored
// every token with its own launch -- 16k launches per 256-token chunk on a
// 16-attention-layer model, four kernels per token per layer.
#define KV_STORE_ROWS(name, T) \
extern "C" __global__ void name##_rows(const float* current, T* cache, \
    const int kv_heads, const int head_dim, const int position, const int capacity, \
    const int row_stride \
) { \
    const int row = blockIdx.y; \
    kv_store_impl<T>(current + (long long)row * row_stride, cache, kv_heads, head_dim, \
                     (position + row) % capacity, capacity); \
}
KV_STORE_ROWS(kv_store_f32, float)
KV_STORE_ROWS(kv_store_f16, __half)
KV_STORE_ROWS(kv_store_bf16, __nv_bfloat16)
#undef KV_STORE_ROWS

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// ---- q8_0 blocked KV codec: 32 elems/block = [f16 scale | 32 int8], 34 bytes.
// A cache row is (head_dim/32) blocks; element e lives in block e/32 at e%32.
__device__ __forceinline__ float kv_ld_q8(const unsigned char* row, int elem) {
    const unsigned char* blk = row + (elem >> 5) * 34;
    const float scale = __half2float(*((const __half*)blk));
    return scale * (float)(((const signed char*)(blk + 2))[elem & 31]);
}
// Quantize and store one (K or V) cache row for the current token; one thread
// per 32-block computes the block absmax -> f16 scale -> symmetric int8.
__device__ __forceinline__ void kv_store_q8_impl(
    const float* current, unsigned char* cache,
    const int kv_heads, const int head_dim, const int position, const int capacity
) {
    const int head = blockIdx.x;
    if (head >= kv_heads) return;
    const int blocks = head_dim / 32;
    unsigned char* row = cache + ((long long)head * capacity + position) * blocks * 34;
    const float* src = current + head * head_dim;
    // A warp per 32-element block, a lane per element: the serial loop below
    // left 8 of 256 threads busy on a 256-dim head (2.3 us a store against
    // f16's 0.9). The maximum is exact in any order and every element rounds
    // the same way, so the bytes are identical.
    const int warps = blockDim.x >> 5;
    if (warps > 0) {
        const int lane = threadIdx.x & 31;
        for (int b = threadIdx.x >> 5; b < blocks; b += warps) {
            const float value = src[b * 32 + lane];
            float amax = fabsf(value);
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
            const float scale = amax / 127.0f;
            const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
            unsigned char* dst = row + b * 34;
            if (lane == 0) *((__half*)dst) = __float2half(scale);
            const int v = __float2int_rn(value * inv);
            ((signed char*)(dst + 2))[lane] = (signed char)max(-127, min(127, v));
        }
        return;
    }
    for (int b = threadIdx.x; b < blocks; b += blockDim.x) {
        const float* blk = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(blk[i]));
        const float scale = amax / 127.0f;
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        unsigned char* dst = row + b * 34;
        *((__half*)dst) = __float2half(scale);
        signed char* q = (signed char*)(dst + 2);
        for (int i = 0; i < 32; ++i) {
            int v = __float2int_rn(blk[i] * inv);
            q[i] = (signed char)max(-127, min(127, v));
        }
    }
}
extern "C" __global__ void kv_store_q8(
    const float* current, unsigned char* cache,
    const int kv_heads, const int head_dim, const int position, const int capacity
) { kv_store_q8_impl(current, cache, kv_heads, head_dim, position, capacity); }
extern "C" __global__ void kv_store_q8_rows(
    const float* current, unsigned char* cache,
    const int kv_heads, const int head_dim, const int position, const int capacity,
    const int row_stride
) {
    const int row = blockIdx.y;
    kv_store_q8_impl(current + (long long)row * row_stride, cache, kv_heads, head_dim,
                     (position + row) % capacity, capacity);
}

// ---- TurboQuant blocked KV codec (arXiv:2504.19874), 32 elems/block =
// [f16 scale | 32 packed indices], 14 bytes at 3-bit and 18 at 4-bit.
//
// The vector is rotated by a fixed orthogonal R = H*S (sign flip then
// Walsh-Hadamard) before quantizing, which spreads outlier channels evenly so
// one Gaussian codebook fits every head. Because R is shared by every vector
// in the cache it never has to be undone per entry:
//   scores: <q,k> == <Rq,Rk>, so a block rotates its query once into shared
//           memory and dots it against the stored keys directly.
//   values: sum p_i v_i == R^-1(sum p_i (R v_i)), so the weighted sum is
//           accumulated rotated and inverse-rotated once per head.
// This is what keeps the kernel signatures identical to the other cache types.
//
// Codebooks are the Lloyd-Max optimal scalar quantizers for the unit Gaussian,
// which is what the rotated coordinates converge to; they must stay identical
// to native/src/turboquant.h, whose contract test pins them against the paper.
__device__ const float kTurboCb3[8] = {
    -2.15194570f, -1.34390928f, -0.75600528f, -0.24509418f,
    0.24509418f, 0.75600528f, 1.34390928f, 2.15194570f
};
__device__ const float kTurboCb4[16] = {
    -2.73258956f, -2.06901721f, -1.61804637f, -1.25623118f,
    -0.94234045f, -0.65675911f, -0.38804829f, -0.12839503f,
    0.12839503f, 0.38804829f, 0.65675911f, 0.94234045f,
    1.25623118f, 1.61804637f, 2.06901721f, 2.73258956f
};
template<int BITS> __device__ __forceinline__ float turbo_cb(int i);
template<> __device__ __forceinline__ float turbo_cb<3>(int i) { return kTurboCb3[i]; }
template<> __device__ __forceinline__ float turbo_cb<4>(int i) { return kTurboCb4[i]; }
// 2 bytes of f16 scale plus 32 indices of BITS bits.
template<int BITS> __device__ __forceinline__ int turbo_block_bytes() { return 2 + BITS * 4; }

// Deterministic +-1 per coordinate so encode and decode agree without storing
// the rotation. Must match turbo_sign in native/src/turboquant.h.
__device__ __forceinline__ float turbo_sign_d(int index, unsigned stream) {
    unsigned h = (unsigned)index * 0x9e3779b9u + stream * 0x85ebca6bu + 0x165667b1u;
    h ^= h >> 15; h *= 0x2545f491u; h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}
// An index never spans more than two bytes because BITS <= 4.
__device__ __forceinline__ void turbo_pack_d(unsigned char* p, int slot, int bits, unsigned v) {
    const int bit = slot * bits, byte = bit >> 3, sh = bit & 7;
    p[byte] |= (unsigned char)(v << sh);
    if (sh + bits > 8) p[byte + 1] |= (unsigned char)(v >> (8 - sh));
}
__device__ __forceinline__ unsigned turbo_unpack_d(const unsigned char* p, int slot, int bits) {
    const int bit = slot * bits, byte = bit >> 3, sh = bit & 7;
    unsigned v = (unsigned)p[byte] >> sh;
    if (sh + bits > 8) v |= (unsigned)p[byte + 1] << (8 - sh);
    return v & ((1u << bits) - 1u);
}
template<int BITS>
__device__ __forceinline__ float kv_ld_turbo(const unsigned char* row, int elem) {
    const unsigned char* blk = row + (elem >> 5) * turbo_block_bytes<BITS>();
    return __half2float(*((const __half*)blk))
        * turbo_cb<BITS>(turbo_unpack_d(blk + 2, elem & 31, BITS));
}
// Orthonormal in-place Walsh-Hadamard over shared memory, cooperatively across
// the block. Orthonormal means it is its own inverse and preserves norms, which
// is what makes the two identities above exact.
__device__ __forceinline__ void turbo_fwht_shared(float* v, int dim) {
    for (int span = 1; span < dim; span <<= 1) {
        for (int i = threadIdx.x; i < (dim >> 1); i += blockDim.x) {
            const int block = i / span, offset = i % span;
            const int a = block * 2 * span + offset, b = a + span;
            const float lo = v[a], hi = v[b];
            v[a] = lo + hi; v[b] = lo - hi;
        }
        __syncthreads();
    }
    const float norm = rsqrtf((float)dim);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) v[i] *= norm;
    __syncthreads();
}
// Encode one already-rotated 32-block. The scale is picked from the block RMS
// and then refit by least squares against the chosen codewords, which removes
// the systematic shrinkage a fixed codebook otherwise induces and costs nothing
// at decode. Two passes rather than a 32-entry index array keeps this off local
// memory.
template<int BITS>
__device__ __forceinline__ void turbo_encode_block_d(const float* v, unsigned char* dst) {
    const int levels = 1 << BITS, bytes = turbo_block_bytes<BITS>();
    for (int i = 0; i < bytes; ++i) dst[i] = 0;
    float energy = 0.0f;
    for (int i = 0; i < 32; ++i) energy += v[i] * v[i];
    const float rms = sqrtf(energy / 32.0f);
    if (!(rms > 0.0f)) return;  // all-zero block: zero scale decodes to zeros
    const float inv = 1.0f / rms;
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float x = v[i] * inv;
        int best = 0; float bd = fabsf(x - turbo_cb<BITS>(0));
        for (int l = 1; l < levels; ++l) {
            const float d = fabsf(x - turbo_cb<BITS>(l));
            if (d < bd) { bd = d; best = l; }
        }
        const float c = turbo_cb<BITS>(best);
        num += v[i] * c; den += c * c;
    }
    *((__half*)dst) = __float2half(den > 0.0f ? num / den : rms);
    for (int i = 0; i < 32; ++i) {
        const float x = v[i] * inv;
        int best = 0; float bd = fabsf(x - turbo_cb<BITS>(0));
        for (int l = 1; l < levels; ++l) {
            const float d = fabsf(x - turbo_cb<BITS>(l));
            if (d < bd) { bd = d; best = l; }
        }
        turbo_pack_d(dst + 2, i, BITS, (unsigned)best);
    }
}

// head_dim is guarded to a power of two <= 512 wherever a turbo cache type is
// selected, so the scratch below always holds a whole rotated row.
#define TURBO_MAX_DIM 512

// Rotate and store one (K or V) cache row for the current token.
template<int BITS>
__device__ void kv_store_turbo_impl(
    const float* current, unsigned char* cache,
    const int kv_heads, const int head_dim, const int position, const int capacity,
    const unsigned stream
) {
    const int head = blockIdx.x;
    if (head >= kv_heads) return;
    __shared__ float rotated[TURBO_MAX_DIM];
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        rotated[d] = current[head * head_dim + d] * turbo_sign_d(d, stream);
    __syncthreads();
    turbo_fwht_shared(rotated, head_dim);
    const int blocks = head_dim / 32, bytes = turbo_block_bytes<BITS>();
    unsigned char* row = cache + ((long long)head * capacity + position) * blocks * bytes;
    for (int b = threadIdx.x; b < blocks; b += blockDim.x)
        turbo_encode_block_d<BITS>(rotated + b * 32, row + b * bytes);
}
// Keys rotate under stream 0 and values under stream 1, matching the harness
// and the CPU reference.
extern "C" __global__ void kv_store_turbo3_k(const float* current, unsigned char* cache,
    const int kv_heads, const int head_dim, const int position, const int capacity
) { kv_store_turbo_impl<3>(current, cache, kv_heads, head_dim, position, capacity, 0u); }
extern "C" __global__ void kv_store_turbo3_v(const float* current, unsigned char* cache,
    const int kv_heads, const int head_dim, const int position, const int capacity
) { kv_store_turbo_impl<3>(current, cache, kv_heads, head_dim, position, capacity, 1u); }
extern "C" __global__ void kv_store_turbo4_k(const float* current, unsigned char* cache,
    const int kv_heads, const int head_dim, const int position, const int capacity
) { kv_store_turbo_impl<4>(current, cache, kv_heads, head_dim, position, capacity, 0u); }
extern "C" __global__ void kv_store_turbo4_v(const float* current, unsigned char* cache,
    const int kv_heads, const int head_dim, const int position, const int capacity
) { kv_store_turbo_impl<4>(current, cache, kv_heads, head_dim, position, capacity, 1u); }
#define KV_STORE_TURBO_ROWS(name, BITS, stream) \
extern "C" __global__ void name##_rows(const float* current, unsigned char* cache, \
    const int kv_heads, const int head_dim, const int position, const int capacity, \
    const int row_stride \
) { \
    const int row = blockIdx.y; \
    kv_store_turbo_impl<BITS>(current + (long long)row * row_stride, cache, kv_heads, \
                              head_dim, (position + row) % capacity, capacity, stream); \
}
KV_STORE_TURBO_ROWS(kv_store_turbo3_k, 3, 0u)
KV_STORE_TURBO_ROWS(kv_store_turbo3_v, 3, 1u)
KV_STORE_TURBO_ROWS(kv_store_turbo4_k, 4, 0u)
KV_STORE_TURBO_ROWS(kv_store_turbo4_v, 4, 1u)
#undef KV_STORE_TURBO_ROWS

// Every thread in a scores block shares blockIdx.x = head, so the block rotates
// its query into shared memory once and amortizes it over the whole token tile.
// The head guard is uniform across the block; the token guard has to wait until
// after the last __syncthreads or the cooperative transform would deadlock.
//
// MODE picks how a token maps to a cache slot: 0 = linear from slot 0, 1 = the
// ring starting at `first`, 2 = an explicit slot list (QSA selection, the same
// contract as kv_attention_scores_q8_indexed). The per-token arithmetic is
// identical across modes, so an ascending identity list is bit-exact with 0.
#define TURBO_SLOT_LINEAR 0
#define TURBO_SLOT_RING 1
#define TURBO_SLOT_INDEXED 2
template<int BITS, int MODE>
__device__ void kv_scores_turbo_impl(
    const float* query, const unsigned char* keys, const int* slots, float* scores,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity, const int first, const float scale
) {
    const int head = blockIdx.x;
    if (head >= heads) return;
    __shared__ float rq[TURBO_MAX_DIM];
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        rq[d] = query[head * head_dim + d] * turbo_sign_d(d, 0u);
    __syncthreads();
    turbo_fwht_shared(rq, head_dim);
    const int token = blockIdx.y * blockDim.x + threadIdx.x;
    if (token >= tokens) return;
    const int kv_head = head / (heads / kv_heads);
    const int blocks = head_dim / 32, bytes = turbo_block_bytes<BITS>();
    const int slot = MODE == TURBO_SLOT_RING ? (first + token) % capacity
        : MODE == TURBO_SLOT_INDEXED ? slots[token] : token;
    const unsigned char* k = keys + ((long long)kv_head * capacity + slot) * blocks * bytes;
    float sum = 0.0f;
    for (int d = 0; d < head_dim; ++d) sum += rq[d] * kv_ld_turbo<BITS>(k, d);
    scores[head * tokens + token] = sum * scale;
}
#define KV_SCORES_TURBO(name, BITS) \
extern "C" __global__ void name(const float* query, const unsigned char* keys, float* scores, \
    const int heads, const int kv_heads, const int head_dim, const int tokens, \
    const int capacity, const float scale) { \
    kv_scores_turbo_impl<BITS, TURBO_SLOT_LINEAR>(query, keys, (const int*)0, scores, \
        heads, kv_heads, head_dim, tokens, capacity, 0, scale); \
}
KV_SCORES_TURBO(kv_attention_scores_turbo3, 3)
KV_SCORES_TURBO(kv_attention_scores_turbo4, 4)
#undef KV_SCORES_TURBO
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(// QSA selection over a turbo cache: `slots` lists the cache rows to attend, the
// same signature the f32/f16/bf16/q8 indexed kernels take.
#define KV_SCORES_TURBO_INDEXED(name, BITS) \
extern "C" __global__ void name(const float* query, const unsigned char* keys, \
    const int* slots, float* scores, const int heads, const int kv_heads, \
    const int head_dim, const int tokens, const int capacity, const float scale) { \
    kv_scores_turbo_impl<BITS, TURBO_SLOT_INDEXED>(query, keys, slots, scores, \
        heads, kv_heads, head_dim, tokens, capacity, 0, scale); \
}
KV_SCORES_TURBO_INDEXED(kv_attention_scores_turbo3_indexed, 3)
KV_SCORES_TURBO_INDEXED(kv_attention_scores_turbo4_indexed, 4)
#undef KV_SCORES_TURBO_INDEXED
#define KV_SCORES_TURBO_RING(name, BITS) \
extern "C" __global__ void name(const float* query, const unsigned char* keys, float* scores, \
    const int heads, const int kv_heads, const int head_dim, const int tokens, \
    const int capacity, const int first, const float scale) { \
    kv_scores_turbo_impl<BITS, TURBO_SLOT_RING>(query, keys, (const int*)0, scores, \
        heads, kv_heads, head_dim, tokens, capacity, first, scale); \
}
KV_SCORES_TURBO_RING(kv_attention_scores_turbo3_ring, 3)
KV_SCORES_TURBO_RING(kv_attention_scores_turbo4_ring, 4)
#undef KV_SCORES_TURBO_RING

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(// One block per head, so the weighted sum is accumulated in the rotated domain
// in shared memory and inverse-rotated once at the end: R^-1 = R^T = S*H, i.e.
// Walsh-Hadamard first, then the sign flip.
template<int BITS, int MODE>
__device__ void kv_values_turbo_impl(
    float* scores, const unsigned char* values, const int* slots, float* output,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity, const int first
) {
    const int head = blockIdx.x;
    if (head >= heads) return;
    const int kv_head = head / (heads / kv_heads);
    const int blocks = head_dim / 32, bytes = turbo_block_bytes<BITS>();
    float* head_scores = scores + head * tokens;
    float local_maximum = -3.402823466e+38F;
    for (int token = threadIdx.x; token < tokens; token += blockDim.x)
        local_maximum = fmaxf(local_maximum, head_scores[token]);
    const float reduced_maximum = block_reduce_max(local_maximum);
    __shared__ float maximum;
    if (threadIdx.x == 0) maximum = reduced_maximum;
    __syncthreads();
    float local_denominator = 0.0f;
    for (int token = threadIdx.x; token < tokens; token += blockDim.x) {
        const float weight = expf(head_scores[token] - maximum);
        head_scores[token] = weight;
        local_denominator += weight;
    }
    const float reduced_denominator = block_reduce_sum(local_denominator);
    __shared__ float inverse_denominator;
    if (threadIdx.x == 0) inverse_denominator = 1.0f / reduced_denominator;
    __syncthreads();
    for (int token = threadIdx.x; token < tokens; token += blockDim.x)
        head_scores[token] *= inverse_denominator;
    __syncthreads();

    // The weighted sum is the hot loop: every thread walks the whole cache, so
    // anything left inside it costs O(tokens). Three things are hoisted out:
    //
    //  * the codebook moves to shared memory, off the global path;
    //  * a thread owns one fixed d for the whole loop, so its block offset,
    //    byte offset and bit shift are loop-invariant and computed once;
    //  * the ring wrap becomes two contiguous runs instead of a % per token,
    //    which also lets the row pointer advance by a fixed stride.
    //
    // The index read is branchless. `spill` is 1 only for the slots whose bits
    // straddle a byte, so when it is 0 the second load re-reads the same byte
    // and the mask ignores the duplicated high half. Both reads stay inside the
    // block: at BITS=3 the widest access is byte 12..13 of 14, at BITS=4 it is
    // byte 17 of 18. That keeps the whole warp on one path instead of splitting
    // it, which is what made this loop slow.
    __shared__ float codebook[1 << BITS];
    if (threadIdx.x < (1 << BITS)) codebook[threadIdx.x] = turbo_cb<BITS>(threadIdx.x);
    __syncthreads();
    __shared__ float accumulated[TURBO_MAX_DIM];
    const int row_bytes = blocks * bytes;
    const unsigned char* cache_base =
        values + (long long)kv_head * capacity * row_bytes;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const int block_offset = (d >> 5) * bytes;
        const int bit = (d & 31) * BITS;
        const int byte_offset = block_offset + 2 + (bit >> 3);
        const int shift = bit & 7;
        const int spill = (shift + BITS > 8) ? 1 : 0;
        constexpr unsigned mask = (1u << BITS) - 1u;
        float result = 0.0f;
        if (MODE == TURBO_SLOT_INDEXED) {
            // Selected rows are scattered, so no contiguous runs: one gather per
            // token. The slot read is uniform across the block (one list per
            // launch), so it broadcasts rather than diverges.
            for (int token = 0; token < tokens; ++token) {
                const unsigned char* row = cache_base + (long long)slots[token] * row_bytes;
                const float scale = __half2float(*(const __half*)(row + block_offset));
                const unsigned low = row[byte_offset], high = row[byte_offset + spill];
                result += head_scores[token] * scale
                    * codebook[((low | (high << 8)) >> shift) & mask];
            }
        } else {
            int token = 0, slot = MODE == TURBO_SLOT_RING ? first : 0;
            while (token < tokens) {
                const int run = MODE == TURBO_SLOT_RING
                    ? min(tokens - token, capacity - slot) : tokens - token;
                const unsigned char* row = cache_base + (long long)slot * row_bytes;
                for (int i = 0; i < run; ++i, row += row_bytes) {
                    const float scale = __half2float(*(const __half*)(row + block_offset));
                    const unsigned low = row[byte_offset], high = row[byte_offset + spill];
                    result += head_scores[token + i] * scale
                        * codebook[((low | (high << 8)) >> shift) & mask];
                }
                token += run;
                slot = 0;
            }
        }
        accumulated[d] = result;
    }
    __syncthreads();
    turbo_fwht_shared(accumulated, head_dim);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        output[head * head_dim + d] = accumulated[d] * turbo_sign_d(d, 1u);
}
#define KV_VALUES_TURBO(name, BITS) \
extern "C" __global__ void name(float* scores, const unsigned char* values, float* output, \
    const int heads, const int kv_heads, const int head_dim, const int tokens, \
    const int capacity) { \
    kv_values_turbo_impl<BITS, TURBO_SLOT_LINEAR>(scores, values, (const int*)0, output, \
        heads, kv_heads, head_dim, tokens, capacity, 0); \
}
KV_VALUES_TURBO(kv_attention_values_turbo3, 3)
KV_VALUES_TURBO(kv_attention_values_turbo4, 4)
#undef KV_VALUES_TURBO
#define KV_VALUES_TURBO_INDEXED(name, BITS) \
extern "C" __global__ void name(float* scores, const unsigned char* values, \
    const int* slots, float* output, const int heads, const int kv_heads, \
    const int head_dim, const int tokens, const int capacity) { \
    kv_values_turbo_impl<BITS, TURBO_SLOT_INDEXED>(scores, values, slots, output, \
        heads, kv_heads, head_dim, tokens, capacity, 0); \
}
KV_VALUES_TURBO_INDEXED(kv_attention_values_turbo3_indexed, 3)
KV_VALUES_TURBO_INDEXED(kv_attention_values_turbo4_indexed, 4)
#undef KV_VALUES_TURBO_INDEXED
// Expand a turbo cache window into contiguous f16 so the cuBLAS attention path
// can run on it. The rotation is deliberately NOT undone: keys stay rotated and
// are matched against a rotated query, and values stay rotated with the single
// inverse applied to the attention output afterwards. Undoing it per entry here
// would cost a Walsh-Hadamard per token and defeat the point.
//
// The ring is unwrapped on the way out, so the caller passes capacity == tokens
// and first == 0 to cuBLAS and no wrap logic is needed downstream.
// Output layout is [kv_head][tokens][head_dim], one warp per token.
template<int BITS>
__device__ void kv_dequant_turbo_impl(
    const unsigned char* cache, __half* out,
    const int kv_heads, const int head_dim, const int tokens,
    const int capacity, const int first
) {
    constexpr int tokens_per_block = 8;
    const int kv_head = blockIdx.x;
    if (kv_head >= kv_heads) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int token = blockIdx.y * tokens_per_block + warp;
    if (token >= tokens) return;
    const int row_bytes = (head_dim / 32) * turbo_block_bytes<BITS>();
    int slot = first + token;
    if (slot >= capacity) slot -= capacity;
    const unsigned char* row = cache + ((long long)kv_head * capacity + slot) * row_bytes;
    __half* destination = out + ((long long)kv_head * tokens + token) * head_dim;
    for (int d = lane; d < head_dim; d += 32)
        destination[d] = __float2half(kv_ld_turbo<BITS>(row, d));
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Copy one f16 or bf16 KV window out of a ring into [kv_head][tokens][head_dim].
// cuBLAS attention reads a contiguous span (first + tokens <= capacity); a
// sliding window that has wrapped the ring is not one, and the serial
// per-head fallback that used to take over is what makes decode fall off
// with context. The bits are copied unchanged, so the same kernel serves
// both 16-bit cache types. The caller then runs cuBLAS with first == 0 and
// capacity == tokens.
extern "C" __global__ void kv_ring_unwrap_16(
    const unsigned short* cache, unsigned short* out,
    const int kv_heads, const int head_dim, const int tokens,
    const int capacity, const int first
) {
    const int token = blockIdx.x;
    const int kv_head = blockIdx.y;
    if (token >= tokens || kv_head >= kv_heads || head_dim <= 0) return;
    int slot = first + token;
    if (slot >= capacity) slot -= capacity;
    const unsigned short* source =
        cache + ((long long)kv_head * capacity + slot) * head_dim;
    unsigned short* destination =
        out + ((long long)kv_head * tokens + token) * head_dim;
    for (int dimension = threadIdx.x; dimension < head_dim; dimension += blockDim.x)
        destination[dimension] = source[dimension];
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// The q8_0 twin of the turbo expander above. Same job -- widen one layer's
// live KV window into the f16 staging buffer so the tensor-core path can read
// it -- and the same shape, differing only in the codec: 34-byte blocks of
// [f16 scale | 32 int8] against turbo's bit-packed ones, and no rotation, so
// the caller keeps the gated variant rather than undoing a transform.
extern "C" __global__ void kv_dequant_q8_f16(
    const unsigned char* cache, __half* out,
    const int kv_heads, const int head_dim, const int tokens,
    const int capacity, const int first
) {
    constexpr int tokens_per_block = 8;
    const int kv_head = blockIdx.x;
    if (kv_head >= kv_heads) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int token = blockIdx.y * tokens_per_block + warp;
    if (token >= tokens) return;
    const int row_bytes = (head_dim / 32) * 34;
    int slot = first + token;
    if (slot >= capacity) slot -= capacity;
    const unsigned char* row = cache + ((long long)kv_head * capacity + slot) * row_bytes;
    __half* destination = out + ((long long)kv_head * tokens + token) * head_dim;
    for (int d = lane; d < head_dim; d += 32)
        destination[d] = __float2half(kv_ld_q8(row, d));
}

#define KV_DEQUANT_TURBO(name, BITS) \
extern "C" __global__ void name(const unsigned char* cache, __half* out, \
    const int kv_heads, const int head_dim, const int tokens, \
    const int capacity, const int first) { \
    kv_dequant_turbo_impl<BITS>(cache, out, kv_heads, head_dim, tokens, capacity, first); \
}
KV_DEQUANT_TURBO(kv_dequant_turbo3_f16, 3)
KV_DEQUANT_TURBO(kv_dequant_turbo4_f16, 4)
#undef KV_DEQUANT_TURBO

template<int BITS>
__device__ void kv_dequant_turbo_append_impl(
    const unsigned char* cache, __half* out,
    const int kv_heads, const int head_dim, const int tokens,
    const int cache_capacity, const int first,
    const int output_capacity, const int output_first
) {
    constexpr int tokens_per_block = 8;
    const int kv_head = blockIdx.x;
    if (kv_head >= kv_heads) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int token = blockIdx.y * tokens_per_block + warp;
    if (token >= tokens) return;
    const int row_bytes = (head_dim / 32) * turbo_block_bytes<BITS>();
    int slot = first + token;
    if (slot >= cache_capacity) slot -= cache_capacity;
    const unsigned char* row = cache + ((long long)kv_head * cache_capacity + slot) * row_bytes;
    __half* destination = out + ((long long)kv_head * output_capacity + output_first + token) * head_dim;
    for (int d = lane; d < head_dim; d += 32)
        destination[d] = __float2half(kv_ld_turbo<BITS>(row, d));
}
extern "C" __global__ void kv_dequant_turbo4_f16_append(
    const unsigned char* cache, __half* out,
    const int kv_heads, const int head_dim, const int tokens,
    const int cache_capacity, const int first,
    const int output_capacity, const int output_first
) {
    kv_dequant_turbo_append_impl<4>(cache, out, kv_heads, head_dim, tokens,
        cache_capacity, first, output_capacity, output_first);
}

// Rotate (stream 0, for queries) or inverse-rotate (stream 1, for the attention
// output) `rows` vectors of `dim` floats in place, one block per row. Forward is
// R = H*S, inverse is R^-1 = R^T = S*H, so the two differ only in the order of
// the sign flip and the transform.
extern "C" __global__ void turbo_rotate_rows(
    float* data, const int rows, const int dim, const int stream_id
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float scratch[TURBO_MAX_DIM];
    float* base = data + (long long)row * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        scratch[i] = base[i] * turbo_sign_d(i, (unsigned)stream_id);
    __syncthreads();
    turbo_fwht_shared(scratch, dim);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) base[i] = scratch[i];
}
extern "C" __global__ void turbo_unrotate_rows(
    float* data, const int rows, const int dim, const int stream_id
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float scratch[TURBO_MAX_DIM];
    float* base = data + (long long)row * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) scratch[i] = base[i];
    __syncthreads();
    turbo_fwht_shared(scratch, dim);
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        base[i] = scratch[i] * turbo_sign_d(i, (unsigned)stream_id);
}

#define KV_VALUES_TURBO_RING(name, BITS) \
extern "C" __global__ void name(float* scores, const unsigned char* values, float* output, \
    const int heads, const int kv_heads, const int head_dim, const int tokens, \
    const int capacity, const int first) { \
    kv_values_turbo_impl<BITS, TURBO_SLOT_RING>(scores, values, (const int*)0, output, \
        heads, kv_heads, head_dim, tokens, capacity, first); \
}
KV_VALUES_TURBO_RING(kv_attention_values_turbo3_ring, 3)
KV_VALUES_TURBO_RING(kv_attention_values_turbo4_ring, 4)
#undef KV_VALUES_TURBO_RING

template<typename KT>
__device__ void kv_scores_impl(
    const float* query, const KT* keys, float* scores,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity, const float scale
) {
    const int head = blockIdx.x;
    const int token = blockIdx.y * blockDim.x + threadIdx.x;
    if (head >= heads || token >= tokens) return;
    const int group = heads / kv_heads;
    const int kv_head = head / group;
    const float* q = query + head * head_dim;
    const KT* k = keys + ((long long)kv_head * capacity + token) * head_dim;
    float score = 0.0f;
    for (int d = 0; d < head_dim; ++d) score += q[d] * kv_ld(k, d);
    scores[head * tokens + token] = score * scale;
}
extern "C" __global__ void kv_attention_scores(
    const float* query, const float* keys, float* scores,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity, const float scale
) { kv_scores_impl<float>(query, keys, scores, heads, kv_heads, head_dim, tokens, capacity, scale); }
extern "C" __global__ void kv_attention_scores_f16(
    const float* query, const __half* keys, float* scores,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity, const float scale
) { kv_scores_impl<__half>(query, keys, scores, heads, kv_heads, head_dim, tokens, capacity, scale); }
extern "C" __global__ void kv_attention_scores_bf16(
    const float* query, const __nv_bfloat16* keys, float* scores,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity, const float scale
) { kv_scores_impl<__nv_bfloat16>(query, keys, scores, heads, kv_heads, head_dim, tokens, capacity, scale); }
extern "C" __global__ void kv_attention_scores_q8(
    const float* query, const unsigned char* keys, float* scores,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity, const float scale
) {
    const int head = blockIdx.x;
    const int token = blockIdx.y * blockDim.x + threadIdx.x;
    if (head >= heads || token >= tokens) return;
    const int group = heads / kv_heads, kv_head = head / group, blocks = head_dim / 32;
    const float* q = query + head * head_dim;
    const unsigned char* k = keys + ((long long)kv_head * capacity + token) * blocks * 34;
    float s = 0.0f;
    for (int d = 0; d < head_dim; ++d) s += q[d] * kv_ld_q8(k, d);
    scores[head * tokens + token] = s * scale;
}

// Logical token 0 can live anywhere in a compact circular SWA cache.  Keeping
// this separate from the linear kernels preserves their ABI and fast path for
// global-attention layers.
template<typename KT>
__device__ void kv_scores_ring_impl(
    const float* query, const KT* keys, float* scores,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity, const int first, const float scale
) {
    const int head = blockIdx.x;
    const int token = blockIdx.y * blockDim.x + threadIdx.x;
    if (head >= heads || token >= tokens) return;
    const int group = heads / kv_heads, kv_head = head / group;
    const int slot = (first + token) % capacity;
    const float* q = query + head * head_dim;
    const KT* k = keys + ((long long)kv_head * capacity + slot) * head_dim;
    float score = 0.0f;
    for (int d = 0; d < head_dim; ++d) score += q[d] * kv_ld(k, d);
    scores[head * tokens + token] = score * scale;
}
#define KV_SCORES_RING(name, T) \
extern "C" __global__ void name(const float* query, const T* keys, float* scores, \
    const int heads, const int kv_heads, const int head_dim, const int tokens, \
    const int capacity, const int first, const float scale) { \
    kv_scores_ring_impl<T>(query, keys, scores, heads, kv_heads, head_dim, tokens, capacity, first, scale); \
}
KV_SCORES_RING(kv_attention_scores_ring, float)
KV_SCORES_RING(kv_attention_scores_f16_ring, __half)
KV_SCORES_RING(kv_attention_scores_bf16_ring, __nv_bfloat16)
#undef KV_SCORES_RING
extern "C" __global__ void kv_attention_scores_q8_ring(
    const float* query, const unsigned char* keys, float* scores,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity, const int first, const float scale
) {
    const int head=blockIdx.x, token=blockIdx.y*blockDim.x+threadIdx.x;
    if(head>=heads||token>=tokens)return;
    const int kv_head=head/(heads/kv_heads), blocks=head_dim/32;
    const int slot=(first+token)%capacity;
    const float* q=query+head*head_dim;
    const unsigned char* k=keys+((long long)kv_head*capacity+slot)*blocks*34;
    float score=0.0f;
    for(int d=0;d<head_dim;++d)score+=q[d]*kv_ld_q8(k,d);
    scores[head*tokens+token]=score*scale;
}

template<typename VT>
__device__ void kv_values_impl(
    float* scores, const VT* values, float* output,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity
) {
    const int head = blockIdx.x;
    if (head >= heads) return;
    const int group = heads / kv_heads;
    const int kv_head = head / group;
    float* head_scores = scores + head * tokens;
    float local_maximum = -3.402823466e+38F;
    for (int token = threadIdx.x; token < tokens; token += blockDim.x) {
        local_maximum = fmaxf(local_maximum, head_scores[token]);
    }
    const float reduced_maximum = block_reduce_max(local_maximum);
    __shared__ float maximum;
    if (threadIdx.x == 0) maximum = reduced_maximum;
    __syncthreads();
    float local_denominator = 0.0f;
    for (int token = threadIdx.x; token < tokens; token += blockDim.x) {
        const float weight = expf(head_scores[token] - maximum);
        head_scores[token] = weight;
        local_denominator += weight;
    }
    const float reduced_denominator = block_reduce_sum(local_denominator);
    __shared__ float inverse_denominator;
    if (threadIdx.x == 0) inverse_denominator = 1.0f / reduced_denominator;
    __syncthreads();
    for (int token = threadIdx.x; token < tokens; token += blockDim.x) {
        head_scores[token] *= inverse_denominator;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float result = 0.0f;
        for (int token = 0; token < tokens; ++token) {
            result += head_scores[token] *
                kv_ld(values, (long long)(kv_head * capacity + token) * head_dim + d);
        }
        output[head * head_dim + d] = result;
    }
}
extern "C" __global__ void kv_attention_values(
    float* scores, const float* values, float* output,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity
) { kv_values_impl<float>(scores, values, output, heads, kv_heads, head_dim, tokens, capacity); }
extern "C" __global__ void kv_attention_values_f16(
    float* scores, const __half* values, float* output,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity
) { kv_values_impl<__half>(scores, values, output, heads, kv_heads, head_dim, tokens, capacity); }
extern "C" __global__ void kv_attention_values_bf16(
    float* scores, const __nv_bfloat16* values, float* output,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA() { kv_values_impl<__nv_bfloat16>(scores, values, output, heads, kv_heads, head_dim, tokens, capacity); }
extern "C" __global__ void kv_attention_values_q8(
    float* scores, const unsigned char* values, float* output,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity
) {
    const int head = blockIdx.x;
    if (head >= heads) return;
    const int group = heads / kv_heads, kv_head = head / group, blocks = head_dim / 32;
    float* head_scores = scores + head * tokens;
    float local_maximum = -3.402823466e+38F;
    for (int token = threadIdx.x; token < tokens; token += blockDim.x)
        local_maximum = fmaxf(local_maximum, head_scores[token]);
    const float reduced_maximum = block_reduce_max(local_maximum);
    __shared__ float maximum;
    if (threadIdx.x == 0) maximum = reduced_maximum;
    __syncthreads();
    float local_denominator = 0.0f;
    for (int token = threadIdx.x; token < tokens; token += blockDim.x)
        local_denominator += expf(head_scores[token] - maximum);
    const float reduced_denominator = block_reduce_sum(local_denominator);
    __shared__ float inverse_denominator;
    if (threadIdx.x == 0) inverse_denominator = 1.0f / reduced_denominator;
    __syncthreads();
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float result = 0.0f;
        for (int token = 0; token < tokens; ++token) {
            const unsigned char* vrow = values + ((long long)kv_head * capacity + token) * blocks * 34;
            result += expf(head_scores[token] - maximum) * kv_ld_q8(vrow, d);
        }
        output[head * head_dim + d] = result * inverse_denominator;
    }
}

template<typename VT>
__device__ void kv_values_ring_impl(
    float* scores, const VT* values, float* output,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity, const int first
) {
    const int head=blockIdx.x;
    if(head>=heads)return;
    const int kv_head=head/(heads/kv_heads);
    float* head_scores=scores+head*tokens;
    float local_maximum=-3.402823466e+38F;
    for(int token=threadIdx.x;token<tokens;token+=blockDim.x)local_maximum=fmaxf(local_maximum,head_scores[token]);
    const float reduced_maximum=block_reduce_max(local_maximum);
    __shared__ float maximum;
    if(threadIdx.x==0)maximum=reduced_maximum;
    __syncthreads();
    float local_denominator=0.0f;
    for(int token=threadIdx.x;token<tokens;token+=blockDim.x){
        const float weight=expf(head_scores[token]-maximum);
        head_scores[token]=weight;
        local_denominator+=weight;
    }
    const float reduced_denominator=block_reduce_sum(local_denominator);
    __shared__ float inverse_denominator;
    if(threadIdx.x==0)inverse_denominator=1.0f/reduced_denominator;
    __syncthreads();
    for(int token=threadIdx.x;token<tokens;token+=blockDim.x)
        head_scores[token]*=inverse_denominator;
    __syncthreads();
    for(int d=threadIdx.x;d<head_dim;d+=blockDim.x){
        float result=0.0f;
        for(int token=0;token<tokens;++token){
            const int slot=(first+token)%capacity;
            result+=head_scores[token]*kv_ld(values,(long long)(kv_head*capacity+slot)*head_dim+d);
        }
        output[head*head_dim+d]=result;
    }
}
#define KV_VALUES_RING(name, T) \
extern "C" __global__ void name(float* scores, const T* values, float* output, \
    const int heads, const int kv_heads, const int head_dim, const int tokens, \
    const int capacity, const int first) { \
    kv_values_ring_impl<T>(scores, values, output, heads, kv_heads, head_dim, tokens, capacity, first); \
}
KV_VALUES_RING(kv_attention_values_ring, float)
KV_VALUES_RING(kv_attention_values_f16_ring, __half)
KV_VALUES_RING(kv_attention_values_bf16_ring, __nv_bfloat16)
#undef KV_VALUES_RING
extern "C" __global__ void kv_attention_values_q8_ring(
    float* scores, const unsigned char* values, float* output,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity, const int first
) {
    const int head=blockIdx.x;
    if(head>=heads)return;
    const int kv_head=head/(heads/kv_heads), blocks=head_dim/32;
    float* head_scores=scores+head*tokens;
    float local_maximum=-3.402823466e+38F;
    for(int token=threadIdx.x;token<tokens;token+=blockDim.x)local_maximum=fmaxf(local_maximum,head_scores[token]);
    const float reduced_maximum=block_reduce_max(local_maximum);
    __shared__ float maximum;
    if(threadIdx.x==0)maximum=reduced_maximum;
    __syncthreads();
    float local_denominator=0.0f;
    for(int token=threadIdx.x;token<tokens;token+=blockDim.x){
        const float weight=expf(head_scores[token]-maximum);
        head_scores[token]=weight;
        local_denominator+=weight;
    }
    const float reduced_denominator=block_reduce_sum(local_denominator);
    __shared__ float inverse_denominator;
    if(threadIdx.x==0)inverse_denominator=1.0f/reduced_denominator;
    __syncthreads();
    for(int token=threadIdx.x;token<tokens;token+=blockDim.x)
        head_scores[token]*=inverse_denominator;
    __syncthreads();
    for(int d=threadIdx.x;d<head_dim;d+=blockDim.x){
        float result=0.0f;
        for(int token=0;token<tokens;++token){
            const int slot=(first+token)%capacity;
            const unsigned char* row=values+((long long)kv_head*capacity+slot)*blocks*34;
            result+=head_scores[token]*kv_ld_q8(row,d);
        }
        output[head*head_dim+d]=result;
    }
}

// Tiled single-token attention. Every block computes an online-softmax state
// for one [head, 1024-token] tile. A second small kernel merges those states.
// Compared with the split score/value path this keeps long-context occupancy
// (many tiles are independent), avoids the [heads, tokens] score round trip,
// and reads each value only while its score is live.
//
// Qwen currently uses head_dim=128.  Other shapes retain the generic split
// kernels, keeping this fast path's local and shared storage fixed-size.
template<typename T>
__device__ __forceinline__ float kv_fused_load(
    const T* cache, long long row, int dimension, int head_dim
) {
    return kv_ld(cache, row * head_dim + dimension);
}

__device__ __forceinline__ float kv_fused_load(
    const unsigned char* cache, long long row, int dimension, int head_dim
) {
    return kv_ld_q8(
        cache + row * (head_dim / 32) * 34,
        dimension
    );
}

// Query and score staging for the cuBLAS decode path. Both are templated on the
// cache's element type rather than fixed at f16: the GEMM reads the cache in
// place, so its operands have to be whatever the cache holds, and a bf16 cache
// needs the query converted and the scores normalized in bf16 to match.
template<typename T>
__device__ __forceinline__ float kv_cublas_to_float(T value);
template<>
__device__ __forceinline__ float kv_cublas_to_float<__half>(__half value) {
    return __half2float(value);
}
template<>
__device__ __forceinline__ float kv_cublas_to_float<__nv_bfloat16>(
    __nv_bfloat16 value
) {
    return __bfloat162float(value);
}
template<typename T>
__device__ __forceinline__ T kv_cublas_from_float(float value);
template<>
__device__ __forceinline__ __half kv_cublas_from_float<__half>(float value) {
    return __float2half(value);
}
template<>
__device__ __forceinline__ __nv_bfloat16
kv_cublas_from_float<__nv_bfloat16>(float value) {
    return __float2bfloat16(value);
}

template<typename T>
__device__ void qwen_attention_query_impl(
    const float* input, T* output, const int elements
) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < elements;
         index += blockDim.x * gridDim.x)
        output[index] = kv_cublas_from_float<T>(input[index]);
}
extern "C" __global__ void qwen_attention_query_f16(
    const float* input, __half* output, const int elements
) {
    qwen_attention_query_impl<__half>(input, output, elements);
}
extern "C" __global__ void qwen_attention_query_bf16(
    const float* input, __nv_bfloat16* output, const int elements
) {
    qwen_attention_query_impl<__nv_bfloat16>(input, output, elements);
}

// The cuBLAS attention path materializes one 16-bit score/probability matrix per
// GQA group. Keeping it 16-bit lets both QK^T and PV use tensor cores and halves
// score traffic. One block normalizes one query head.
template<typename T>
__device__ void kv_attention_softmax_impl(
    T* scores, const int heads, const int tokens
) {
    const int head = blockIdx.x;
    if (head >= heads || tokens <= 0) return;
    __shared__ float reduction[256];
    T* row = scores + (long long)head * tokens;
    float maximum = -3.402823466e+38F;
    for (int token = threadIdx.x; token < tokens; token += blockDim.x)
        maximum = fmaxf(maximum, kv_cublas_to_float<T>(row[token]));
    reduction[threadIdx.x] = maximum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            reduction[threadIdx.x] =
                fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + stride]);
        __syncthreads();
    }
    maximum = reduction[0];
    float denominator = 0.0f;
    for (int token = threadIdx.x; token < tokens; token += blockDim.x) {
        const float probability =
            __expf(kv_cublas_to_float<T>(row[token]) - maximum);
        row[token] = kv_cublas_from_float<T>(probability);
        denominator += probability;
    }
    reduction[threadIdx.x] = denominator;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
    }
    const float inverse = 1.0f / reduction[0];
    for (int token = threadIdx.x; token < tokens; token += blockDim.x)
        row[token] = kv_cublas_from_float<T>(
            kv_cublas_to_float<T>(row[token]) * inverse);
}
extern "C" __global__ void kv_attention_softmax_f16(
    __half* scores, const int heads, const int tokens
) {
    kv_attention_softmax_impl<__half>(scores, heads, tokens);
}
extern "C" __global__ void kv_attention_softmax_bf16(
    __nv_bfloat16* scores, const int heads, const int tokens
) {
    kv_attention_softmax_impl<__nv_bfloat16>(scores, heads, tokens);
}

// Tensor-core prefill attention packs a small query-row tile so every KV head
// owns one contiguous [head_dim, tile_rows * GQA_group] matrix.  That layout
// lets one strided-batched GEMM cover all heads instead of launching a GEMM per
// query row.
extern "C" __global__ void qwen_attention_prefill_pack_f16(
    const float* queries, __half* packed, const int tile_start,
    const int tile_rows, const int heads, const int kv_heads,
    const int head_dim
) {
    const int elements = tile_rows * heads * head_dim;
    const int group = heads / kv_heads;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < elements; index += blockDim.x * gridDim.x) {
        const int dimension = index % head_dim;
        const int head = (index / head_dim) % heads;
        const int row = index / (heads * head_dim);
        const int kv_head = head / group;
        const int group_head = head - kv_head * group;
        const long long column = (long long)row * group + group_head;
        packed[((long long)kv_head * tile_rows * group + column) * head_dim
               + dimension] =
            __float2half(queries[((long long)tile_start + row) * heads * head_dim
                                + (long long)head * head_dim + dimension]);
    }
}

// Scores are the column-major cuBLAS result
// [kv_head][token][tile_row, group_head].  Normalize only the causally visible
// prefix for each query and zero the masked tail before the PV GEMM.
extern "C" __global__ void kv_attention_prefill_softmax_f16(
    const float* scores, __half* probabilities,
    const int tile_start, const int tile_rows,
    const int heads, const int kv_heads, const int tokens,
    const int base_position
) {
    const int head = blockIdx.x;
    const int row_index = blockIdx.y;
    if (head >= heads || row_index >= tile_rows || tokens <= 0) return;
    const int group = heads / kv_heads;
    const int kv_head = head / group;
    const int group_head = head - kv_head * group;
    const int column = row_index * group + group_head;
    const float* row = scores
        + (long long)kv_head * tokens * tile_rows * group
        + (long long)column * tokens;
    __half* output = probabilities
        + (long long)kv_head * tokens * tile_rows * group
        + (long long)column * tokens;
    const int visible = min(tokens, base_position + tile_start + row_index + 1);
    __shared__ float reduction[256];
    float maximum = -3.402823466e+38F;
    for (int token = threadIdx.x; token < visible; token += blockDim.x)
        maximum = fmaxf(maximum, row[token]);
    reduction[threadIdx.x] = maximum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            reduction[threadIdx.x] =
                fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + stride]);
        __syncthreads();
    }
    maximum = reduction[0];
    float denominator = 0.0f;
    for (int token = threadIdx.x; token < visible; token += blockDim.x) {
        const float probability = __expf(row[token] - maximum);
        output[token] = __float2half(probability);
        denominator += probability;
    }
    for (int token = visible + threadIdx.x; token < tokens;
         token += blockDim.x)
        output[token] = __float2half(0.0f);
    reduction[threadIdx.x] = denominator;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
    }
    const float inverse = 1.0f / reduction[0];
    for (int token = threadIdx.x; token < visible; token += blockDim.x)
        output[token] = __float2half(__half2float(output[token]) * inverse);
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Flash-blocked variant of the prefill softmax: the visible prefix is walked
// in position blocks so the materialized score tile is bounded by the block,
// not by the context -- which is what let the caller's 16-row query tile
// collapse to 3 rows at 70k tokens and stream the whole cache per 3 queries.
// Per (head, query row) the kernel keeps a running maximum M and denominator
// S in `state` ([tile_row][head][2]) across blocks, writes this block's
// probabilities already on the new-M scale (so the PV GEMM accumulates
// directly), and leaves exp(M_old - M_new) in `rescale` for the accumulator
// fix-up that must run before that GEMM. The final normalize (divide by S)
// happens in the unpack. Same numerics as one big softmax, reassociated.
extern "C" __global__ void kv_attention_prefill_block_softmax_f16(
    const float* scores, __half* probabilities, float* state, float* rescale,
    const int tile_start, const int tile_rows,
    const int heads, const int kv_heads,
    const int block_start, const int block_tokens,
    const int base_position, const int attention_window
) {
    const int head = blockIdx.x;
    const int row_index = blockIdx.y;
    if (head >= heads || row_index >= tile_rows || block_tokens <= 0) return;
    const int group = heads / kv_heads;
    const int kv_head = head / group;
    const int group_head = head - kv_head * group;
    const int column = row_index * group + group_head;
    const float* row = scores
        + (long long)kv_head * block_tokens * tile_rows * group
        + (long long)column * block_tokens;
    __half* output = probabilities
        + (long long)kv_head * block_tokens * tile_rows * group
        + (long long)column * block_tokens;
    const int visible_global = base_position + tile_start + row_index + 1;
    const int visible = min(block_tokens, visible_global - block_start);
    const int first_visible = attention_window > 0
        ? max(0, base_position + tile_start + row_index - attention_window + 1)
        : 0;
    const int skip = max(0, first_visible - block_start);
    const int slot = row_index * heads + head;
    __shared__ float reduction[256];
    float maximum = -3.402823466e+38F;
    for (int token = max(static_cast<int>(threadIdx.x), skip); token < visible; token += blockDim.x)
        maximum = fmaxf(maximum, row[token]);
    reduction[threadIdx.x] = maximum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            reduction[threadIdx.x] =
                fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + stride]);
        __syncthreads();
    }
    const bool first = block_start == 0;
    const float previous_maximum = first ? -3.402823466e+38F : state[slot * 2];
    const float previous_sum = first ? 0.0f : state[slot * 2 + 1];
    const float new_maximum = fmaxf(previous_maximum, reduction[0]);
    float denominator = 0.0f;
    for (int token = max(static_cast<int>(threadIdx.x), skip); token < visible; token += blockDim.x) {
        const float probability = __expf(row[token] - new_maximum);
        output[token] = __float2half(probability);
        denominator += probability;
    }
    for (int token = threadIdx.x; token < block_tokens; token += blockDim.x)
        if (token < skip || token >= visible)
            output[token] = __float2half(0.0f);
    reduction[threadIdx.x] = denominator;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        // A fully masked block (visible <= 0) keeps the running state and
        // contributes zero probabilities; the correction is exp(M - M) = 1.
        const float correction =
            first ? 0.0f : __expf(previous_maximum - new_maximum);
        state[slot * 2] = new_maximum;
        state[slot * 2 + 1] = previous_sum * correction + reduction[0];
        rescale[slot] = correction;
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// The bf16 twins of the two kernels above. The tensor-core prefill path hands
// the KV cache straight to cuBLAS, so its element type has to be the cache's:
// an f16 pack against a bf16 cache is not a slow path, it is the wrong bits.
// Generated from one macro rather than copied, because the only difference is
// the conversion and a divergence between them would be silent -- the GEMM
// would still run.
#define FLYWEIGHT_PREFILL_TYPED(SUFFIX, ELEMENT, TO_ELEMENT)                   \
extern "C" __global__ void qwen_attention_prefill_pack_##SUFFIX(               \
    const float* queries, ELEMENT* packed, const int tile_start,               \
    const int tile_rows, const int heads, const int kv_heads,                  \
    const int head_dim                                                         \
) {                                                                            \
    const int elements = tile_rows * heads * head_dim;                         \
    const int group = heads / kv_heads;                                        \
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;                    \
         index < elements; index += blockDim.x * gridDim.x) {                  \
        const int dimension = index % head_dim;                                \
        const int head = (index / head_dim) % heads;                           \
        const int row = index / (heads * head_dim);                            \
        const int kv_head = head / group;                                      \
        const int group_head = head - kv_head * group;                         \
        const long long column = (long long)row * group + group_head;          \
        packed[((long long)kv_head * tile_rows * group + column) * head_dim    \
               + dimension] =                                                  \
            TO_ELEMENT(queries[((long long)tile_start + row) * heads * head_dim\
                               + (long long)head * head_dim + dimension]);     \
    }                                                                          \
}                                                                              \
extern "C" __global__ void kv_attention_prefill_block_softmax_##SUFFIX(        \
    const float* scores, ELEMENT* probabilities, float* state, float* rescale, \
    const int tile_start, const int tile_rows,                                 \
    const int heads, const int kv_heads,                                       \
    const int block_start, const int block_tokens,                             \
    const int base_position, const int attention_window                       \
) {                                                                            \
    const int head = blockIdx.x;                                               \
    const int row_index = blockIdx.y;                                          \
    if (head >= heads || row_index >= tile_rows || block_tokens <= 0) return;  \
    const int group = heads / kv_heads;                                        \
    const int kv_head = head / group;                                          \
    const int group_head = head - kv_head * group;                             \
    const int column = row_index * group + group_head;                         \
    const float* row = scores                                                  \
        + (long long)kv_head * block_tokens * tile_rows * group                \
        + (long long)column * block_tokens;                                    \
    ELEMENT* output = probabilities                                            \
        + (long long)kv_head * block_tokens * tile_rows * group                \
        + (long long)column * block_tokens;                                    \
    const int visible_global = base_position + tile_start + row_index + 1;     \
    const int visible = min(block_tokens, visible_global - block_start);       \
    const int first_visible = attention_window > 0                         \
        ? max(0, base_position + tile_start + row_index - attention_window + 1) \
        : 0;                                                                  \
    const int skip = max(0, first_visible - block_start);                    \
    const int slot = row_index * heads + head;                                 \
    __shared__ float reduction[256];                                           \
    float maximum = -3.402823466e+38F;                                         \
    for (int token = max(static_cast<int>(threadIdx.x), skip); token < visible; token += blockDim.x) \
        maximum = fmaxf(maximum, row[token]);                                  \
    reduction[threadIdx.x] = maximum;                                          \
    __syncthreads();                                                           \
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {              \
        if (threadIdx.x < stride)                                              \
            reduction[threadIdx.x] =                                           \
                fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + stride]);\
        __syncthreads();                                                       \
    }                                                                          \
    const bool first = block_start == 0;                                       \
    const float previous_maximum = first ? -3.402823466e+38F : state[slot * 2];\
    const float previous_sum = first ? 0.0f : state[slot * 2 + 1];             \
    const float new_maximum = fmaxf(previous_maximum, reduction[0]);           \
    float denominator = 0.0f;                                                  \
    for (int token = max(static_cast<int>(threadIdx.x), skip); token < visible; token += blockDim.x) { \
        const float probability = __expf(row[token] - new_maximum);            \
        output[token] = TO_ELEMENT(probability);                               \
        denominator += probability;                                            \
    }                                                                          \
    for (int token = threadIdx.x; token < block_tokens; token += blockDim.x)   \
        if (token < skip || token >= visible)                                  \
            output[token] = TO_ELEMENT(0.0f);                                  \
    reduction[threadIdx.x] = denominator;                                      \
    __syncthreads();                                                           \
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {              \
        if (threadIdx.x < stride)                                              \
            reduction[threadIdx.x] += reduction[threadIdx.x + stride];         \
        __syncthreads();                                                       \
    }                                                                          \
    if (threadIdx.x == 0) {                                                    \
        const float correction =                                               \
            first ? 0.0f : __expf(previous_maximum - new_maximum);             \
        state[slot * 2] = new_maximum;                                         \
        state[slot * 2 + 1] = previous_sum * correction + reduction[0];        \
        rescale[slot] = correction;                                            \
    }                                                                          \
}

FLYWEIGHT_PREFILL_TYPED(bf16, __nv_bfloat16, __float2bfloat16)

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(

// Multiply the packed flash accumulator by this block's exp(M_old - M_new)
// before the PV GEMM adds the block's contribution on the new scale.
extern "C" __global__ void qwen_attention_prefill_rescale(
    float* packed, const float* rescale, const int tile_rows,
    const int heads, const int kv_heads, const int head_dim
) {
    const int elements = tile_rows * heads * head_dim;
    const int group = heads / kv_heads;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < elements; index += blockDim.x * gridDim.x) {
        const int dimension = index % head_dim;
        const int column = index / head_dim % (tile_rows * group);
        const int kv_head = index / (head_dim * tile_rows * group);
        const int row = column / group;
        const int head = kv_head * group + column - row * group;
        packed[((long long)kv_head * tile_rows * group + column) * head_dim
               + dimension] *= rescale[row * heads + head];
    }
}

// Convert the column-major PV result back to row/head order, optionally
// applying Qwen's attention gate while the value is already in a register.
//
// GATE=false exists for the turbo cache path: its values are stored rotated, so
// the result has to be inverse-rotated before any elementwise nonlinearity, and
// the gate is a sigmoid. Fusing the gate here would apply it one step too early
// and silently corrupt the output.
template<bool GATE>
__device__ void qwen_attention_prefill_unpack_impl(
    const float* packed, const float* gates, float* output,
    const int tile_start, const int tile_rows, const int heads,
    const int kv_heads, const int head_dim
) {
    const int elements = tile_rows * heads * head_dim;
    const int group = heads / kv_heads;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < elements; index += blockDim.x * gridDim.x) {
        const int dimension = index % head_dim;
        const int head = (index / head_dim) % heads;
        const int row = index / (heads * head_dim);
        const int kv_head = head / group;
        const int group_head = head - kv_head * group;
        const long long column = (long long)row * group + group_head;
        const float value =
            packed[((long long)kv_head * tile_rows * group + column) * head_dim
                   + dimension];
        const long long destination =
            ((long long)tile_start + row) * heads * head_dim
            + (long long)head * head_dim + dimension;
        if (GATE) {
            const float gate = fminf(80.0f, fmaxf(-80.0f, gates[destination]));
            output[destination] = value / (1.0f + expf(-gate));
        } else {
            output[destination] = value;
        }
    }
}
extern "C" __global__ void qwen_attention_prefill_unpack_gate(
    const float* packed, const float* gates, float* output,
    const int tile_start, const int tile_rows, const int heads,
    const int kv_heads, const int head_dim
) {
    qwen_attention_prefill_unpack_impl<true>(
        packed, gates, output, tile_start, tile_rows, heads, kv_heads, head_dim);
}

// Flash-blocked unpack: the accumulator holds sum(p * V) with p on the final
// maximum's scale but unnormalized; divide by the running denominator from
// the block-softmax state while the value is in a register.
template<bool GATE>
__device__ void qwen_attention_prefill_unpack_norm_impl(
    const float* packed, const float* gates, const float* state, float* output,
    const int tile_start, const int tile_rows, const int heads,
    const int kv_heads, const int head_dim
) {
    const int elements = tile_rows * heads * head_dim;
    const int group = heads / kv_heads;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < elements; index += blockDim.x * gridDim.x) {
        const int dimension = index % head_dim;
        const int head = (index / head_dim) % heads;
        const int row = index / (heads * head_dim);
        const int kv_head = head / group;
        const int group_head = head - kv_head * group;
        const long long column = (long long)row * group + group_head;
        const float denominator = state[(row * heads + head) * 2 + 1];
        const float value =
            packed[((long long)kv_head * tile_rows * group + column) * head_dim
                   + dimension] / denominator;
        const long long destination =
            ((long long)tile_start + row) * heads * head_dim
            + (long long)head * head_dim + dimension;
        if (GATE) {
            const float gate = fminf(80.0f, fmaxf(-80.0f, gates[destination]));
            output[destination] = value / (1.0f + expf(-gate));
        } else {
            output[destination] = value;
        }
    }
}
extern "C" __global__ void qwen_attention_prefill_unpack_gate_norm(
    const float* packed, const float* gates, const float* state, float* output,
    const int tile_start, const int tile_rows, const int heads,
    const int kv_heads, const int head_dim
) {
    qwen_attention_prefill_unpack_norm_impl<true>(
        packed, gates, state, output, tile_start, tile_rows, heads, kv_heads,
        head_dim);
}
extern "C" __global__ void qwen_attention_prefill_unpack_norm(
    const float* packed, const float* gates, const float* state, float* output,
    const int tile_start, const int tile_rows, const int heads,
    const int kv_heads, const int head_dim
) {
    qwen_attention_prefill_unpack_norm_impl<false>(
        packed, gates, state, output, tile_start, tile_rows, heads, kv_heads,
        head_dim);
}
extern "C" __global__ void qwen_attention_prefill_unpack(
    const float* packed, const float* gates, float* output,
    const int tile_start, const int tile_rows, const int heads,
    const int kv_heads, const int head_dim
) {
    qwen_attention_prefill_unpack_impl<false>(
        packed, gates, output, tile_start, tile_rows, heads, kv_heads, head_dim);
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
template<typename KT, typename VT, int maximum_head_dim = 128>
__device__ void kv_attention_fused_tiles_impl(
    const float* query,
    const KT* keys,
    const VT* values,
    float* partial,
    const int heads,
    const int kv_heads,
    const int head_dim,
    const int tokens,
    const int capacity,
    const int first,
    const float scale
) {
    constexpr int warp_count = 8;
    // One register slot per 32-lane sweep of the head dimension. Templating
    // this rather than fixing it at 128 is what lets a 256-dim head (Qwen3.6)
    // use the split-K path at all; it used to fall through to cuBLAS, which
    // reaches only ~35% of this card's read bandwidth on so skinny a GEMV.
    constexpr int parts = maximum_head_dim / 32;
    constexpr int tokens_per_tile = 1024;
    const int head = blockIdx.x;
    const int tile = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (head >= heads || head_dim > maximum_head_dim || (head_dim & 31) != 0)
        return;

    const int tile_begin = tile * tokens_per_tile;
    const int tile_end = min(tokens, tile_begin + tokens_per_tile);
    const int kv_head = head / (heads / kv_heads);
    const float* q = query + head * head_dim;
    float accumulator[parts];
    #pragma unroll
    for (int part = 0; part < parts; ++part) accumulator[part] = 0.0f;
    float maximum = -3.402823466e+38F;
    float denominator = 0.0f;

    for (int token = tile_begin + warp;
         token < tile_end;
         token += warp_count) {
        int slot = first + token;
        if (slot >= capacity) slot -= capacity;
        const long long row = (long long)kv_head * capacity + slot;
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(        float dot = 0.0f;
        #pragma unroll
        for (int part = 0; part < parts; ++part) {
            const int dimension = lane + part * 32;
            if (dimension < head_dim)
                dot += q[dimension]
                    * kv_fused_load(keys, row, dimension, head_dim);
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        const float score =
            __shfl_sync(0xffffffff, dot, 0) * scale;
        const float next_maximum = fmaxf(maximum, score);
        const float old_scale = maximum == -3.402823466e+38F
            ? 0.0f : __expf(maximum - next_maximum);
        const float token_scale = __expf(score - next_maximum);
        denominator = denominator * old_scale + token_scale;

        #pragma unroll
        for (int part = 0; part < parts; ++part) {
            const int dimension = lane + part * 32;
            if (dimension < head_dim) {
                accumulator[part] = accumulator[part] * old_scale
                    + token_scale
                    * kv_fused_load(values, row, dimension, head_dim);
            }
        }
        maximum = next_maximum;
    }

    __shared__ float warp_maximum[warp_count];
    __shared__ float warp_denominator[warp_count];
    __shared__ float warp_scale[warp_count];
    __shared__ float merged_maximum;
    __shared__ float merged_denominator;
    __shared__ float partial_output[warp_count][maximum_head_dim];
    if (lane == 0) {
        warp_maximum[warp] = maximum;
        warp_denominator[warp] = denominator;
    }
    #pragma unroll
    for (int part = 0; part < parts; ++part) {
        const int dimension = lane + part * 32;
        if (dimension < head_dim)
            partial_output[warp][dimension] = accumulator[part];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float tile_maximum = warp_maximum[0];
        #pragma unroll
        for (int index = 1; index < warp_count; ++index)
            tile_maximum = fmaxf(tile_maximum, warp_maximum[index]);
        float tile_denominator = 0.0f;
        #pragma unroll
        for (int index = 0; index < warp_count; ++index) {
            const float factor = warp_denominator[index] == 0.0f
                ? 0.0f : __expf(warp_maximum[index] - tile_maximum);
            warp_scale[index] = factor;
            tile_denominator += warp_denominator[index] * factor;
        }
        merged_maximum = tile_maximum;
        merged_denominator = tile_denominator;
    }
    __syncthreads();

    const int tile_count = (tokens + tokens_per_tile - 1) / tokens_per_tile;
    float* record = partial
        + ((long long)head * tile_count + tile) * (maximum_head_dim + 2);
    if (threadIdx.x == 0) {
        record[0] = merged_maximum;
        record[1] = merged_denominator;
    }
    for (int dimension = threadIdx.x;
         dimension < head_dim;
         dimension += blockDim.x) {
        float result = 0.0f;
        #pragma unroll
        for (int index = 0; index < warp_count; ++index)
            result += partial_output[index][dimension] * warp_scale[index];
        record[dimension + 2] = result;
    }
}

// Decode one output row per warp (eight rows per block). The older low-bit
// kernels devoted all 256 threads to one row and paid two block barriers for
// every projection row. Keeping the same eight rows resident but reducing
// within a warp improves occupancy and removes shared-memory reductions.
#define FLYWEIGHT_LOWBIT_MATVEC_WARP(name, value_at) \
extern "C" __global__ void name( \
    const unsigned char* packed, const float* vector, float* output, \
    const int input_size, const int output_size \
) { \
    const int lane = threadIdx.x & 31; \
    const int warp = threadIdx.x >> 5; \
    const int row = blockIdx.x * 8 + warp; \
    if (row >= output_size) return; \
    float partial = 0.0f; \
    for (int input = lane; input < input_size; input += 32) \
        partial += value_at(packed, row * input_size + input) * vector[input]; \
    for (int offset = 16; offset > 0; offset >>= 1) \
        partial += __shfl_down_sync(0xffffffffu, partial, offset); \
    if (lane == 0) output[row] = partial; \
}
FLYWEIGHT_LOWBIT_MATVEC_WARP(q2k_matvec_transposed_warp, q2k_value)
FLYWEIGHT_LOWBIT_MATVEC_WARP(q3k_matvec_transposed_warp, q3k_value)
FLYWEIGHT_LOWBIT_MATVEC_WARP(q4k_matvec_transposed_warp, q4k_value)
FLYWEIGHT_LOWBIT_MATVEC_WARP(q20_matvec_transposed_warp, q20_value)
FLYWEIGHT_LOWBIT_MATVEC_WARP(iq2xxs_matvec_transposed_warp, iq2xxs_value)
FLYWEIGHT_LOWBIT_MATVEC_WARP(iq3xxs_matvec_transposed_warp, iq3xxs_value)
FLYWEIGHT_LOWBIT_MATVEC_WARP(iq2s_matvec_transposed_warp, iq2s_value)
FLYWEIGHT_LOWBIT_MATVEC_WARP(iq3s_matvec_transposed_warp, iq3s_value)
FLYWEIGHT_LOWBIT_MATVEC_WARP(iq2xs_matvec_transposed_warp, iq2xs_value)
FLYWEIGHT_LOWBIT_MATVEC_WARP(iq4xs_matvec_transposed_warp, iq4xs_value)
FLYWEIGHT_LOWBIT_MATVEC_WARP(iq4nl_matvec_transposed_warp, iq4nl_value)
FLYWEIGHT_LOWBIT_MATVEC_WARP(iq1m_matvec_transposed_warp, iq1m_value)
FLYWEIGHT_LOWBIT_MATVEC_WARP(iq1s_matvec_transposed_warp, iq1s_value)
// Q4_0 has no q40_value of its own: ggml_q4_0_load above is that decoder,
// named for the layout rather than the family because the Gemma kernels
// reached it first.
FLYWEIGHT_LOWBIT_MATVEC_WARP(q40_matvec_transposed_warp, ggml_q4_0_load)
#undef FLYWEIGHT_LOWBIT_MATVEC_WARP

extern "C" __global__ void q5k_matvec_transposed_warp(
    const unsigned char* packed, const float* vector, float* output,
    const int input_size, const int output_size
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= output_size) return;
    float partial =
        q5k_row_dot_warp(packed, vector, row, input_size, lane);
    for (int offset = 16; offset > 0; offset >>= 1)
        partial += __shfl_down_sync(0xffffffffu, partial, offset);
    if (lane == 0) output[row] = partial;
}

// Reuse each decoded weight across four prompt rows. This small register tile
// cuts quant decoding and global weight traffic by up to 4x without requiring
// a full dequantized copy of a dense matrix.
#define FLYWEIGHT_LOWBIT_MATMUL_ROWS(name, value_at) \
extern "C" __global__ void name( \
    const unsigned char* packed, const float* vectors, float* output, \
    const int input_size, const int output_size, const int rows \
) { \
    constexpr int tile_rows = 4; \
    const int output_row = blockIdx.x; \
    const int token_base = blockIdx.y * tile_rows; \
    if (output_row >= output_size || token_base >= rows) return; \
    float partial[tile_rows] = {0.0f, 0.0f, 0.0f, 0.0f}; \
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) { \
        const float weight = value_at( \
            packed, output_row * input_size + input); \
        for (int tile = 0; tile < tile_rows; ++tile) { \
            const int token = token_base + tile; \
            if (token < rows) \
                partial[tile] += weight * vectors[token * input_size + input]; \
        } \
    } \
    for (int tile = 0; tile < tile_rows; ++tile) { \
        partial[tile] = block_reduce_sum(partial[tile]); \
        if (threadIdx.x == 0 && token_base + tile < rows) \
            output[(token_base + tile) * output_size + output_row] = partial[tile]; \
    } \
}
FLYWEIGHT_LOWBIT_MATMUL_ROWS(q2k_matmul_rows, q2k_value)
FLYWEIGHT_LOWBIT_MATMUL_ROWS(q3k_matmul_rows, q3k_value)
FLYWEIGHT_LOWBIT_MATMUL_ROWS(q4k_matmul_rows, q4k_value)
FLYWEIGHT_LOWBIT_MATMUL_ROWS(q5k_matmul_rows, q5k_value)
FLYWEIGHT_LOWBIT_MATMUL_ROWS(q6k_matmul_rows, q6k_value)
FLYWEIGHT_LOWBIT_MATMUL_ROWS(iq2xxs_matmul_rows, iq2xxs_value)
FLYWEIGHT_LOWBIT_MATMUL_ROWS(iq3xxs_matmul_rows, iq3xxs_value)
FLYWEIGHT_LOWBIT_MATMUL_ROWS(iq2s_matmul_rows, iq2s_value)
FLYWEIGHT_LOWBIT_MATMUL_ROWS(iq3s_matmul_rows, iq3s_value)
FLYWEIGHT_LOWBIT_MATMUL_ROWS(iq2xs_matmul_rows, iq2xs_value)
FLYWEIGHT_LOWBIT_MATMUL_ROWS(iq4xs_matmul_rows, iq4xs_value)
FLYWEIGHT_LOWBIT_MATMUL_ROWS(iq1m_matmul_rows, iq1m_value)
FLYWEIGHT_LOWBIT_MATMUL_ROWS(iq1s_matmul_rows, iq1s_value)
FLYWEIGHT_LOWBIT_MATMUL_ROWS(iq4nl_matmul_rows, iq4nl_value)
FLYWEIGHT_LOWBIT_MATMUL_ROWS(q40_matmul_rows, ggml_q4_0_load)
FLYWEIGHT_LOWBIT_MATMUL_ROWS(q20_matmul_rows, q20_value)
#undef FLYWEIGHT_LOWBIT_MATMUL_ROWS

#define KV_ATTENTION_FUSED_TILES_W(name, KT, VT, WIDTH) \
extern "C" __global__ void name( \
    const float* query, const KT* keys, const VT* values, float* partial, \
    const int heads, const int kv_heads, const int head_dim, const int tokens, \
    const int capacity, const int first, const float scale \
) { \
    kv_attention_fused_tiles_impl<KT, VT, WIDTH>( \
        query, keys, values, partial, heads, kv_heads, head_dim, tokens, \
        capacity, first, scale \
    ); \
}
#define KV_ATTENTION_FUSED_TILES(name, KT, VT) \
    KV_ATTENTION_FUSED_TILES_W(name, KT, VT, 128) \
    KV_ATTENTION_FUSED_TILES_W(name##256, KT, VT, 256) \
    KV_ATTENTION_FUSED_TILES_W(name##512, KT, VT, 512)
KV_ATTENTION_FUSED_TILES(
    kv_attention_fused_f16_tiles, __half, __half
)
KV_ATTENTION_FUSED_TILES(
    kv_attention_fused_bf16_tiles, __nv_bfloat16, __nv_bfloat16
)
KV_ATTENTION_FUSED_TILES(
    kv_attention_fused_q8_tiles, unsigned char, unsigned char
)
#undef KV_ATTENTION_FUSED_TILES
#undef KV_ATTENTION_FUSED_TILES_W

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Turbo twin of the fused tiles kernel above. The cache rows live in the
// rotated (sign-flip + Walsh-Hadamard) domain, and the rotation is
// orthonormal, so the block rotates its query once into shared memory and
// every dot product happens in-place against the quantized rows; values
// accumulate still-rotated and the paired turbo merge applies the single
// inverse rotation per head. This is what replaces the cuBLAS staging path
// per decode step: that path first rewrites the whole cache window to f16
// (two O(context) launches, kv_dequant_turbo*_f16) and then reads the copy,
// where this grid reads each quantized row exactly once, directly.
template<int BITS, int maximum_head_dim>
__device__ void kv_attention_fused_turbo_tiles_impl(
    const float* query,
    const unsigned char* keys,
    const unsigned char* values,
    float* partial,
    const int heads,
    const int kv_heads,
    const int head_dim,
    const int tokens,
    const int capacity,
    const int first,
    const float scale
) {
    constexpr int warp_count = 8;
    constexpr int parts = maximum_head_dim / 32;
    constexpr int tokens_per_tile = 1024;
    const int head = blockIdx.x;
    const int tile = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    // Guards stay uniform across the block: every thread must reach the
    // __syncthreads inside turbo_fwht_shared below. head_dim is a power of
    // two wherever a turbo cache type is admitted, and the width dispatch
    // only sends 128/256/512 here, but the kernel re-checks rather than
    // trusting the host.
    if (head >= heads || head_dim > maximum_head_dim || head_dim < 32 ||
        (head_dim & (head_dim - 1)) != 0)
        return;
    __shared__ float rotated_query[maximum_head_dim];
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        rotated_query[d] = query[head * head_dim + d] * turbo_sign_d(d, 0u);
    __syncthreads();
    turbo_fwht_shared(rotated_query, head_dim);

    const int tile_begin = tile * tokens_per_tile;
    const int tile_end = min(tokens, tile_begin + tokens_per_tile);
    const int kv_head = head / (heads / kv_heads);
    const int row_bytes = (head_dim / 32) * turbo_block_bytes<BITS>();
    const unsigned char* key_base =
        keys + (long long)kv_head * capacity * row_bytes;
    const unsigned char* value_base =
        values + (long long)kv_head * capacity * row_bytes;
    float accumulator[parts];
    #pragma unroll
    for (int part = 0; part < parts; ++part) accumulator[part] = 0.0f;
    float maximum = -3.402823466e+38F;
    float denominator = 0.0f;

    for (int token = tile_begin + warp;
         token < tile_end;
         token += warp_count) {
        int slot = first + token;
        if (slot >= capacity) slot -= capacity;
        const unsigned char* key_row = key_base + (long long)slot * row_bytes;
        float dot = 0.0f;
        #pragma unroll
        for (int part = 0; part < parts; ++part) {
            const int dimension = lane + part * 32;
            if (dimension < head_dim)
                dot += rotated_query[dimension]
                    * kv_ld_turbo<BITS>(key_row, dimension);
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        const float score =
            __shfl_sync(0xffffffff, dot, 0) * scale;
        const float next_maximum = fmaxf(maximum, score);
        const float old_scale = maximum == -3.402823466e+38F
            ? 0.0f : __expf(maximum - next_maximum);
        const float token_scale = __expf(score - next_maximum);
        denominator = denominator * old_scale + token_scale;
        const unsigned char* value_row =
            value_base + (long long)slot * row_bytes;
        #pragma unroll
        for (int part = 0; part < parts; ++part) {
            const int dimension = lane + part * 32;
            if (dimension < head_dim)
                accumulator[part] = accumulator[part] * old_scale
                    + token_scale
                    * kv_ld_turbo<BITS>(value_row, dimension);
        }
        maximum = next_maximum;
    }

    __shared__ float warp_maximum[warp_count];
    __shared__ float warp_denominator[warp_count];
    __shared__ float warp_scale[warp_count];
    __shared__ float merged_maximum;
    __shared__ float merged_denominator;
    __shared__ float partial_output[warp_count][maximum_head_dim];
    if (lane == 0) {
        warp_maximum[warp] = maximum;
        warp_denominator[warp] = denominator;
    }
    #pragma unroll
    for (int part = 0; part < parts; ++part) {
        const int dimension = lane + part * 32;
        if (dimension < head_dim)
            partial_output[warp][dimension] = accumulator[part];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float tile_maximum = warp_maximum[0];
        #pragma unroll
        for (int index = 1; index < warp_count; ++index)
            tile_maximum = fmaxf(tile_maximum, warp_maximum[index]);
        float tile_denominator = 0.0f;
        #pragma unroll
        for (int index = 0; index < warp_count; ++index) {
            const float factor = warp_denominator[index] == 0.0f
                ? 0.0f : __expf(warp_maximum[index] - tile_maximum);
            warp_scale[index] = factor;
            tile_denominator += warp_denominator[index] * factor;
        }
        merged_maximum = tile_maximum;
        merged_denominator = tile_denominator;
    }
    __syncthreads();

    const int tile_count = (tokens + tokens_per_tile - 1) / tokens_per_tile;
    float* record = partial
        + ((long long)head * tile_count + tile) * (maximum_head_dim + 2);
    if (threadIdx.x == 0) {
        record[0] = merged_maximum;
        record[1] = merged_denominator;
    }
    for (int dimension = threadIdx.x;
         dimension < head_dim;
         dimension += blockDim.x) {
        float result = 0.0f;
        #pragma unroll
        for (int index = 0; index < warp_count; ++index)
            result += partial_output[index][dimension] * warp_scale[index];
        record[dimension + 2] = result;
    }
}

#define KV_ATTENTION_FUSED_TURBO_TILES_W(name, BITS, WIDTH) \
extern "C" __global__ void name( \
    const float* query, const unsigned char* keys, const unsigned char* values, \
    float* partial, \
    const int heads, const int kv_heads, const int head_dim, const int tokens, \
    const int capacity, const int first, const float scale \
) { \
    kv_attention_fused_turbo_tiles_impl<BITS, WIDTH>( \
        query, keys, values, partial, heads, kv_heads, head_dim, tokens, \
        capacity, first, scale \
    ); \
}
#define KV_ATTENTION_FUSED_TURBO_TILES(name, BITS) \
    KV_ATTENTION_FUSED_TURBO_TILES_W(name, BITS, 128) \
    KV_ATTENTION_FUSED_TURBO_TILES_W(name##256, BITS, 256) \
    KV_ATTENTION_FUSED_TURBO_TILES_W(name##512, BITS, 512)
KV_ATTENTION_FUSED_TURBO_TILES(kv_attention_fused_turbo3_tiles, 3)
KV_ATTENTION_FUSED_TURBO_TILES(kv_attention_fused_turbo4_tiles, 4)
#undef KV_ATTENTION_FUSED_TURBO_TILES
#undef KV_ATTENTION_FUSED_TURBO_TILES_W

// Merge for the turbo tiles: identical tile combine, but the combined vector
// is still in the rotated domain, so it lands in shared memory and takes the
// single inverse rotation -- R^-1 = R^T, Walsh-Hadamard first, then the
// value-stream sign flip -- before the store. Must be paired with the turbo
// tiles kernel of the same width, exactly like the plain merges.
template<int maximum_head_dim>
__device__ void kv_attention_fused_turbo_merge_impl(
    const float* partial,
    float* output,
    const int heads,
    const int head_dim,
    const int tile_count
) {
    constexpr int maximum_tiles = 512;
    const int head = blockIdx.x;
    if (head >= heads || head_dim > maximum_head_dim || head_dim < 32 ||
        (head_dim & (head_dim - 1)) != 0 ||
        tile_count <= 0 || tile_count > maximum_tiles)
        return;
    const int stride = maximum_head_dim + 2;
    const float* head_partial =
        partial + (long long)head * tile_count * stride;
    __shared__ float tile_scale[maximum_tiles];
    __shared__ float inverse_denominator;
    if (threadIdx.x == 0) {
        float maximum = head_partial[0];
        for (int tile = 1; tile < tile_count; ++tile)
            maximum = fmaxf(maximum, head_partial[tile * stride]);
        float denominator = 0.0f;
        for (int tile = 0; tile < tile_count; ++tile) {
            const float factor =
                __expf(head_partial[tile * stride] - maximum);
            tile_scale[tile] = factor;
            denominator += head_partial[tile * stride + 1] * factor;
        }
        inverse_denominator = 1.0f / denominator;
    }
    __syncthreads();
    __shared__ float accumulated[maximum_head_dim];
    for (int dimension = threadIdx.x;
         dimension < head_dim;
         dimension += blockDim.x) {
        float result = 0.0f;
        for (int tile = 0; tile < tile_count; ++tile) {
            result += head_partial[tile * stride + dimension + 2]
                * tile_scale[tile];
        }
        accumulated[dimension] = result * inverse_denominator;
    }
    __syncthreads();
    turbo_fwht_shared(accumulated, head_dim);
    for (int dimension = threadIdx.x;
         dimension < head_dim;
         dimension += blockDim.x)
        output[head * head_dim + dimension] =
            accumulated[dimension] * turbo_sign_d(dimension, 1u);
}

extern "C" __global__ void kv_attention_fused_turbo_merge(
    const float* partial, float* output,
    const int heads, const int head_dim, const int tile_count
) {
    kv_attention_fused_turbo_merge_impl<128>(
        partial, output, heads, head_dim, tile_count);
}
extern "C" __global__ void kv_attention_fused_turbo_merge256(
    const float* partial, float* output,
    const int heads, const int head_dim, const int tile_count
) {
    kv_attention_fused_turbo_merge_impl<256>(
        partial, output, heads, head_dim, tile_count);
}
extern "C" __global__ void kv_attention_fused_turbo_merge512(
    const float* partial, float* output,
    const int heads, const int head_dim, const int tile_count
) {
    kv_attention_fused_turbo_merge_impl<512>(
        partial, output, heads, head_dim, tile_count);
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// One token's cache row, decoded into `parts` registers -- the unit the kernel
// below shares across a whole GQA group.
template<typename T, int parts>
__device__ __forceinline__ void kv_fused_load_row(
    const T* cache, long long row, int head_dim, int lane, float* out
) {
    #pragma unroll
    for (int part = 0; part < parts; ++part) {
        const int dimension = lane + part * 32;
        out[part] = dimension < head_dim
            ? kv_fused_load(cache, row, dimension, head_dim) : 0.0f;
    }
}

// Grouped-query attention that keeps the *token* parallelism of the per-head
// kernel and still reads each cached row once.
//
// A kernel that shared the same bytes through shared memory -- one block per KV
// head, one warp per query head -- used to sit here, and it lost. Sharing that
// way costs the thing the per-head kernel had, eight warps walking a tile
// together, because each warp then walks the whole tile alone: at 49k it
// measured 705 us against the per-head kernel's 680 in the same run. It read an
// eighth of the bytes and came out behind.
//
// So share inside the warp instead. A warp still owns a token, as in the
// per-head kernel, but it loads and dequantizes that token's K and V rows into
// registers once and runs the whole group against them: one decode, `share` dot
// products, `share` online-softmax states. Same 8x traffic cut, no shared-memory
// round trip, and the block's warps stay on separate tokens.
//
// Measured at 49k on 2 KV heads of 8 query heads each, tiles plus merge,
// interleaved A/B, best of seven rounds (bench_attention_variants.py):
//
//     f16   per-head 739 us    rows 563 us    cuBLAS 320 us
//     q8    per-head 909 us    rows 528 us    (cuBLAS cannot read the cache)
//
// Both columns were later beaten by the fused tensor-core kernel further down,
// which shares rows the same way but hands the products to the mma units: 279
// and 309 us. This kernel is what serves the shapes that one does not -- a
// group that is not 8 wide, or a device below sm_75 -- and it stays the most
// accurate of the three, since it never rounds a probability to 16 bits at all.
// Note which column moved most: q8 is where a row costs the most to decode, so
// it is where decoding it once for the group is worth the most.
//
// What it costs is registers -- share*parts each for the queries and the
// accumulators, 216 at share 8 -- which caps an SM at eight warps. Two things
// that should have followed from that do not, and both were measured rather
// than reasoned: prefetching the next token's rows (2 and 4 deep) is inside the
// noise, and so is splitting the group across two warps to halve the registers.
// The kernel is therefore the simple form.
template<typename KT, typename VT, int maximum_head_dim, int share,
         int tokens_per_tile>
__device__ void kv_attention_gqa_rows_impl(
    const float* query,
    const KT* keys,
    const VT* values,
    float* partial,
    const int heads,
    const int kv_heads,
    const int head_dim,
    const int tokens,
    const int capacity,
    const int first,
    const float scale
) {
    constexpr int warp_count = 8;
    constexpr int parts = maximum_head_dim / 32;
    const int kv_head = blockIdx.x;
    const int tile = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (kv_head >= kv_heads || head_dim > maximum_head_dim ||
        (head_dim & 31) != 0 || heads != kv_heads * share)
        return;

    const int tile_begin = tile * tokens_per_tile;
    const int tile_end = min(tokens, tile_begin + tokens_per_tile);
    const int head_base = kv_head * share;

    float query_registers[share][parts];
    float accumulator[share][parts];
    float maximum[share];
    float denominator[share];
    #pragma unroll
    for (int index = 0; index < share; ++index) {
        const float* row = query + (long long)(head_base + index) * head_dim;
        #pragma unroll
        for (int part = 0; part < parts; ++part) {
            const int dimension = lane + part * 32;
            query_registers[index][part] =
                dimension < head_dim ? row[dimension] : 0.0f;
            accumulator[index][part] = 0.0f;
        }
        maximum[index] = -3.402823466e+38F;
        denominator[index] = 0.0f;
    }

    for (int token = tile_begin + warp;
         token < tile_end;
         token += warp_count) {
        int slot = first + token;
        if (slot >= capacity) slot -= capacity;
        const long long row = (long long)kv_head * capacity + slot;
        float key_row[parts];
        float value_row[parts];
        kv_fused_load_row<KT, parts>(keys, row, head_dim, lane, key_row);
        kv_fused_load_row<VT, parts>(values, row, head_dim, lane, value_row);
        #pragma unroll
        for (int index = 0; index < share; ++index) {
            float dot = 0.0f;
            #pragma unroll
            for (int part = 0; part < parts; ++part)
                dot += query_registers[index][part] * key_row[part];
            for (int offset = 16; offset > 0; offset >>= 1)
                dot += __shfl_down_sync(0xffffffff, dot, offset);
            const float score = __shfl_sync(0xffffffff, dot, 0) * scale;
            // Rescaling the running sums is only needed when this token raises
            // the maximum, which over a tile happens a handful of times. The
            // score is warp-uniform, so the branch is too, and skipping it
            // takes share*parts multiplies out of the common token.
            if (score > maximum[index]) {
                const float shrink = maximum[index] == -3.402823466e+38F
                    ? 0.0f : __expf(maximum[index] - score);
                denominator[index] *= shrink;
                #pragma unroll
                for (int part = 0; part < parts; ++part)
                    accumulator[index][part] *= shrink;
                maximum[index] = score;
            }
            const float token_scale = __expf(score - maximum[index]);
            denominator[index] += token_scale;
            #pragma unroll
            for (int part = 0; part < parts; ++part)
                accumulator[index][part] += token_scale * value_row[part];
        }
    }

    // The eight warps hold disjoint token sets of the same tile, so the block
    // combines their online-softmax states before publishing -- one record per
    // (head, tile), exactly the layout the per-head kernel writes.
    //
    // Publishing a record per warp instead would be the same arithmetic and no
    // shared memory, but eight times the records, and the partial buffer is
    // sized `heads * context` floats: at a full context that overruns it by 2x.
    // Merging one head at a time keeps the staging buffer at 8 KB rather than
    // the 64 KB all eight heads at once would take, and the barriers are paid
    // once per block, not once per token.
    __shared__ float warp_maximum[warp_count];
    __shared__ float warp_denominator[warp_count];
    __shared__ float warp_scale[warp_count];
    __shared__ float merged_maximum;
    __shared__ float merged_denominator;
    __shared__ float partial_output[warp_count][maximum_head_dim];
    const int tile_count = (tokens + tokens_per_tile - 1) / tokens_per_tile;
    #pragma unroll
    for (int index = 0; index < share; ++index) {
        __syncthreads();
        if (lane == 0) {
            warp_maximum[warp] = maximum[index];
            warp_denominator[warp] = denominator[index];
        }
        #pragma unroll
        for (int part = 0; part < parts; ++part) {
            const int dimension = lane + part * 32;
            if (dimension < head_dim)
                partial_output[warp][dimension] = accumulator[index][part];
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float tile_maximum = warp_maximum[0];
            #pragma unroll
            for (int other = 1; other < warp_count; ++other)
                tile_maximum = fmaxf(tile_maximum, warp_maximum[other]);
            float tile_denominator = 0.0f;
            #pragma unroll
            for (int other = 0; other < warp_count; ++other) {
                const float factor = warp_denominator[other] == 0.0f
                    ? 0.0f : __expf(warp_maximum[other] - tile_maximum);
                warp_scale[other] = factor;
                tile_denominator += warp_denominator[other] * factor;
            }
            merged_maximum = tile_maximum;
            merged_denominator = tile_denominator;
        }
        __syncthreads();
        float* record = partial
            + ((long long)(head_base + index) * tile_count + tile)
                * (maximum_head_dim + 2);
        if (threadIdx.x == 0) {
            record[0] = merged_maximum;
            record[1] = merged_denominator;
        }
        for (int dimension = threadIdx.x;
             dimension < head_dim;
             dimension += blockDim.x) {
            float result = 0.0f;
            #pragma unroll
            for (int other = 0; other < warp_count; ++other)
                result += partial_output[other][dimension] * warp_scale[other];
            record[dimension + 2] = result;
        }
    }
}

// Two tile widths per shape, and the host picks between them by arithmetic, not
// by preference. A block covers one (KV head, tile), so with two KV heads a
// 1024-token tile is eight blocks at 8k and cannot fill the device: measured,
// that shape is flat at ~170 us from 4k to 16k because it is one wave either
// way, and the 256-token tile runs 138 us where it runs 168. The wide twin
// exists for the one case the narrow one cannot serve: a tile costs a record of
// `head_dim + 2` floats and the partial buffer holds `heads * context`, so at a
// full context 256-token tiles overrun it by 0.8% and 512 is what fits.
#define KV_ATTENTION_GQA_ROWS(name, KT, VT, DIM, SHARE, TILE) \
extern "C" __global__ __launch_bounds__(256, 1) void name( \
    const float* query, const KT* keys, const VT* values, float* partial, \
    const int heads, const int kv_heads, const int head_dim, const int tokens, \
    const int capacity, const int first, const float scale \
) { \
    kv_attention_gqa_rows_impl<KT, VT, DIM, SHARE, TILE>( \
        query, keys, values, partial, heads, kv_heads, head_dim, tokens, \
        capacity, first, scale \
    ); \
}
#define KV_ATTENTION_GQA_ROWS_TYPE(suffix, KT, VT) \
    KV_ATTENTION_GQA_ROWS( \
        kv_attention_gqa_rows_##suffix##_256_s8_t256, KT, VT, 256, 8, 256) \
    KV_ATTENTION_GQA_ROWS( \
        kv_attention_gqa_rows_##suffix##_256_s8_t512, KT, VT, 256, 8, 512) \
    KV_ATTENTION_GQA_ROWS( \
        kv_attention_gqa_rows_##suffix##_256_s4_t256, KT, VT, 256, 4, 256) \
    KV_ATTENTION_GQA_ROWS( \
        kv_attention_gqa_rows_##suffix##_256_s4_t512, KT, VT, 256, 4, 512)
KV_ATTENTION_GQA_ROWS_TYPE(f16, __half, __half)
KV_ATTENTION_GQA_ROWS_TYPE(bf16, __nv_bfloat16, __nv_bfloat16)
KV_ATTENTION_GQA_ROWS_TYPE(q8, unsigned char, unsigned char)
#undef KV_ATTENTION_GQA_ROWS_TYPE
#undef KV_ATTENTION_GQA_ROWS
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// ---- Fused tensor-core decode attention -------------------------------------
//
// The grouped-rows kernel above shares each cached row across the query group
// and keeps the softmax in f32 registers, but it does the arithmetic with
// scalar FMAs and reaches 179 GB/s of a measured 483 GB/s wall. cuBLAS reaches
// 315, and pays for it by materializing the [heads x tokens] score matrix in
// memory as 16-bit -- which is where a bf16 cache loses 4.5e-4 of accuracy.
// Neither has to be given up: the products go through the tensor cores while
// the running max, denominator and output accumulator stay in f32 registers,
// and the score matrix never leaves them.
//
// The shape is what makes it fit. `mma.sync.m16n8k16` computes D[16x8] and the
// GQA group is exactly 8 wide, so the group fills the n dimension with nothing
// wasted:
//
//   scores  D[16 keys  x 8 queries] = K[16 keys x 16 dims] . Q[8 queries x dims]
//   output  D[16 dims  x 8 queries] = V^T[16 dims x 16 keys] . P[16 keys x 8 q]
//
// Three layout facts carry the whole kernel:
//
//  * V has to be transposed for the second product -- a cache row is contiguous
//    in dims, and the contraction is over keys. `ldmatrix.trans` does it for
//    free on the way out of shared memory, which is why V is staged there.
//  * The score fragment and the operand the second mma wants are the same
//    matrix under different thread mappings. `movmatrix` converts one to the
//    other in two instructions, with no round trip through memory.
//  * A thread's four score elements are (keys gid, gid+8) x (queries 2*tig,
//    2*tig+1), so a query's 16 keys live in the 8 lanes sharing its `tig`, and
//    the softmax reduction is a three-step butterfly over lanes 4/8/16 apart.
//
// The cache type only reaches the staging loop: K and V are widened to f16 on
// the way into shared, so f16, bf16 and q8_0 all run the same mma path, and a
// quantized row is still decoded exactly once per (token, KV head).
//
// Guarded like every one of its callers below, and for the same reason they
// are: this corpus is also compiled as host C++ for the CPU backend. GCC
// tolerated an unguarded body because nothing on the host path calls it, so the
// PTX string is never assembled -- but MSVC rejects GNU extended asm at parse
// time, which broke the whole Windows build on a function no host code runs.
__device__ __forceinline__ unsigned int kv_mma_shared_address(const void* source) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    unsigned int address;
    asm("{ .reg .u64 wide;\n"
        "  cvta.to.shared.u64 wide, %1;\n"
        "  cvt.u32.u64 %0, wide; }"
        : "=r"(address) : "l"(source));
    return address;
#else
    (void)source;
    return 0u;
#endif
}
__device__ __forceinline__ void kv_mma_ldmatrix(
    unsigned int* d, const void* source
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const unsigned int address = kv_mma_shared_address(source);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(address));
#else
    d[0] = d[1] = d[2] = d[3] = 0u;
#endif
}
// The same load with the four 8x8 blocks transposed on the way into the
// registers, which is how V arrives as V^T without ever being transposed in
// memory.
__device__ __forceinline__ void kv_mma_ldmatrix_trans(
    unsigned int* d, const void* source
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const unsigned int address = kv_mma_shared_address(source);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(address));
#else
    d[0] = d[1] = d[2] = d[3] = 0u;
#endif
}
__device__ __forceinline__ unsigned int kv_mma_movmatrix(unsigned int source) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    unsigned int result;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;"
        : "=r"(result) : "r"(source));
    return result;
#else
    return source;
#endif
}
// The operand type is the cache's own: a bf16 cache never passes through f16,
// which has a quarter of its exponent range. The accumulator is f32 either way.
__device__ __forceinline__ void kv_mma_m16n8k16(
    float* d, const unsigned int* a, const unsigned int* b, const __half*
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
#endif
}
__device__ __forceinline__ void kv_mma_m16n8k16(
    float* d, const unsigned int* a, const unsigned int* b, const __nv_bfloat16*
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
#endif
}
// Two halves in one 32-bit register, low element first, without
// __floats2half2_rn: the same corpus is compiled as host code for the CPU
// backend, where the half2 intrinsics do not exist.
template<typename Operand>
__device__ __forceinline__ unsigned int kv_mma_pack(float low, float high);
template<>
__device__ __forceinline__ unsigned int kv_mma_pack<__half>(float low, float high) {
    const __half first = __float2half(low);
    const __half second = __float2half(high);
    unsigned short bits[2];
    memcpy(&bits[0], &first, sizeof(unsigned short));
    memcpy(&bits[1], &second, sizeof(unsigned short));
    return (unsigned int)bits[0] | ((unsigned int)bits[1] << 16);
}
template<>
__device__ __forceinline__ unsigned int kv_mma_pack<__nv_bfloat16>(
    float low, float high
) {
    const __nv_bfloat16 first = __float2bfloat16(low);
    const __nv_bfloat16 second = __float2bfloat16(high);
    unsigned short bits[2];
    memcpy(&bits[0], &first, sizeof(unsigned short));
    memcpy(&bits[1], &second, sizeof(unsigned short));
    return (unsigned int)bits[0] | ((unsigned int)bits[1] << 16);
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Eight cache elements into eight halves. An f16 cache is already the mma's
// type, so that case is one 16-byte move and no conversion at all; the others
// widen on the way past. Overloads rather than a branch: the cache type is a
// template parameter of the caller, so the right one is picked at compile time.
__device__ __forceinline__ void kv_mma_load8(
    const __half* cache, long long row, int dimension, int head_dim, __half* out
) {
    *reinterpret_cast<uint4*>(out) =
        *reinterpret_cast<const uint4*>(cache + row * head_dim + dimension);
}
__device__ __forceinline__ void kv_mma_load8(
    const __nv_bfloat16* cache, long long row, int dimension, int head_dim,
    __nv_bfloat16* out
) {
    *reinterpret_cast<uint4*>(out) =
        *reinterpret_cast<const uint4*>(cache + row * head_dim + dimension);
}
__device__ __forceinline__ void kv_mma_load8(
    const unsigned char* cache, long long row, int dimension, int head_dim,
    __half* out
) {
    // One q8_0 block covers 32 elements, so eight of them share a scale: read
    // it once rather than once per element, which is the whole point of
    // decoding a row for the group instead of per query head.
    const unsigned char* block =
        cache + row * (head_dim / 32) * 34 + (dimension >> 5) * 34;
    const float factor = __half2float(*(const __half*)block);
    // The eight bytes sit at an even offset (34-byte blocks, steps of 8), so
    // four 2-byte loads rather than eight single bytes.
    // (unsigned short, not char2: the CPU backend compiles this header too.)
    const unsigned short* quantized =
        reinterpret_cast<const unsigned short*>(block + 2 + (dimension & 31));
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const unsigned short two = quantized[pair];
        out[2 * pair] = __float2half(factor * (float)(signed char)(two & 0xffu));
        out[2 * pair + 1] = __float2half(factor * (float)(signed char)(two >> 8));
    }
}
// Turbo is the same eight-wide load, but the row is a blocked codebook rather
// than q8_0. Eight consecutive elements stay inside one 32-wide block (the
// caller steps by 8), so the scale is read once, matching the q8 overload.
// The values are already in the rotated domain; the caller rotates the query
// to match and the turbo merge undoes it on the way out.
template<int BITS>
__device__ __forceinline__ void kv_mma_load8_turbo(
    const unsigned char* cache, long long row, int dimension, int head_dim,
    __half* out
) {
    const int bytes = turbo_block_bytes<BITS>();
    const unsigned char* block =
        cache + row * (head_dim / 32) * bytes + (dimension >> 5) * bytes;
    const float factor = __half2float(*reinterpret_cast<const __half*>(block));
    const int base = dimension & 31;
    #pragma unroll
    for (int step = 0; step < 8; ++step)
        out[step] = __float2half(
            factor * turbo_cb<BITS>(
                (int)turbo_unpack_d(block + 2, base + step, BITS)));
}

// One warp's 16-key window of the cache, widened into shared memory as f16.
// The row stride is padded so the eight rows an `ldmatrix` reads at once land
// in different banks; without it the load serializes eight ways.
template<typename T, typename Operand, int chunk_dims, int stride>
__device__ __forceinline__ void kv_mma_stage(
    const T* cache, Operand* destination, const int kv_head, const int capacity,
    const int first, const int base, const int live, const int dimension,
    const int head_dim, const int lane
) {
    constexpr int rows = 16;
    constexpr int groups = chunk_dims / 8;
    #pragma unroll
    for (int index = lane; index < rows * groups; index += 32) {
        const int row = index / groups;
        const int column = (index - row * groups) * 8;
        Operand* out = destination + row * stride + column;
        if (row >= live) {
            const uint4 zero = {0u, 0u, 0u, 0u};
            *reinterpret_cast<uint4*>(out) = zero;
            continue;
        }
        int slot = first + base + row;
        if (slot >= capacity) slot -= capacity;
        kv_mma_load8(cache, (long long)kv_head * capacity + slot,
                     dimension + column, head_dim, out);
    }
}
// Turbo twin of kv_mma_stage. Same padded layout, so the ldmatrix offsets in
// the attention kernel do not change with the codec.
template<int BITS, int chunk_dims, int stride>
__device__ __forceinline__ void kv_mma_stage_turbo(
    const unsigned char* cache, __half* destination, const int kv_head,
    const int capacity, const int first, const int base, const int live,
    const int dimension, const int head_dim, const int lane
) {
    constexpr int rows = 16;
    constexpr int groups = chunk_dims / 8;
    #pragma unroll
    for (int index = lane; index < rows * groups; index += 32) {
        const int row = index / groups;
        const int column = (index - row * groups) * 8;
        __half* out = destination + row * stride + column;
        if (row >= live) {
            const uint4 zero = {0u, 0u, 0u, 0u};
            *reinterpret_cast<uint4*>(out) = zero;
            continue;
        }
        int slot = first + base + row;
        if (slot >= capacity) slot -= capacity;
        kv_mma_load8_turbo<BITS>(
            cache, (long long)kv_head * capacity + slot,
            dimension + column, head_dim, out);
    }
}

// turbo_bits != 0 reads a turbo cache, the same way the 12-way kernel below
// does: each query head is rotated once into the store's basis (the dot is
// invariant under the shared rotation), K and V decode through the turbo
// staging, and the partial stays rotated for the turbo merge to undo.
template<typename KT, typename VT, typename Operand, int maximum_head_dim,
         int share, int tokens_per_tile, int turbo_bits = 0>
__device__ void kv_attention_gqa_mma_impl(
    const float* query,
    const KT* keys,
    const VT* values,
    float* partial,
    const int heads,
    const int kv_heads,
    const int head_dim,
    const int tokens,
    const int capacity,
    const int first,
    const float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int warp_count = 8;
    constexpr int keys_per_step = 16;
    constexpr int chunk_dims = 64;
    constexpr int chunks = maximum_head_dim / chunk_dims;
    constexpr int fragments = maximum_head_dim / 16;
    constexpr int stride = chunk_dims + 8;
    constexpr float negative = -3.402823466e+38F / 2.0f;

    const int kv_head = blockIdx.x;
    const int tile = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = lane >> 2;
    const int quad = lane & 3;
    const int block = lane >> 3;
    if (kv_head >= kv_heads || head_dim != maximum_head_dim ||
        heads != kv_heads * share)
        return;

    __shared__ Operand staged[warp_count][keys_per_step * stride];
    __shared__ float merged[warp_count][maximum_head_dim];
    __shared__ float warp_maximum[warp_count];
    __shared__ float warp_denominator[warp_count];
    __shared__ float warp_scale[warp_count];
    __shared__ float tile_maximum;
    __shared__ float tile_denominator;
    Operand* stage = staged[warp];

    const int tile_begin = tile * tokens_per_tile;
    const int tile_end = min(tokens, tile_begin + tokens_per_tile);
    const int head_base = kv_head * share;

    // Q as the second operand, once, scaled on the way in: lane `l` carries
    // query head `group` at dims 2*quad, +1, +8, +9 of every 16-dim step.
    unsigned int query_operand[fragments][2];
    if constexpr (turbo_bits > 0) {
        // Columns past `share` stay zero, as on the plain path below.
        __shared__ float rotated_query[maximum_head_dim];
        #pragma unroll
        for (int fragment = 0; fragment < fragments; ++fragment) {
            query_operand[fragment][0] = 0u;
            query_operand[fragment][1] = 0u;
        }
        for (int local = 0; local < share; ++local) {
            const float* src = query + (long long)(head_base + local) * head_dim;
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
                rotated_query[d] = src[d] * turbo_sign_d(d, 0u);
            __syncthreads();
            turbo_fwht_shared(rotated_query, head_dim);
            if (group == local) {
                #pragma unroll
                for (int fragment = 0; fragment < fragments; ++fragment) {
                    const int start = fragment * 16 + 2 * quad;
                    query_operand[fragment][0] = kv_mma_pack<Operand>(
                        rotated_query[start] * scale,
                        rotated_query[start + 1] * scale);
                    query_operand[fragment][1] = kv_mma_pack<Operand>(
                        rotated_query[start + 8] * scale,
                        rotated_query[start + 9] * scale);
                }
            }
            __syncthreads();
        }
    } else {
        // The mma's query dimension is eight columns wide. A group narrower
        // than that (4-way GQA) fills the first `share` and zeroes the rest,
        // so the spare columns cost their share of the tensor-core issue and
        // nothing else -- the merge below never reads them.
        const float* row = query + (long long)(head_base + (group < share ? group : 0)) * head_dim;
        const float column_scale = group < share ? scale : 0.0f;
        #pragma unroll
        for (int fragment = 0; fragment < fragments; ++fragment) {
            const int start = fragment * 16 + 2 * quad;
            query_operand[fragment][0] = kv_mma_pack<Operand>(
                row[start] * column_scale, row[start + 1] * column_scale);
            query_operand[fragment][1] = kv_mma_pack<Operand>(
                row[start + 8] * column_scale, row[start + 9] * column_scale);
        }
    }

    float output[fragments][4];
    #pragma unroll
    for (int fragment = 0; fragment < fragments; ++fragment) {
        #pragma unroll
        for (int element = 0; element < 4; ++element)
            output[fragment][element] = 0.0f;
    }
    float running_maximum[2] = {negative, negative};
    float running_denominator[2] = {0.0f, 0.0f};
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
    for (int base = tile_begin + warp * keys_per_step;
         base < tile_end;
         base += warp_count * keys_per_step) {
        const int live = min(keys_per_step, tile_end - base);
        float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int chunk = 0; chunk < chunks; ++chunk) {
            if constexpr (turbo_bits > 0)
                kv_mma_stage_turbo<turbo_bits, chunk_dims, stride>(
                    reinterpret_cast<const unsigned char*>(keys), stage,
                    kv_head, capacity, first, base, live,
                    chunk * chunk_dims, head_dim, lane);
            else
                kv_mma_stage<KT, Operand, chunk_dims, stride>(
                    keys, stage, kv_head, capacity, first, base, live,
                    chunk * chunk_dims, head_dim, lane);
            __syncwarp();
            #pragma unroll
            for (int step = 0; step < chunk_dims / 16; ++step) {
                unsigned int operand[4];
                kv_mma_ldmatrix(
                    operand,
                    stage + ((block & 1) * 8 + (lane & 7)) * stride
                          + step * 16 + (block >> 1) * 8);
                kv_mma_m16n8k16(
                    score, operand,
                    query_operand[chunk * (chunk_dims / 16) + step],
                    (const Operand*)nullptr);
            }
            __syncwarp();
        }

        // Element `l` is key base + 8*(l/2) + group, query 2*quad + (l%2).
        #pragma unroll
        for (int element = 0; element < 4; ++element) {
            if (8 * (element / 2) + group >= live) score[element] = negative;
        }
        float updated[2] = {fmaxf(score[0], score[2]), fmaxf(score[1], score[3])};
        // A query's keys are the eight lanes sharing this lane's `quad`.
        #pragma unroll
        for (int offset = 4; offset <= 16; offset <<= 1) {
            updated[0] = fmaxf(updated[0],
                __shfl_xor_sync(0xffffffff, updated[0], offset));
            updated[1] = fmaxf(updated[1],
                __shfl_xor_sync(0xffffffff, updated[1], offset));
        }
        float rescale[2];
        #pragma unroll
        for (int column = 0; column < 2; ++column) {
            updated[column] = fmaxf(running_maximum[column], updated[column]);
            rescale[column] = __expf(running_maximum[column] - updated[column]);
            running_maximum[column] = updated[column];
            running_denominator[column] *= rescale[column];
        }
        #pragma unroll
        for (int fragment = 0; fragment < fragments; ++fragment) {
            #pragma unroll
            for (int element = 0; element < 4; ++element)
                output[fragment][element] *= rescale[element & 1];
        }
        float probability[4];
        #pragma unroll
        for (int element = 0; element < 4; ++element)
            probability[element] =
                __expf(score[element] - running_maximum[element & 1]);
        float sum[2] = {probability[0] + probability[2],
                        probability[1] + probability[3]};
        #pragma unroll
        for (int offset = 4; offset <= 16; offset <<= 1) {
            sum[0] += __shfl_xor_sync(0xffffffff, sum[0], offset);
            sum[1] += __shfl_xor_sync(0xffffffff, sum[1], offset);
        }
        running_denominator[0] += sum[0];
        running_denominator[1] += sum[1];

        // Same matrix, other thread mapping: scores are (key, query) per lane,
        // the second mma wants (query, key).
        unsigned int probability_operand[2];
        probability_operand[0] = kv_mma_movmatrix(
            kv_mma_pack<Operand>(probability[0], probability[1]));
        probability_operand[1] = kv_mma_movmatrix(
            kv_mma_pack<Operand>(probability[2], probability[3]));

        #pragma unroll
        for (int chunk = 0; chunk < chunks; ++chunk) {
            if constexpr (turbo_bits > 0)
                kv_mma_stage_turbo<turbo_bits, chunk_dims, stride>(
                    reinterpret_cast<const unsigned char*>(values), stage,
                    kv_head, capacity, first, base, live,
                    chunk * chunk_dims, head_dim, lane);
            else
                kv_mma_stage<VT, Operand, chunk_dims, stride>(
                    values, stage, kv_head, capacity, first, base, live,
                    chunk * chunk_dims, head_dim, lane);
            __syncwarp();
            #pragma unroll
            for (int step = 0; step < chunk_dims / 16; ++step) {
                unsigned int operand[4];
                kv_mma_ldmatrix_trans(
                    operand,
                    stage + ((block >> 1) * 8 + (lane & 7)) * stride
                          + step * 16 + (block & 1) * 8);
                kv_mma_m16n8k16(
                    output[chunk * (chunk_dims / 16) + step], operand,
                    probability_operand, (const Operand*)nullptr);
            }
            __syncwarp();
        }
    }
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
    // One query head at a time, so the cross-warp merge needs one 256-float
    // staging row per warp rather than eight. A query's output lives in the
    // lanes whose `quad` is its column pair; dims are 16*fragment + group and
    // + 8 + group.
    const int tile_count = (tokens + tokens_per_tile - 1) / tokens_per_tile;
    #pragma unroll
    for (int index = 0; index < share; ++index) {
        __syncthreads();
        if (quad == index / 2) {
            if (group == 0) {
                warp_maximum[warp] = running_maximum[index & 1];
                warp_denominator[warp] = running_denominator[index & 1];
            }
            #pragma unroll
            for (int fragment = 0; fragment < fragments; ++fragment) {
                merged[warp][fragment * 16 + group] =
                    output[fragment][index & 1];
                merged[warp][fragment * 16 + 8 + group] =
                    output[fragment][2 + (index & 1)];
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float maximum = warp_maximum[0];
            #pragma unroll
            for (int other = 1; other < warp_count; ++other)
                maximum = fmaxf(maximum, warp_maximum[other]);
            float denominator = 0.0f;
            #pragma unroll
            for (int other = 0; other < warp_count; ++other) {
                const float factor = warp_denominator[other] == 0.0f
                    ? 0.0f : __expf(warp_maximum[other] - maximum);
                warp_scale[other] = factor;
                denominator += warp_denominator[other] * factor;
            }
            tile_maximum = maximum;
            tile_denominator = denominator;
        }
        __syncthreads();
        float* record = partial
            + ((long long)(head_base + index) * tile_count + tile)
                * (maximum_head_dim + 2);
        if (threadIdx.x == 0) {
            record[0] = tile_maximum;
            record[1] = tile_denominator;
        }
        for (int dimension = threadIdx.x;
             dimension < head_dim;
             dimension += blockDim.x) {
            float result = 0.0f;
            #pragma unroll
            for (int other = 0; other < warp_count; ++other)
                result += merged[other][dimension] * warp_scale[other];
            record[dimension + 2] = result;
        }
    }
#else
    // No tensor cores to run this on. The host checks the same floor before it
    // selects the kernel, so reaching here means the check was skipped.
    (void)query; (void)keys; (void)values; (void)partial; (void)heads;
    (void)kv_heads; (void)head_dim; (void)tokens; (void)capacity; (void)first;
    (void)scale;
#endif
}

// 16 query heads per KV head (Muse Glimmer: 32/2 at head_dim 128). m16n8k16's
// N is 8, so the group is two bands of 8 that share one load of K and of V.
// The softmax state and the output accumulator stay in f32, one pair per
// band; the score matrix is never written out. A 128-token tile is the
// grain that keeps all eight warps busy (8 * 16 keys) while still giving a
// 2-KV-head model enough blocks to occupy the GPU.
template<typename KT, typename VT, typename Operand, int maximum_head_dim,
         int tokens_per_tile>
__device__ void kv_attention_gqa_mma16_impl(
    const float* query,
    const KT* keys,
    const VT* values,
    float* partial,
    const int heads,
    const int kv_heads,
    const int head_dim,
    const int tokens,
    const int capacity,
    const int first,
    const float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int warp_count = 8;
    constexpr int keys_per_step = 16;
    constexpr int chunk_dims = 64;
    constexpr int chunks = maximum_head_dim / chunk_dims;
    constexpr int fragments = maximum_head_dim / 16;
    constexpr int stride = chunk_dims + 8;
    constexpr int bands = 2;
    constexpr int band_share = 8;
    constexpr float negative = -3.402823466e+38F / 2.0f;

    const int kv_head = blockIdx.x;
    const int tile = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = lane >> 2;
    const int quad = lane & 3;
    const int block = lane >> 3;
    if (kv_head >= kv_heads || head_dim != maximum_head_dim ||
        heads != kv_heads * (bands * band_share))
        return;

    __shared__ Operand staged[warp_count][keys_per_step * stride];
    __shared__ float merged[warp_count][maximum_head_dim];
    __shared__ float warp_maximum[warp_count];
    __shared__ float warp_denominator[warp_count];
    __shared__ float warp_scale[warp_count];
    __shared__ float tile_maximum;
    __shared__ float tile_denominator;
    Operand* stage = staged[warp];

    const int tile_begin = tile * tokens_per_tile;
    const int tile_end = min(tokens, tile_begin + tokens_per_tile);
    const int head_base = kv_head * (bands * band_share);

    unsigned int query_operand[bands][fragments][2];
    #pragma unroll
    for (int band = 0; band < bands; ++band) {
        const float* row = query
            + (long long)(head_base + band * band_share + group) * head_dim;
        #pragma unroll
        for (int fragment = 0; fragment < fragments; ++fragment) {
            const int start = fragment * 16 + 2 * quad;
            query_operand[band][fragment][0] = kv_mma_pack<Operand>(
                row[start] * scale, row[start + 1] * scale);
            query_operand[band][fragment][1] = kv_mma_pack<Operand>(
                row[start + 8] * scale, row[start + 9] * scale);
        }
    }

    float output[bands][fragments][4];
    #pragma unroll
    for (int band = 0; band < bands; ++band) {
        #pragma unroll
        for (int fragment = 0; fragment < fragments; ++fragment) {
            #pragma unroll
            for (int element = 0; element < 4; ++element)
                output[band][fragment][element] = 0.0f;
        }
    }
    float running_maximum[bands][2];
    float running_denominator[bands][2];
    #pragma unroll
    for (int band = 0; band < bands; ++band) {
        running_maximum[band][0] = running_maximum[band][1] = negative;
        running_denominator[band][0] = running_denominator[band][1] = 0.0f;
    }

    for (int base = tile_begin + warp * keys_per_step;
         base < tile_end;
         base += warp_count * keys_per_step) {
        const int live = min(keys_per_step, tile_end - base);
        float score[bands][4];
        #pragma unroll
        for (int band = 0; band < bands; ++band) {
            #pragma unroll
            for (int element = 0; element < 4; ++element)
                score[band][element] = 0.0f;
        }
        #pragma unroll
        for (int chunk = 0; chunk < chunks; ++chunk) {
            kv_mma_stage<KT, Operand, chunk_dims, stride>(
                keys, stage, kv_head, capacity, first, base, live,
                chunk * chunk_dims, head_dim, lane);
            __syncwarp();
            #pragma unroll
            for (int step = 0; step < chunk_dims / 16; ++step) {
                unsigned int operand[4];
                kv_mma_ldmatrix(
                    operand,
                    stage + ((block & 1) * 8 + (lane & 7)) * stride
                          + step * 16 + (block >> 1) * 8);
                const int fragment = chunk * (chunk_dims / 16) + step;
                #pragma unroll
                for (int band = 0; band < bands; ++band)
                    kv_mma_m16n8k16(
                        score[band], operand, query_operand[band][fragment],
                        (const Operand*)nullptr);
            }
            __syncwarp();
        }
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
        unsigned int probability_operand[bands][2];
        #pragma unroll
        for (int band = 0; band < bands; ++band) {
            #pragma unroll
            for (int element = 0; element < 4; ++element) {
                if (8 * (element / 2) + group >= live)
                    score[band][element] = negative;
            }
            float updated[2] = {
                fmaxf(score[band][0], score[band][2]),
                fmaxf(score[band][1], score[band][3])};
            #pragma unroll
            for (int offset = 4; offset <= 16; offset <<= 1) {
                updated[0] = fmaxf(updated[0],
                    __shfl_xor_sync(0xffffffff, updated[0], offset));
                updated[1] = fmaxf(updated[1],
                    __shfl_xor_sync(0xffffffff, updated[1], offset));
            }
            float rescale[2];
            #pragma unroll
            for (int column = 0; column < 2; ++column) {
                updated[column] = fmaxf(
                    running_maximum[band][column], updated[column]);
                rescale[column] = __expf(
                    running_maximum[band][column] - updated[column]);
                running_maximum[band][column] = updated[column];
                running_denominator[band][column] *= rescale[column];
            }
            #pragma unroll
            for (int fragment = 0; fragment < fragments; ++fragment) {
                #pragma unroll
                for (int element = 0; element < 4; ++element)
                    output[band][fragment][element] *= rescale[element & 1];
            }
            float probability[4];
            #pragma unroll
            for (int element = 0; element < 4; ++element)
                probability[element] = __expf(
                    score[band][element] - running_maximum[band][element & 1]);
            float sum[2] = {probability[0] + probability[2],
                            probability[1] + probability[3]};
            #pragma unroll
            for (int offset = 4; offset <= 16; offset <<= 1) {
                sum[0] += __shfl_xor_sync(0xffffffff, sum[0], offset);
                sum[1] += __shfl_xor_sync(0xffffffff, sum[1], offset);
            }
            running_denominator[band][0] += sum[0];
            running_denominator[band][1] += sum[1];
            probability_operand[band][0] = kv_mma_movmatrix(
                kv_mma_pack<Operand>(probability[0], probability[1]));
            probability_operand[band][1] = kv_mma_movmatrix(
                kv_mma_pack<Operand>(probability[2], probability[3]));
        }

        #pragma unroll
        for (int chunk = 0; chunk < chunks; ++chunk) {
            kv_mma_stage<VT, Operand, chunk_dims, stride>(
                values, stage, kv_head, capacity, first, base, live,
                chunk * chunk_dims, head_dim, lane);
            __syncwarp();
            #pragma unroll
            for (int step = 0; step < chunk_dims / 16; ++step) {
                unsigned int operand[4];
                kv_mma_ldmatrix_trans(
                    operand,
                    stage + ((block >> 1) * 8 + (lane & 7)) * stride
                          + step * 16 + (block & 1) * 8);
                const int fragment = chunk * (chunk_dims / 16) + step;
                #pragma unroll
                for (int band = 0; band < bands; ++band)
                    kv_mma_m16n8k16(
                        output[band][fragment], operand,
                        probability_operand[band], (const Operand*)nullptr);
            }
            __syncwarp();
        }
    }

    const int tile_count = (tokens + tokens_per_tile - 1) / tokens_per_tile;
    #pragma unroll
    for (int band = 0; band < bands; ++band) {
        #pragma unroll
        for (int index = 0; index < band_share; ++index) {
            __syncthreads();
            if (quad == index / 2) {
                if (group == 0) {
                    warp_maximum[warp] = running_maximum[band][index & 1];
                    warp_denominator[warp] = running_denominator[band][index & 1];
                }
                #pragma unroll
                for (int fragment = 0; fragment < fragments; ++fragment) {
                    merged[warp][fragment * 16 + group] =
                        output[band][fragment][index & 1];
                    merged[warp][fragment * 16 + 8 + group] =
                        output[band][fragment][2 + (index & 1)];
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                float maximum = warp_maximum[0];
                #pragma unroll
                for (int other = 1; other < warp_count; ++other)
                    maximum = fmaxf(maximum, warp_maximum[other]);
                float denominator = 0.0f;
                #pragma unroll
                for (int other = 0; other < warp_count; ++other) {
                    const float factor = warp_denominator[other] == 0.0f
                        ? 0.0f : __expf(warp_maximum[other] - maximum);
                    warp_scale[other] = factor;
                    denominator += warp_denominator[other] * factor;
                }
                tile_maximum = maximum;
                tile_denominator = denominator;
            }
            __syncthreads();
            float* record = partial
                + ((long long)(head_base + band * band_share + index)
                        * tile_count + tile)
                    * (maximum_head_dim + 2);
            if (threadIdx.x == 0) {
                record[0] = tile_maximum;
                record[1] = tile_denominator;
            }
            for (int dimension = threadIdx.x;
                 dimension < head_dim;
                 dimension += blockDim.x) {
                float result = 0.0f;
                #pragma unroll
                for (int other = 0; other < warp_count; ++other)
                    result += merged[other][dimension] * warp_scale[other];
                record[dimension + 2] = result;
            }
        }
    }
#else
    (void)query; (void)keys; (void)values; (void)partial; (void)heads;
    (void)kv_heads; (void)head_dim; (void)tokens; (void)capacity; (void)first;
    (void)scale;
#endif
}

#define KV_ATTENTION_GQA_MMA16(name, KT, VT, OPERAND, DIM, TILE) \
extern "C" __global__ __launch_bounds__(256, 1) void name( \
    const float* query, const KT* keys, const VT* values, float* partial, \
    const int heads, const int kv_heads, const int head_dim, const int tokens, \
    const int capacity, const int first, const float scale \
) { \
    kv_attention_gqa_mma16_impl<KT, VT, OPERAND, DIM, TILE>( \
        query, keys, values, partial, heads, kv_heads, head_dim, tokens, \
        capacity, first, scale \
    ); \
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
KV_ATTENTION_GQA_MMA16(
    kv_attention_gqa_mma_f16_128_s16_t128, __half, __half, __half, 128, 128)
KV_ATTENTION_GQA_MMA16(
    kv_attention_gqa_mma_f16_128_s16_t256, __half, __half, __half, 128, 256)
KV_ATTENTION_GQA_MMA16(
    kv_attention_gqa_mma_q8_128_s16_t128, unsigned char, unsigned char, __half,
    128, 128)
KV_ATTENTION_GQA_MMA16(
    kv_attention_gqa_mma_q8_128_s16_t256, unsigned char, unsigned char, __half,
    128, 256)
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
KV_ATTENTION_GQA_MMA16(
    kv_attention_gqa_mma_bf16_128_s16_t128, __nv_bfloat16, __nv_bfloat16,
    __nv_bfloat16, 128, 128)
KV_ATTENTION_GQA_MMA16(
    kv_attention_gqa_mma_bf16_128_s16_t256, __nv_bfloat16, __nv_bfloat16,
    __nv_bfloat16, 128, 256)
#endif
#undef KV_ATTENTION_GQA_MMA16

// 12 query heads per KV head (Qwen3.8-Flash-Next: 24/2 at head_dim 256).
// m16n8k16's N is 8, so the group is a full band of 8 plus a partial band of
// 4 that zeroes the spare columns, the same way 4-way GQA does. Both bands
// share one load of K and of V. turbo_bits != 0 decodes a turbo row into that
// load: the query is rotated once per head (the dot is invariant under the
// shared rotation) and the partial stays rotated for the turbo merge.
template<typename KT, typename VT, typename Operand, int maximum_head_dim,
         int tokens_per_tile, int turbo_bits>
__device__ void kv_attention_gqa_mma12_impl(
    const float* query,
    const KT* keys,
    const VT* values,
    float* partial,
    const int heads,
    const int kv_heads,
    const int head_dim,
    const int tokens,
    const int capacity,
    const int first,
    const float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int warp_count = 8;
    constexpr int keys_per_step = 16;
    constexpr int chunk_dims = 64;
    constexpr int chunks = maximum_head_dim / chunk_dims;
    constexpr int fragments = maximum_head_dim / 16;
    constexpr int stride = chunk_dims + 8;
    constexpr int bands = 2;
    constexpr int full_band = 8;
    constexpr int partial_band = 4;
    constexpr float negative = -3.402823466e+38F / 2.0f;

    const int kv_head = blockIdx.x;
    const int tile = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = lane >> 2;
    const int quad = lane & 3;
    const int block = lane >> 3;
    if (kv_head >= kv_heads || head_dim != maximum_head_dim ||
        heads != kv_heads * (full_band + partial_band))
        return;

    __shared__ Operand staged[warp_count][keys_per_step * stride];
    __shared__ float merged[warp_count][maximum_head_dim];
    __shared__ float warp_maximum[warp_count];
    __shared__ float warp_denominator[warp_count];
    __shared__ float warp_scale[warp_count];
    __shared__ float tile_maximum;
    __shared__ float tile_denominator;
    Operand* stage = staged[warp];

    const int tile_begin = tile * tokens_per_tile;
    const int tile_end = min(tokens, tile_begin + tokens_per_tile);
    const int head_base = kv_head * (full_band + partial_band);

    unsigned int query_operand[bands][fragments][2];
    #pragma unroll
    for (int band = 0; band < bands; ++band) {
        #pragma unroll
        for (int fragment = 0; fragment < fragments; ++fragment) {
            query_operand[band][fragment][0] = 0u;
            query_operand[band][fragment][1] = 0u;
        }
    }
    if constexpr (turbo_bits > 0) {
        __shared__ float rotated_query[maximum_head_dim];
        #pragma unroll
        for (int band = 0; band < bands; ++band) {
            const int width = band == 0 ? full_band : partial_band;
            const int origin = band == 0 ? 0 : full_band;
            for (int local = 0; local < width; ++local) {
                const float* src = query
                    + (long long)(head_base + origin + local) * head_dim;
                for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
                    rotated_query[d] = src[d] * turbo_sign_d(d, 0u);
                __syncthreads();
                turbo_fwht_shared(rotated_query, head_dim);
                if (group == local) {
                    #pragma unroll
                    for (int fragment = 0; fragment < fragments; ++fragment) {
                        const int start = fragment * 16 + 2 * quad;
                        query_operand[band][fragment][0] = kv_mma_pack<Operand>(
                            rotated_query[start] * scale,
                            rotated_query[start + 1] * scale);
                        query_operand[band][fragment][1] = kv_mma_pack<Operand>(
                            rotated_query[start + 8] * scale,
                            rotated_query[start + 9] * scale);
                    }
                }
                __syncthreads();
            }
        }
    } else {
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
        #pragma unroll
        for (int band = 0; band < bands; ++band) {
            const int width = band == 0 ? full_band : partial_band;
            const int origin = band == 0 ? 0 : full_band;
            const bool live_q = group < width;
            const float* row = query
                + (long long)(head_base + origin + (live_q ? group : 0))
                    * head_dim;
            const float column_scale = live_q ? scale : 0.0f;
            #pragma unroll
            for (int fragment = 0; fragment < fragments; ++fragment) {
                const int start = fragment * 16 + 2 * quad;
                query_operand[band][fragment][0] = kv_mma_pack<Operand>(
                    row[start] * column_scale, row[start + 1] * column_scale);
                query_operand[band][fragment][1] = kv_mma_pack<Operand>(
                    row[start + 8] * column_scale,
                    row[start + 9] * column_scale);
            }
        }
    }

    float output[bands][fragments][4];
    #pragma unroll
    for (int band = 0; band < bands; ++band) {
        #pragma unroll
        for (int fragment = 0; fragment < fragments; ++fragment) {
            #pragma unroll
            for (int element = 0; element < 4; ++element)
                output[band][fragment][element] = 0.0f;
        }
    }
    float running_maximum[bands][2];
    float running_denominator[bands][2];
    #pragma unroll
    for (int band = 0; band < bands; ++band) {
        running_maximum[band][0] = running_maximum[band][1] = negative;
        running_denominator[band][0] = running_denominator[band][1] = 0.0f;
    }

    for (int base = tile_begin + warp * keys_per_step;
         base < tile_end;
         base += warp_count * keys_per_step) {
        const int live = min(keys_per_step, tile_end - base);
        float score[bands][4];
        #pragma unroll
        for (int band = 0; band < bands; ++band) {
            #pragma unroll
            for (int element = 0; element < 4; ++element)
                score[band][element] = 0.0f;
        }
        #pragma unroll
        for (int chunk = 0; chunk < chunks; ++chunk) {
            if constexpr (turbo_bits > 0)
                kv_mma_stage_turbo<turbo_bits, chunk_dims, stride>(
                    reinterpret_cast<const unsigned char*>(keys), stage,
                    kv_head, capacity, first, base, live,
                    chunk * chunk_dims, head_dim, lane);
            else
                kv_mma_stage<KT, Operand, chunk_dims, stride>(
                    keys, stage, kv_head, capacity, first, base, live,
                    chunk * chunk_dims, head_dim, lane);
            __syncwarp();
            #pragma unroll
            for (int step = 0; step < chunk_dims / 16; ++step) {
                unsigned int operand[4];
                kv_mma_ldmatrix(
                    operand,
                    stage + ((block & 1) * 8 + (lane & 7)) * stride
                          + step * 16 + (block >> 1) * 8);
                const int fragment = chunk * (chunk_dims / 16) + step;
                #pragma unroll
                for (int band = 0; band < bands; ++band)
                    kv_mma_m16n8k16(
                        score[band], operand, query_operand[band][fragment],
                        (const Operand*)nullptr);
            }
            __syncwarp();
        }
        unsigned int probability_operand[bands][2];
        #pragma unroll
        for (int band = 0; band < bands; ++band) {
            #pragma unroll
            for (int element = 0; element < 4; ++element) {
                if (8 * (element / 2) + group >= live)
                    score[band][element] = negative;
            }
            float updated[2] = {
                fmaxf(score[band][0], score[band][2]),
                fmaxf(score[band][1], score[band][3])};
            #pragma unroll
            for (int offset = 4; offset <= 16; offset <<= 1) {
                updated[0] = fmaxf(updated[0],
                    __shfl_xor_sync(0xffffffff, updated[0], offset));
                updated[1] = fmaxf(updated[1],
                    __shfl_xor_sync(0xffffffff, updated[1], offset));
            }
            float rescale[2];
            #pragma unroll
            for (int column = 0; column < 2; ++column) {
                updated[column] = fmaxf(
                    running_maximum[band][column], updated[column]);
                rescale[column] = __expf(
                    running_maximum[band][column] - updated[column]);
                running_maximum[band][column] = updated[column];
                running_denominator[band][column] *= rescale[column];
            }
            #pragma unroll
            for (int fragment = 0; fragment < fragments; ++fragment) {
                #pragma unroll
                for (int element = 0; element < 4; ++element)
                    output[band][fragment][element] *= rescale[element & 1];
            }
            float probability[4];
            #pragma unroll
            for (int element = 0; element < 4; ++element)
                probability[element] = __expf(
                    score[band][element] - running_maximum[band][element & 1]);
            float sum[2] = {probability[0] + probability[2],
                            probability[1] + probability[3]};
            #pragma unroll
            for (int offset = 4; offset <= 16; offset <<= 1) {
                sum[0] += __shfl_xor_sync(0xffffffff, sum[0], offset);
                sum[1] += __shfl_xor_sync(0xffffffff, sum[1], offset);
            }
            running_denominator[band][0] += sum[0];
            running_denominator[band][1] += sum[1];
            probability_operand[band][0] = kv_mma_movmatrix(
                kv_mma_pack<Operand>(probability[0], probability[1]));
            probability_operand[band][1] = kv_mma_movmatrix(
                kv_mma_pack<Operand>(probability[2], probability[3]));
        }

        #pragma unroll
        for (int chunk = 0; chunk < chunks; ++chunk) {
            if constexpr (turbo_bits > 0)
                kv_mma_stage_turbo<turbo_bits, chunk_dims, stride>(
                    reinterpret_cast<const unsigned char*>(values), stage,
                    kv_head, capacity, first, base, live,
                    chunk * chunk_dims, head_dim, lane);
            else
                kv_mma_stage<VT, Operand, chunk_dims, stride>(
                    values, stage, kv_head, capacity, first, base, live,
                    chunk * chunk_dims, head_dim, lane);
            __syncwarp();
            #pragma unroll
            for (int step = 0; step < chunk_dims / 16; ++step) {
                unsigned int operand[4];
                kv_mma_ldmatrix_trans(
                    operand,
                    stage + ((block >> 1) * 8 + (lane & 7)) * stride
                          + step * 16 + (block & 1) * 8);
                const int fragment = chunk * (chunk_dims / 16) + step;
                #pragma unroll
                for (int band = 0; band < bands; ++band)
                    kv_mma_m16n8k16(
                        output[band][fragment], operand,
                        probability_operand[band], (const Operand*)nullptr);
            }
            __syncwarp();
        }
    }
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
    const int tile_count = (tokens + tokens_per_tile - 1) / tokens_per_tile;
    #pragma unroll
    for (int band = 0; band < bands; ++band) {
        const int width = band == 0 ? full_band : partial_band;
        const int origin = band == 0 ? 0 : full_band;
        for (int index = 0; index < width; ++index) {
            __syncthreads();
            if (quad == index / 2) {
                if (group == 0) {
                    warp_maximum[warp] = running_maximum[band][index & 1];
                    warp_denominator[warp] = running_denominator[band][index & 1];
                }
                #pragma unroll
                for (int fragment = 0; fragment < fragments; ++fragment) {
                    merged[warp][fragment * 16 + group] =
                        output[band][fragment][index & 1];
                    merged[warp][fragment * 16 + 8 + group] =
                        output[band][fragment][2 + (index & 1)];
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                float maximum = warp_maximum[0];
                #pragma unroll
                for (int other = 1; other < warp_count; ++other)
                    maximum = fmaxf(maximum, warp_maximum[other]);
                float denominator = 0.0f;
                #pragma unroll
                for (int other = 0; other < warp_count; ++other) {
                    const float factor = warp_denominator[other] == 0.0f
                        ? 0.0f : __expf(warp_maximum[other] - maximum);
                    warp_scale[other] = factor;
                    denominator += warp_denominator[other] * factor;
                }
                tile_maximum = maximum;
                tile_denominator = denominator;
            }
            __syncthreads();
            float* record = partial
                + ((long long)(head_base + origin + index)
                        * tile_count + tile)
                    * (maximum_head_dim + 2);
            if (threadIdx.x == 0) {
                record[0] = tile_maximum;
                record[1] = tile_denominator;
            }
            for (int dimension = threadIdx.x;
                 dimension < head_dim;
                 dimension += blockDim.x) {
                float result = 0.0f;
                #pragma unroll
                for (int other = 0; other < warp_count; ++other)
                    result += merged[other][dimension] * warp_scale[other];
                record[dimension + 2] = result;
            }
        }
    }
#else
    (void)query; (void)keys; (void)values; (void)partial; (void)heads;
    (void)kv_heads; (void)head_dim; (void)tokens; (void)capacity; (void)first;
    (void)scale;
#endif
}

#define KV_ATTENTION_GQA_MMA12(name, KT, VT, OPERAND, TILE, TURBO) \
extern "C" __global__ __launch_bounds__(256, 1) void name( \
    const float* query, const KT* keys, const VT* values, float* partial, \
    const int heads, const int kv_heads, const int head_dim, const int tokens, \
    const int capacity, const int first, const float scale \
) { \
    kv_attention_gqa_mma12_impl<KT, VT, OPERAND, 256, TILE, TURBO>( \
        query, keys, values, partial, heads, kv_heads, head_dim, tokens, \
        capacity, first, scale \
    ); \
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
KV_ATTENTION_GQA_MMA12(
    kv_attention_gqa_mma_f16_256_s12_t128, __half, __half, __half, 128, 0)
KV_ATTENTION_GQA_MMA12(
    kv_attention_gqa_mma_f16_256_s12_t256, __half, __half, __half, 256, 0)
KV_ATTENTION_GQA_MMA12(
    kv_attention_gqa_mma_f16_256_s12_t512, __half, __half, __half, 512, 0)
KV_ATTENTION_GQA_MMA12(
    kv_attention_gqa_mma_q8_256_s12_t128, unsigned char, unsigned char, __half,
    128, 0)
KV_ATTENTION_GQA_MMA12(
    kv_attention_gqa_mma_q8_256_s12_t256, unsigned char, unsigned char, __half,
    256, 0)
KV_ATTENTION_GQA_MMA12(
    kv_attention_gqa_mma_q8_256_s12_t512, unsigned char, unsigned char, __half,
    512, 0)
KV_ATTENTION_GQA_MMA12(
    kv_attention_gqa_mma_turbo3_256_s12_t128, unsigned char, unsigned char,
    __half, 128, 3)
KV_ATTENTION_GQA_MMA12(
    kv_attention_gqa_mma_turbo3_256_s12_t256, unsigned char, unsigned char,
    __half, 256, 3)
KV_ATTENTION_GQA_MMA12(
    kv_attention_gqa_mma_turbo3_256_s12_t512, unsigned char, unsigned char,
    __half, 512, 3)
KV_ATTENTION_GQA_MMA12(
    kv_attention_gqa_mma_turbo4_256_s12_t128, unsigned char, unsigned char,
    __half, 128, 4)
KV_ATTENTION_GQA_MMA12(
    kv_attention_gqa_mma_turbo4_256_s12_t256, unsigned char, unsigned char,
    __half, 256, 4)
KV_ATTENTION_GQA_MMA12(
    kv_attention_gqa_mma_turbo4_256_s12_t512, unsigned char, unsigned char,
    __half, 512, 4)
KV_ATTENTION_GQA_MMA12(
    kv_attention_gqa_mma_bf16_256_s12_t128, __nv_bfloat16, __nv_bfloat16,
    __nv_bfloat16, 128, 0)
KV_ATTENTION_GQA_MMA12(
    kv_attention_gqa_mma_bf16_256_s12_t256, __nv_bfloat16, __nv_bfloat16,
    __nv_bfloat16, 256, 0)
KV_ATTENTION_GQA_MMA12(
    kv_attention_gqa_mma_bf16_256_s12_t512, __nv_bfloat16, __nv_bfloat16,
    __nv_bfloat16, 512, 0)
#endif
#undef KV_ATTENTION_GQA_MMA12

#define KV_ATTENTION_GQA_MMA(name, KT, VT, OPERAND, DIM, SHARE, TILE) \
extern "C" __global__ __launch_bounds__(256, 1) void name( \
    const float* query, const KT* keys, const VT* values, float* partial, \
    const int heads, const int kv_heads, const int head_dim, const int tokens, \
    const int capacity, const int first, const float scale \
) { \
    kv_attention_gqa_mma_impl<KT, VT, OPERAND, DIM, SHARE, TILE>( \
        query, keys, values, partial, heads, kv_heads, head_dim, tokens, \
        capacity, first, scale \
    ); \
}
// Defined only where the instructions exist, so a device below the floor
// simply does not have the kernel and the host falls back by name lookup
// rather than by an architecture test it could get wrong. The floor is
// sm_80: the m16n8k16 f16 mma these use is not a Turing instruction (#70).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_f16_256_s8_t512, __half, __half, __half, 256, 8, 512)
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_f16_256_s8_t256, __half, __half, __half, 256, 8, 256)
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_q8_256_s8_t512, unsigned char, unsigned char, __half,
    256, 8, 512)
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_q8_256_s8_t256, unsigned char, unsigned char, __half,
    256, 8, 256)
// 128-dim heads in 4-way groups (K2-Horizon, Laguna). Half the mma's query
// columns idle; the tensor-core pass still beats the per-head kernels.
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_f16_128_s4_t512, __half, __half, __half, 128, 4, 512)
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_f16_128_s4_t256, __half, __half, __half, 128, 4, 256)
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_q8_128_s4_t512, unsigned char, unsigned char, __half,
    128, 4, 512)
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_q8_128_s4_t256, unsigned char, unsigned char, __half,
    128, 4, 256)
// 256-dim heads in 6-way groups (Qwen3.8-27B: 24/4). Nothing in the kernel
// assumes a power of two -- it only compares `group < share` -- so the group
// needed instantiations, not code; without them this model fell to the
// per-head fused tiles, which re-read every cached row once per query head.
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_f16_256_s6_t512, __half, __half, __half, 256, 6, 512)
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_f16_256_s6_t256, __half, __half, __half, 256, 6, 256)
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_q8_256_s6_t512, unsigned char, unsigned char, __half,
    256, 6, 512)
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_q8_256_s6_t256, unsigned char, unsigned char, __half,
    256, 6, 256)
#endif
// A turbo cache on the same shapes. It had no tensor-core kernel outside the
// 12-way group, so these models took the staging path: the whole window
// re-expanded to f16 every decoded token, then cuBLAS read it again.
#define KV_ATTENTION_GQA_MMA_TURBO(name, DIM, SHARE, TILE, BITS) \
extern "C" __global__ __launch_bounds__(256, 1) void name( \
    const float* query, const unsigned char* keys, const unsigned char* values, \
    float* partial, const int heads, const int kv_heads, const int head_dim, \
    const int tokens, const int capacity, const int first, const float scale \
) { \
    kv_attention_gqa_mma_impl<unsigned char, unsigned char, __half, DIM, SHARE, \
                              TILE, BITS>( \
        query, keys, values, partial, heads, kv_heads, head_dim, tokens, \
        capacity, first, scale \
    ); \
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
KV_ATTENTION_GQA_MMA_TURBO(kv_attention_gqa_mma_turbo3_256_s8_t512, 256, 8, 512, 3)
KV_ATTENTION_GQA_MMA_TURBO(kv_attention_gqa_mma_turbo3_256_s8_t256, 256, 8, 256, 3)
KV_ATTENTION_GQA_MMA_TURBO(kv_attention_gqa_mma_turbo4_256_s8_t512, 256, 8, 512, 4)
KV_ATTENTION_GQA_MMA_TURBO(kv_attention_gqa_mma_turbo4_256_s8_t256, 256, 8, 256, 4)
KV_ATTENTION_GQA_MMA_TURBO(kv_attention_gqa_mma_turbo3_256_s6_t512, 256, 6, 512, 3)
KV_ATTENTION_GQA_MMA_TURBO(kv_attention_gqa_mma_turbo3_256_s6_t256, 256, 6, 256, 3)
KV_ATTENTION_GQA_MMA_TURBO(kv_attention_gqa_mma_turbo4_256_s6_t512, 256, 6, 512, 4)
KV_ATTENTION_GQA_MMA_TURBO(kv_attention_gqa_mma_turbo4_256_s6_t256, 256, 6, 256, 4)
KV_ATTENTION_GQA_MMA_TURBO(kv_attention_gqa_mma_turbo3_128_s4_t512, 128, 4, 512, 3)
KV_ATTENTION_GQA_MMA_TURBO(kv_attention_gqa_mma_turbo3_128_s4_t256, 128, 4, 256, 3)
KV_ATTENTION_GQA_MMA_TURBO(kv_attention_gqa_mma_turbo4_128_s4_t512, 128, 4, 512, 4)
KV_ATTENTION_GQA_MMA_TURBO(kv_attention_gqa_mma_turbo4_128_s4_t256, 128, 4, 256, 4)
#endif
#undef KV_ATTENTION_GQA_MMA_TURBO
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// q8_0 decode attention for 256-dim heads in groups of 8 (Qwen4-35B-A3B,
// Ornith: 16 heads on 2 KV heads). The 8-warp kernel above widens each q8 row
// into f16 shared memory a byte at a time -- q8_0's 34-byte blocks are only
// 2-byte aligned -- and its synchronous 64-dim chunks keep a few hundred bytes
// in flight per warp, so it read the cache at ~140 GB/s, slower than f16 at
// twice the bytes. Here each warp copies whole 272-byte rows of its 16 keys
// with cp.async (rows are 16-byte aligned), the next window's keys while this
// window's softmax and P.V run, and dequantizes straight from shared memory
// into the mma operands, rounding factor * q to f16 per element exactly as the
// staging did. Four warps keep the block inside static shared memory, two
// blocks to an SM, and the tile is a runtime argument so the host can size
// the grid to whole waves. Cold L2 at the runtime's shape: 8K 70 -> 27 us,
// 25K 172 -> 59 us, against 43 / 115 us for an f16 cache; plain reads of the
// same bytes take ~20 / ~51 us. Records match the 256-dim merge.
__device__ __forceinline__ void kv_attention_gqa_q8x_impl(
    const float* query, const unsigned char* keys, const unsigned char* values,
    float* partial, const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity, const int first, const float scale,
    const int tile_tokens
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int warp_count = 4;
    constexpr int share = 8;
    constexpr int dim = 256;
    constexpr int keys_per_step = 16;
    constexpr int fragments = dim / 16;
    constexpr int row_bytes = (dim / 32) * 34;      // 272
    constexpr int row_vectors = row_bytes / 16;     // 17
    constexpr float negative = -3.402823466e+38F / 2.0f;

    const int kv_head = blockIdx.x;
    const int tile = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = lane >> 2;
    const int quad = lane & 3;
    if (kv_head >= kv_heads || head_dim != dim || heads != kv_heads * share) return;

    __shared__ __align__(16) unsigned char raw_keys[warp_count][keys_per_step * row_bytes];
    __shared__ __align__(16) unsigned char raw_values[warp_count][keys_per_step * row_bytes];
    __shared__ float merged[warp_count][dim];
    __shared__ float warp_maximum[warp_count];
    __shared__ float warp_denominator[warp_count];
    __shared__ float warp_scale[warp_count];
    __shared__ float tile_maximum;
    __shared__ float tile_denominator;
    unsigned char* my_keys = raw_keys[warp];
    unsigned char* my_values = raw_values[warp];

    const int tile_begin = tile * tile_tokens;
    const int tile_end = min(tokens, tile_begin + tile_tokens);
    const int head_base = kv_head * share;

    unsigned int query_operand[fragments][2];
    {
        const float* row = query + (long long)(head_base + group) * head_dim;
        #pragma unroll
        for (int fragment = 0; fragment < fragments; ++fragment) {
            const int start = fragment * 16 + 2 * quad;
            query_operand[fragment][0] = kv_mma_pack<__half>(
                row[start] * scale, row[start + 1] * scale);
            query_operand[fragment][1] = kv_mma_pack<__half>(
                row[start + 8] * scale, row[start + 9] * scale);
        }
    }
    float output[fragments][4];
    #pragma unroll
    for (int fragment = 0; fragment < fragments; ++fragment) {
        #pragma unroll
        for (int element = 0; element < 4; ++element) output[fragment][element] = 0.0f;
    }
    float running_maximum[2] = {negative, negative};
    float running_denominator[2] = {0.0f, 0.0f};

    const unsigned int keys_shared = (unsigned int)__cvta_generic_to_shared(my_keys);
    const unsigned int values_shared = (unsigned int)__cvta_generic_to_shared(my_values);
    // Copy one 16-key window of a cache into a warp's raw rows. Rows past
    // the tile are zeroed: a garbage f16 there would turn its zero
    // probability into NaN in the P.V product.
    auto fetch = [&](const unsigned char* cache, unsigned char* raw,
                     const unsigned int raw_shared, const int base) {
        const int live = min(keys_per_step, tile_end - base);
        for (int index = lane; index < keys_per_step * row_vectors; index += 32) {
            const int row = index / row_vectors;
            const int column = index - row * row_vectors;
            const int offset = row * row_bytes + column * 16;
            if (row >= live) {
                const uint4 zero = {0u, 0u, 0u, 0u};
                *reinterpret_cast<uint4*>(raw + offset) = zero;
                continue;
            }
            int slot = first + base + row;
            if (slot >= capacity) slot -= capacity;
            const long long source = ((long long)kv_head * capacity + slot) * row_bytes + column * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         :: "r"(raw_shared + offset), "l"(cache + source));
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    // Groups go out K, V, K, V...: the next window's keys are copied while
    // this window's softmax and P.V run, its values while the next scores do.
    const int stride_keys = warp_count * keys_per_step;
    int base = tile_begin + warp * keys_per_step;
    if (base < tile_end) { fetch(keys, my_keys, keys_shared, base); fetch(values, my_values, values_shared, base); }
    for (; base < tile_end; base += stride_keys) {
        const int live = min(keys_per_step, tile_end - base);
        const int next = base + stride_keys;
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncwarp();
        // Scores: A = K (key x dim), straight out of the raw rows.
        float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int fragment = 0; fragment < fragments; ++fragment) {
            const int block = fragment >> 1;
            const int within = (fragment & 1) * 16 + 2 * quad;
            const unsigned char* low = my_keys + group * row_bytes + block * 34;
            const unsigned char* high = low + 8 * row_bytes;
            const float low_factor = __half2float(*reinterpret_cast<const __half*>(low));
            const float high_factor = __half2float(*reinterpret_cast<const __half*>(high));
            const char2 a0 = *reinterpret_cast<const char2*>(low + 2 + within);
            const char2 a1 = *reinterpret_cast<const char2*>(high + 2 + within);
            const char2 a2 = *reinterpret_cast<const char2*>(low + 2 + within + 8);
            const char2 a3 = *reinterpret_cast<const char2*>(high + 2 + within + 8);
            unsigned int operand[4];
            operand[0] = kv_mma_pack<__half>(low_factor * (float)a0.x, low_factor * (float)a0.y);
            operand[1] = kv_mma_pack<__half>(high_factor * (float)a1.x, high_factor * (float)a1.y);
            operand[2] = kv_mma_pack<__half>(low_factor * (float)a2.x, low_factor * (float)a2.y);
            operand[3] = kv_mma_pack<__half>(high_factor * (float)a3.x, high_factor * (float)a3.y);
            kv_mma_m16n8k16(score, operand, query_operand[fragment], (const __half*)nullptr);
        }
        #pragma unroll
        for (int element = 0; element < 4; ++element)
            if (8 * (element / 2) + group >= live) score[element] = negative;
        float updated[2] = {fmaxf(score[0], score[2]), fmaxf(score[1], score[3])};
        #pragma unroll
        for (int offset = 4; offset <= 16; offset <<= 1) {
            updated[0] = fmaxf(updated[0], __shfl_xor_sync(0xffffffff, updated[0], offset));
            updated[1] = fmaxf(updated[1], __shfl_xor_sync(0xffffffff, updated[1], offset));
        }
        float rescale[2];
        #pragma unroll
        for (int column = 0; column < 2; ++column) {
            updated[column] = fmaxf(running_maximum[column], updated[column]);
            rescale[column] = __expf(running_maximum[column] - updated[column]);
            running_maximum[column] = updated[column];
            running_denominator[column] *= rescale[column];
        }
        #pragma unroll
        for (int fragment = 0; fragment < fragments; ++fragment) {
            #pragma unroll
            for (int element = 0; element < 4; ++element)
                output[fragment][element] *= rescale[element & 1];
        }
        float probability[4];
        #pragma unroll
        for (int element = 0; element < 4; ++element)
            probability[element] = __expf(score[element] - running_maximum[element & 1]);
        float sum[2] = {probability[0] + probability[2], probability[1] + probability[3]};
        #pragma unroll
        for (int offset = 4; offset <= 16; offset <<= 1) {
            sum[0] += __shfl_xor_sync(0xffffffff, sum[0], offset);
            sum[1] += __shfl_xor_sync(0xffffffff, sum[1], offset);
        }
        running_denominator[0] += sum[0];
        running_denominator[1] += sum[1];
        __syncwarp();
        if (next < tile_end) fetch(keys, my_keys, keys_shared, next);
        else asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncwarp();
        unsigned int probability_operand[2];
        probability_operand[0] = kv_mma_movmatrix(kv_mma_pack<__half>(probability[0], probability[1]));
        probability_operand[1] = kv_mma_movmatrix(kv_mma_pack<__half>(probability[2], probability[3]));

        // P.V: A = V^T (dim x key). Keys 2q, 2q+1, 2q+8, 2q+9 of dims g, g+8.
        const unsigned char* key0 = my_values + (2 * quad) * row_bytes;
        const unsigned char* key1 = key0 + row_bytes;
        const unsigned char* key8 = key0 + 8 * row_bytes;
        const unsigned char* key9 = key8 + row_bytes;
        #pragma unroll
        for (int block = 0; block < dim / 32; ++block) {
            const int at = block * 34;
            const float f0 = __half2float(*reinterpret_cast<const __half*>(key0 + at));
            const float f1 = __half2float(*reinterpret_cast<const __half*>(key1 + at));
            const float f8 = __half2float(*reinterpret_cast<const __half*>(key8 + at));
            const float f9 = __half2float(*reinterpret_cast<const __half*>(key9 + at));
            #pragma unroll
            for (int half_block = 0; half_block < 2; ++half_block) {
                const int d0 = at + 2 + half_block * 16 + group;
                const int d1 = d0 + 8;
                unsigned int operand[4];
                operand[0] = kv_mma_pack<__half>(f0 * (float)(signed char)key0[d0], f1 * (float)(signed char)key1[d0]);
                operand[1] = kv_mma_pack<__half>(f0 * (float)(signed char)key0[d1], f1 * (float)(signed char)key1[d1]);
                operand[2] = kv_mma_pack<__half>(f8 * (float)(signed char)key8[d0], f9 * (float)(signed char)key9[d0]);
                operand[3] = kv_mma_pack<__half>(f8 * (float)(signed char)key8[d1], f9 * (float)(signed char)key9[d1]);
                kv_mma_m16n8k16(output[block * 2 + half_block], operand,
                                probability_operand, (const __half*)nullptr);
            }
        }
        __syncwarp();
        if (next < tile_end) fetch(values, my_values, values_shared, next);
        else asm volatile("cp.async.commit_group;\n" ::);
    }
    asm volatile("cp.async.wait_group 0;\n" ::);

    const int tile_count = (tokens + tile_tokens - 1) / tile_tokens;
    #pragma unroll
    for (int index = 0; index < share; ++index) {
        __syncthreads();
        if (quad == index / 2) {
            if (group == 0) {
                warp_maximum[warp] = running_maximum[index & 1];
                warp_denominator[warp] = running_denominator[index & 1];
            }
            #pragma unroll
            for (int fragment = 0; fragment < fragments; ++fragment) {
                merged[warp][fragment * 16 + group] = output[fragment][index & 1];
                merged[warp][fragment * 16 + 8 + group] = output[fragment][2 + (index & 1)];
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float maximum = warp_maximum[0];
            #pragma unroll
            for (int other = 1; other < warp_count; ++other)
                maximum = fmaxf(maximum, warp_maximum[other]);
            float denominator = 0.0f;
            #pragma unroll
            for (int other = 0; other < warp_count; ++other) {
                const float factor = warp_denominator[other] == 0.0f
                    ? 0.0f : __expf(warp_maximum[other] - maximum);
                warp_scale[other] = factor;
                denominator += warp_denominator[other] * factor;
            }
            tile_maximum = maximum;
            tile_denominator = denominator;
        }
        __syncthreads();
        float* record = partial + ((long long)(head_base + index) * tile_count + tile) * (dim + 2);
        if (threadIdx.x == 0) { record[0] = tile_maximum; record[1] = tile_denominator; }
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            float result = 0.0f;
            #pragma unroll
            for (int other = 0; other < warp_count; ++other)
                result += merged[other][d] * warp_scale[other];
            record[d + 2] = result;
        }
    }
#else
    (void)query; (void)keys; (void)values; (void)partial; (void)heads;
    (void)kv_heads; (void)head_dim; (void)tokens; (void)capacity; (void)first;
    (void)scale; (void)tile_tokens;
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
extern "C" __global__ __launch_bounds__(128, 2) void kv_attention_gqa_q8x_256_s8(
    const float* query, const unsigned char* keys, const unsigned char* values,
    float* partial, const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity, const int first, const float scale,
    const int tile_tokens
) {
    kv_attention_gqa_q8x_impl(query, keys, values, partial, heads, kv_heads,
                              head_dim, tokens, capacity, first, scale, tile_tokens);
}
#endif
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// bf16 operands are one step later than f16 ones.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_bf16_256_s8_t512, __nv_bfloat16, __nv_bfloat16,
    __nv_bfloat16, 256, 8, 512)
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_bf16_256_s8_t256, __nv_bfloat16, __nv_bfloat16,
    __nv_bfloat16, 256, 8, 256)
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_bf16_128_s4_t512, __nv_bfloat16, __nv_bfloat16,
    __nv_bfloat16, 128, 4, 512)
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_bf16_128_s4_t256, __nv_bfloat16, __nv_bfloat16,
    __nv_bfloat16, 128, 4, 256)
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_bf16_256_s6_t512, __nv_bfloat16, __nv_bfloat16,
    __nv_bfloat16, 256, 6, 512)
KV_ATTENTION_GQA_MMA(
    kv_attention_gqa_mma_bf16_256_s6_t256, __nv_bfloat16, __nv_bfloat16,
    __nv_bfloat16, 256, 6, 256)
#endif
#undef KV_ATTENTION_GQA_MMA
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Prefill attention in one launch: a block owns 16 query rows of one KV head,
// and its eight warps are the eight query heads that share that head's cache
// rows. The block copies K and V to shared memory 64 positions at a time and
// every warp reads that one copy, so the cache is streamed once per 16 rows
// instead of once per row and head. Scores never leave the registers: each
// 16-position step is 16 QK mma, a running-maximum softmax, and 16 PV mma
// into the f32 output accumulator. The GEMM path this replaces wrote the
// score and probability tiles to memory and read them back, with a softmax
// pass in between. Both are bound by the f16 tensor-core rate (this one
// measures 21 T multiply-adds/s); what the fusion removes is everything
// around the two products.
//
// Precisions are the GEMM path's: f16 (or bf16) operands, f32 scores and
// sums, probabilities rounded to 16 bit against the running maximum. The
// rounding differs (the maximum advances every 16 positions rather than per
// GEMM block), the mathematics does not.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned int kv_prefill_shared_address(
    const void* source
) {
    unsigned int address;
    asm("{ .reg .u64 wide;\n"
        "  cvta.to.shared.u64 wide, %1;\n"
        "  cvt.u32.u64 %0, wide; }"
        : "=r"(address) : "l"(source));
    return address;
}
// Four 8x8 tiles per load. Plain: lane `l` names row `l & 7` of tile `l >> 3`
// and receives, per tile, elements 2*(l&3), +1 of row `l >> 2` -- the B
// operand of an mma whose N runs over the stored rows. Transposed: the same
// addresses, but the lane receives column `l >> 2` of rows 2*(l&3), +1 --
// the B operand of an mma whose K runs over the stored rows.
__device__ __forceinline__ void kv_prefill_ldmatrix_x4(
    unsigned int* d, const void* source
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(kv_prefill_shared_address(source)));
}
__device__ __forceinline__ void kv_prefill_ldmatrix_x4_transposed(
    unsigned int* d, const void* source
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(kv_prefill_shared_address(source)));
}
// `Cache` is the stored element: the operand type itself, or unsigned char for
// a q8_0 cache, which kv_mma_load8 widens to f16 on the way into the staged
// tile exactly as the decode kernels do (one scale per eight elements).
template<typename Operand, int head_dim, bool GATE, typename Cache = Operand>
__device__ __forceinline__ void qwen_attention_prefill_mma_impl(
    const float* queries, const float* gates, const Cache* keys,
    const Cache* values, float* output, const int heads, const int kv_heads,
    const int rows, const int capacity, const int base_position,
    const float scale
) {
    // 34 KB of shared memory for the two staged tiles at either width.
    constexpr int staged_keys = 8192 / head_dim;
    constexpr int dim_steps = head_dim / 16;
    constexpr int dim_groups = head_dim / 8;
    // 16 bytes of padding per row puts the eight rows one ldmatrix reads in
    // eight different bank groups.
    constexpr int stride = head_dim + 8;
    __shared__ __align__(16) Operand shared_keys[staged_keys * stride];
    __shared__ __align__(16) Operand shared_values[staged_keys * stride];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int quad = lane >> 2, slot = lane & 3;
    const int tile_start = blockIdx.x * 16, kv_head = blockIdx.y;
    if (kv_head >= kv_heads || heads != kv_heads * 8 || tile_start >= rows)
        return;
    const int head = kv_head * 8 + warp;
    // A lane carries two query rows, `quad` and `quad + 8` of the tile. Rows
    // past the end of a ragged last tile repeat the last real one and are
    // not stored.
    const int row_low = min(tile_start + quad, rows - 1);
    const int row_high = min(tile_start + quad + 8, rows - 1);
    unsigned int query_operand[dim_steps][4];
    {
        const float* low = queries + ((long long)row_low * heads + head) * head_dim;
        const float* high = queries + ((long long)row_high * heads + head) * head_dim;
        #pragma unroll
        for (int step = 0; step < dim_steps; ++step) {
            const int at = step * 16 + 2 * slot;
            const float2 a = *reinterpret_cast<const float2*>(low + at);
            const float2 b = *reinterpret_cast<const float2*>(high + at);
            const float2 c = *reinterpret_cast<const float2*>(low + at + 8);
            const float2 e = *reinterpret_cast<const float2*>(high + at + 8);
            query_operand[step][0] = kv_mma_pack<Operand>(a.x, a.y);
            query_operand[step][1] = kv_mma_pack<Operand>(b.x, b.y);
            query_operand[step][2] = kv_mma_pack<Operand>(c.x, c.y);
            query_operand[step][3] = kv_mma_pack<Operand>(e.x, e.y);
        }
    }
    float sum[dim_groups][4];
    #pragma unroll
    for (int tile = 0; tile < dim_groups; ++tile)
        sum[tile][0] = sum[tile][1] = sum[tile][2] = sum[tile][3] = 0.0f;
    const float masked_score = -__int_as_float(0x7f800000);
    float maximum_low = masked_score, maximum_high = masked_score;
    float denominator_low = 0.0f, denominator_high = 0.0f;
    // The last position each of the lane's rows may see. Position 0 is
    // visible to every row, so the running maximum is finite after the first
    // step and a later fully masked step leaves it alone.
    const int last_low = base_position + tile_start + quad;
    const int last_high = last_low + 8;
    const int key_end = base_position + min(tile_start + 16, rows);
    const long long head_row = (long long)kv_head * capacity;
    for (int key_base = 0; key_base < key_end; key_base += staged_keys) {
        const int live = min(staged_keys, key_end - key_base);
        #pragma unroll
        for (int index = threadIdx.x; index < staged_keys * dim_groups; index += 256) {
            const int key = index / dim_groups;
            const int column = (index - key * dim_groups) * 8;
            Operand* key_out = shared_keys + key * stride + column;
            Operand* value_out = shared_values + key * stride + column;
            if (key < live) {
                kv_mma_load8(keys, head_row + key_base + key, column, head_dim, key_out);
                kv_mma_load8(values, head_row + key_base + key, column, head_dim, value_out);
            } else {
                const uint4 zero = {0u, 0u, 0u, 0u};
                *reinterpret_cast<uint4*>(key_out) = zero;
                *reinterpret_cast<uint4*>(value_out) = zero;
            }
        }
        __syncthreads();
        const int steps = (live + 15) >> 4;
        const bool causal_edge =
            key_base + staged_keys - 1 > base_position + tile_start;
        for (int step = 0; step < steps; ++step) {
            // Scores of the 16 rows against 16 positions: two 16x8 tiles.
            float near[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float far[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const Operand* key_at = shared_keys
                + (step * 16 + (lane & 7) + ((lane >> 4) << 3)) * stride
                + ((lane >> 3) & 1) * 8;
            #pragma unroll
            for (int dims = 0; dims < dim_steps; ++dims) {
                unsigned int operand[4];
                kv_prefill_ldmatrix_x4(operand, key_at + dims * 16);
                kv_mma_m16n8k16(near, query_operand[dims], operand, (const Operand*)0);
                kv_mma_m16n8k16(far, query_operand[dims], operand + 2, (const Operand*)0);
            }
            // score[0..3] belong to the low row, [4..7] to the high one, at
            // positions 2*slot, +1, +8, +9 of the step.
            float score[8] = {
                near[0] * scale, near[1] * scale, far[0] * scale, far[1] * scale,
                near[2] * scale, near[3] * scale, far[2] * scale, far[3] * scale};
            if (causal_edge) {
                const int position = key_base + step * 16 + 2 * slot;
                if (position > last_low) score[0] = masked_score;
                if (position + 1 > last_low) score[1] = masked_score;
                if (position + 8 > last_low) score[2] = masked_score;
                if (position + 9 > last_low) score[3] = masked_score;
                if (position > last_high) score[4] = masked_score;
                if (position + 1 > last_high) score[5] = masked_score;
                if (position + 8 > last_high) score[6] = masked_score;
                if (position + 9 > last_high) score[7] = masked_score;
            }
            float step_low = fmaxf(fmaxf(score[0], score[1]), fmaxf(score[2], score[3]));
            float step_high = fmaxf(fmaxf(score[4], score[5]), fmaxf(score[6], score[7]));
            step_low = fmaxf(step_low, __shfl_xor_sync(0xffffffffu, step_low, 1));
            step_high = fmaxf(step_high, __shfl_xor_sync(0xffffffffu, step_high, 1));
            step_low = fmaxf(step_low, __shfl_xor_sync(0xffffffffu, step_low, 2));
            step_high = fmaxf(step_high, __shfl_xor_sync(0xffffffffu, step_high, 2));
            // A new maximum rescales what has been summed so far. It stops
            // happening a few steps in, so the multiplies are skipped
            // whenever neither of the lane's rows moved.
            if (step_low > maximum_low || step_high > maximum_high) {
                const float next_low = fmaxf(maximum_low, step_low);
                const float next_high = fmaxf(maximum_high, step_high);
                const float factor_low = __expf(maximum_low - next_low);
                const float factor_high = __expf(maximum_high - next_high);
                maximum_low = next_low;
                maximum_high = next_high;
                denominator_low *= factor_low;
                denominator_high *= factor_high;
                #pragma unroll
                for (int tile = 0; tile < dim_groups; ++tile) {
                    sum[tile][0] *= factor_low;
                    sum[tile][1] *= factor_low;
                    sum[tile][2] *= factor_high;
                    sum[tile][3] *= factor_high;
                }
            }
            #pragma unroll
            for (int index = 0; index < 4; ++index) {
                score[index] = __expf(score[index] - maximum_low);
                score[4 + index] = __expf(score[4 + index] - maximum_high);
            }
            // Each lane keeps the share of the denominator it computed; the
            // four lanes of a row are added once, at the end.
            denominator_low += (score[0] + score[1]) + (score[2] + score[3]);
            denominator_high += (score[4] + score[5]) + (score[6] + score[7]);
            const unsigned int probability[4] = {
                kv_mma_pack<Operand>(score[0], score[1]),
                kv_mma_pack<Operand>(score[4], score[5]),
                kv_mma_pack<Operand>(score[2], score[3]),
                kv_mma_pack<Operand>(score[6], score[7])};
            const Operand* value_at = shared_values
                + (step * 16 + (lane & 7) + (((lane >> 3) & 1) << 3)) * stride
                + (lane >> 4) * 8;
            #pragma unroll
            for (int dims = 0; dims < dim_steps; ++dims) {
                unsigned int operand[4];
                kv_prefill_ldmatrix_x4_transposed(operand, value_at + dims * 16);
                kv_mma_m16n8k16(sum[2 * dims], probability, operand, (const Operand*)0);
                kv_mma_m16n8k16(sum[2 * dims + 1], probability, operand + 2, (const Operand*)0);
            }
        }
        __syncthreads();
    }
    denominator_low += __shfl_xor_sync(0xffffffffu, denominator_low, 1);
    denominator_high += __shfl_xor_sync(0xffffffffu, denominator_high, 1);
    denominator_low += __shfl_xor_sync(0xffffffffu, denominator_low, 2);
    denominator_high += __shfl_xor_sync(0xffffffffu, denominator_high, 2);
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int row = tile_start + quad + half * 8;
        if (row >= rows) continue;
        const float denominator = half ? denominator_high : denominator_low;
        const long long at = ((long long)row * heads + head) * head_dim + 2 * slot;
        #pragma unroll
        for (int tile = 0; tile < dim_groups; ++tile) {
            float2 value = make_float2(sum[tile][half * 2] / denominator,
                                       sum[tile][half * 2 + 1] / denominator);
            if constexpr (GATE) {
                // The gate expression of qwen_attention_prefill_unpack_norm.
                const float2 gate =
                    *reinterpret_cast<const float2*>(gates + at + tile * 8);
                value.x = value.x
                    / (1.0f + expf(-fminf(fmaxf(gate.x, -80.0f), 80.0f)));
                value.y = value.y
                    / (1.0f + expf(-fminf(fmaxf(gate.y, -80.0f), 80.0f)));
            }
            *reinterpret_cast<float2*>(output + at + tile * 8) = value;
        }
    }
}
// One block per SM at 256 dims: a lane holds 128 output sums and 64 query
// registers, and capping it at the 128 registers two blocks would need
// spills and runs 1.7x slower.
#define QWEN_ATTENTION_PREFILL_MMA_CACHE(name, OPERAND, DIM, GATE, CACHE) \
extern "C" __global__ __launch_bounds__(256, 1) void name( \
    const float* queries, const float* gates, const CACHE* keys, \
    const CACHE* values, float* output, const int heads, \
    const int kv_heads, const int rows, const int capacity, \
    const int base_position, const float scale \
) { \
    qwen_attention_prefill_mma_impl<OPERAND, DIM, GATE, CACHE>( \
        queries, gates, keys, values, output, heads, kv_heads, rows, \
        capacity, base_position, scale); \
}
#define QWEN_ATTENTION_PREFILL_MMA(name, OPERAND, DIM, GATE) \
    QWEN_ATTENTION_PREFILL_MMA_CACHE(name, OPERAND, DIM, GATE, OPERAND)
QWEN_ATTENTION_PREFILL_MMA(qwen_attention_prefill_mma_gate_f16_256_s8, __half, 256, true)
QWEN_ATTENTION_PREFILL_MMA(qwen_attention_prefill_mma_f16_256_s8, __half, 256, false)
QWEN_ATTENTION_PREFILL_MMA(qwen_attention_prefill_mma_gate_bf16_256_s8, __nv_bfloat16, 256, true)
QWEN_ATTENTION_PREFILL_MMA(qwen_attention_prefill_mma_bf16_256_s8, __nv_bfloat16, 256, false)
QWEN_ATTENTION_PREFILL_MMA_CACHE(qwen_attention_prefill_mma_gate_q8_256_s8, __half, 256, true, unsigned char)
QWEN_ATTENTION_PREFILL_MMA_CACHE(qwen_attention_prefill_mma_q8_256_s8, __half, 256, false, unsigned char)
#undef QWEN_ATTENTION_PREFILL_MMA
#undef QWEN_ATTENTION_PREFILL_MMA_CACHE
#endif
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// QSA sparse attention, one block per (KV head, row): the row's own slot
// list -- its selected blocks and tail, nothing else -- on the tensor cores.
// kv_attention_gqa_q8x_impl's loop: the 8 query heads sharing a KV head are
// the mma's N and 16 keys its M, so a single query fills the tensor cores
// and no position is computed for a row that did not select it. Four warps
// take interleaved 16-key windows, each staging its raw q8_0 rows with
// cp.async (the next window's keys under this one's softmax and P.V), then
// merge; the epilogue divides by the denominator and applies the sigmoid
// gate. Neighbouring rows select nearly the same blocks and run side by side
// (blockIdx.y is the row), so most of the gather comes out of L2.
//
// Decode has one row, which two blocks would walk alone: with `partial` set,
// blockIdx.y is instead a tile of tile_keys entries of row 0's list, and the
// epilogue writes kv_attention_fused_merge256's records (the tile's maximum,
// denominator and unnormalised sums, per head) in place of gated rows;
// `gates` and `output` are then unused.
// q8_0 cache, 256-dim heads in groups of exactly 8.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
extern "C" __global__ __launch_bounds__(128, 2) void qsa_attention_rows_gqa_q8_256(
    const float* queries, const float* gates, const unsigned char* keys,
    const unsigned char* values, const int* slots, const int slot_stride,
    const int* counts, float* output, const int heads, const int kv_heads,
    const int capacity, const float scale, float* partial, const int tile_keys
) {
    constexpr int warp_count = 4;
    constexpr int share = 8;
    constexpr int dim = 256;
    constexpr int keys_per_step = 16;
    constexpr int fragments = dim / 16;
    constexpr int row_bytes = (dim / 32) * 34;      // 272
    constexpr int row_vectors = row_bytes / 16;     // 17
    constexpr float negative = -3.402823466e+38F / 2.0f;

    const int kv_head = blockIdx.x;
    const bool tiled = partial != nullptr;
    const int row = tiled ? 0 : (int)blockIdx.y;
    const int tile = tiled ? (int)blockIdx.y : 0;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = lane >> 2;
    const int quad = lane & 3;
    if (kv_head >= kv_heads || heads != kv_heads * share || (tiled && tile_keys <= 0)) return;

    __shared__ __align__(16) unsigned char raw_keys[warp_count][keys_per_step * row_bytes];
    __shared__ __align__(16) unsigned char raw_values[warp_count][keys_per_step * row_bytes];
    __shared__ float merged[warp_count][dim];
    __shared__ float warp_maximum[warp_count];
    __shared__ float warp_denominator[warp_count];
    __shared__ float warp_scale[warp_count];
    __shared__ float row_denominator;
    __shared__ float row_maximum;
    unsigned char* my_keys = raw_keys[warp];
    unsigned char* my_values = raw_values[warp];

    // This block's entries are [begin, count) of the row's list.
    const int list_count = counts[row];
    const int begin = tiled ? tile * tile_keys : 0;
    const int count = tiled ? min(list_count, begin + tile_keys) : list_count;
    const int* row_slots = slots + (long long)row * slot_stride;
    const int head_base = kv_head * share;
    const long long row_head = (long long)row * heads + head_base;

    unsigned int query_operand[fragments][2];
    {
        const float* q = queries + (row_head + group) * dim;
        #pragma unroll
        for (int fragment = 0; fragment < fragments; ++fragment) {
            const int start = fragment * 16 + 2 * quad;
            query_operand[fragment][0] = kv_mma_pack<__half>(
                q[start] * scale, q[start + 1] * scale);
            query_operand[fragment][1] = kv_mma_pack<__half>(
                q[start + 8] * scale, q[start + 9] * scale);
        }
    }
    float output_sum[fragments][4];
    #pragma unroll
    for (int fragment = 0; fragment < fragments; ++fragment) {
        #pragma unroll
        for (int element = 0; element < 4; ++element) output_sum[fragment][element] = 0.0f;
    }
    float running_maximum[2] = {negative, negative};
    float running_denominator[2] = {0.0f, 0.0f};

    const unsigned int keys_shared = (unsigned int)__cvta_generic_to_shared(my_keys);
    const unsigned int values_shared = (unsigned int)__cvta_generic_to_shared(my_values);
    // One 16-entry window of the slot list into a warp's raw rows. Entries
    // past the list are zeroed: a garbage f16 there would turn its zero
    // probability into NaN in the P.V product.
    auto fetch = [&](const unsigned char* cache, unsigned char* raw,
                     const unsigned int raw_shared, const int base) {
        const int live = min(keys_per_step, count - base);
        for (int index = lane; index < keys_per_step * row_vectors; index += 32) {
            const int key = index / row_vectors;
            const int column = index - key * row_vectors;
            const int offset = key * row_bytes + column * 16;
            if (key >= live) {
                const uint4 zero = {0u, 0u, 0u, 0u};
                *reinterpret_cast<uint4*>(raw + offset) = zero;
                continue;
            }
            const long long source =
                ((long long)kv_head * capacity + row_slots[base + key]) * row_bytes + column * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         :: "r"(raw_shared + offset), "l"(cache + source));
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    // Groups go out K, V, K, V...: the next window's keys are copied while
    // this window's softmax and P.V run, its values while the next scores do.
    const int stride_keys = warp_count * keys_per_step;
    int base = begin + warp * keys_per_step;
    if (base < count) { fetch(keys, my_keys, keys_shared, base); fetch(values, my_values, values_shared, base); }
    for (; base < count; base += stride_keys) {
        const int live = min(keys_per_step, count - base);
        const int next = base + stride_keys;
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncwarp();
        // Scores: A = K (key x dim), straight out of the raw rows.
        float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int fragment = 0; fragment < fragments; ++fragment) {
            const int block = fragment >> 1;
            const int within = (fragment & 1) * 16 + 2 * quad;
            const unsigned char* low = my_keys + group * row_bytes + block * 34;
            const unsigned char* high = low + 8 * row_bytes;
            const float low_factor = __half2float(*reinterpret_cast<const __half*>(low));
            const float high_factor = __half2float(*reinterpret_cast<const __half*>(high));
            const char2 a0 = *reinterpret_cast<const char2*>(low + 2 + within);
            const char2 a1 = *reinterpret_cast<const char2*>(high + 2 + within);
            const char2 a2 = *reinterpret_cast<const char2*>(low + 2 + within + 8);
            const char2 a3 = *reinterpret_cast<const char2*>(high + 2 + within + 8);
            unsigned int operand[4];
            operand[0] = kv_mma_pack<__half>(low_factor * (float)a0.x, low_factor * (float)a0.y);
            operand[1] = kv_mma_pack<__half>(high_factor * (float)a1.x, high_factor * (float)a1.y);
            operand[2] = kv_mma_pack<__half>(low_factor * (float)a2.x, low_factor * (float)a2.y);
            operand[3] = kv_mma_pack<__half>(high_factor * (float)a3.x, high_factor * (float)a3.y);
            kv_mma_m16n8k16(score, operand, query_operand[fragment], (const __half*)nullptr);
        }
        #pragma unroll
        for (int element = 0; element < 4; ++element)
            if (8 * (element / 2) + group >= live) score[element] = negative;
        float updated[2] = {fmaxf(score[0], score[2]), fmaxf(score[1], score[3])};
        #pragma unroll
        for (int offset = 4; offset <= 16; offset <<= 1) {
            updated[0] = fmaxf(updated[0], __shfl_xor_sync(0xffffffff, updated[0], offset));
            updated[1] = fmaxf(updated[1], __shfl_xor_sync(0xffffffff, updated[1], offset));
        }
        float rescale[2];
        #pragma unroll
        for (int column = 0; column < 2; ++column) {
            updated[column] = fmaxf(running_maximum[column], updated[column]);
            rescale[column] = __expf(running_maximum[column] - updated[column]);
            running_maximum[column] = updated[column];
            running_denominator[column] *= rescale[column];
        }
        #pragma unroll
        for (int fragment = 0; fragment < fragments; ++fragment) {
            #pragma unroll
            for (int element = 0; element < 4; ++element)
                output_sum[fragment][element] *= rescale[element & 1];
        }
        float probability[4];
        #pragma unroll
        for (int element = 0; element < 4; ++element)
            probability[element] = __expf(score[element] - running_maximum[element & 1]);
        float sum[2] = {probability[0] + probability[2], probability[1] + probability[3]};
        #pragma unroll
        for (int offset = 4; offset <= 16; offset <<= 1) {
            sum[0] += __shfl_xor_sync(0xffffffff, sum[0], offset);
            sum[1] += __shfl_xor_sync(0xffffffff, sum[1], offset);
        }
        running_denominator[0] += sum[0];
        running_denominator[1] += sum[1];
        __syncwarp();
        if (next < count) fetch(keys, my_keys, keys_shared, next);
        else asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncwarp();
        unsigned int probability_operand[2];
        probability_operand[0] = kv_mma_movmatrix(kv_mma_pack<__half>(probability[0], probability[1]));
        probability_operand[1] = kv_mma_movmatrix(kv_mma_pack<__half>(probability[2], probability[3]));

        // P.V: A = V^T (dim x key). Keys 2q, 2q+1, 2q+8, 2q+9 of dims g, g+8.
        const unsigned char* key0 = my_values + (2 * quad) * row_bytes;
        const unsigned char* key1 = key0 + row_bytes;
        const unsigned char* key8 = key0 + 8 * row_bytes;
        const unsigned char* key9 = key8 + row_bytes;
        #pragma unroll
        for (int block = 0; block < dim / 32; ++block) {
            const int at = block * 34;
            const float f0 = __half2float(*reinterpret_cast<const __half*>(key0 + at));
            const float f1 = __half2float(*reinterpret_cast<const __half*>(key1 + at));
            const float f8 = __half2float(*reinterpret_cast<const __half*>(key8 + at));
            const float f9 = __half2float(*reinterpret_cast<const __half*>(key9 + at));
            #pragma unroll
            for (int half_block = 0; half_block < 2; ++half_block) {
                const int d0 = at + 2 + half_block * 16 + group;
                const int d1 = d0 + 8;
                unsigned int operand[4];
                operand[0] = kv_mma_pack<__half>(f0 * (float)(signed char)key0[d0], f1 * (float)(signed char)key1[d0]);
                operand[1] = kv_mma_pack<__half>(f0 * (float)(signed char)key0[d1], f1 * (float)(signed char)key1[d1]);
                operand[2] = kv_mma_pack<__half>(f8 * (float)(signed char)key8[d0], f9 * (float)(signed char)key9[d0]);
                operand[3] = kv_mma_pack<__half>(f8 * (float)(signed char)key8[d1], f9 * (float)(signed char)key9[d1]);
                kv_mma_m16n8k16(output_sum[block * 2 + half_block], operand,
                                probability_operand, (const __half*)nullptr);
            }
        }
        __syncwarp();
        if (next < count) fetch(values, my_values, values_shared, next);
        else asm volatile("cp.async.commit_group;\n" ::);
    }
    asm volatile("cp.async.wait_group 0;\n" ::);

    // Merge the four warps head by head, then divide and gate.
    #pragma unroll
    for (int index = 0; index < share; ++index) {
        __syncthreads();
        if (quad == index / 2) {
            if (group == 0) {
                warp_maximum[warp] = running_maximum[index & 1];
                warp_denominator[warp] = running_denominator[index & 1];
            }
            #pragma unroll
            for (int fragment = 0; fragment < fragments; ++fragment) {
                merged[warp][fragment * 16 + group] = output_sum[fragment][index & 1];
                merged[warp][fragment * 16 + 8 + group] = output_sum[fragment][2 + (index & 1)];
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float maximum = warp_maximum[0];
            #pragma unroll
            for (int other = 1; other < warp_count; ++other)
                maximum = fmaxf(maximum, warp_maximum[other]);
            float denominator = 0.0f;
            #pragma unroll
            for (int other = 0; other < warp_count; ++other) {
                // A warp whose windows all lay past the list saw nothing.
                const float factor = warp_denominator[other] == 0.0f
                    ? 0.0f : __expf(warp_maximum[other] - maximum);
                warp_scale[other] = factor;
                denominator += warp_denominator[other] * factor;
            }
            row_denominator = denominator;
            row_maximum = maximum;
        }
        __syncthreads();
        if (tiled) {
            float* record = partial
                + ((long long)(head_base + index) * gridDim.y + tile) * (dim + 2);
            if (threadIdx.x == 0) { record[0] = row_maximum; record[1] = row_denominator; }
            for (int d = threadIdx.x; d < dim; d += blockDim.x) {
                float result = 0.0f;
                #pragma unroll
                for (int other = 0; other < warp_count; ++other)
                    result += merged[other][d] * warp_scale[other];
                record[d + 2] = result;
            }
            continue;
        }
        const long long at = (row_head + index) * dim;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float result = 0.0f;
            #pragma unroll
            for (int other = 0; other < warp_count; ++other)
                result += merged[other][d] * warp_scale[other];
            const float gate = gates[at + d];
            output[at + d] = result / row_denominator
                / (1.0f + expf(-fminf(fmaxf(gate, -80.0f), 80.0f)));
        }
    }
}
#endif
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
template<int maximum_head_dim>
__device__ void kv_attention_fused_merge_impl(
    const float* partial,
    float* output,
    const int heads,
    const int head_dim,
    const int tile_count
) {
    constexpr int maximum_tiles = 512;
    const int head = blockIdx.x;
    if (head >= heads || head_dim > maximum_head_dim ||
        tile_count <= 0 || tile_count > maximum_tiles)
        return;
    const int stride = maximum_head_dim + 2;
    const float* head_partial =
        partial + (long long)head * tile_count * stride;
    __shared__ float tile_scale[maximum_tiles];
    __shared__ float inverse_denominator;
    if (threadIdx.x == 0) {
        float maximum = head_partial[0];
        for (int tile = 1; tile < tile_count; ++tile)
            maximum = fmaxf(maximum, head_partial[tile * stride]);
        float denominator = 0.0f;
        for (int tile = 0; tile < tile_count; ++tile) {
            const float factor =
                __expf(head_partial[tile * stride] - maximum);
            tile_scale[tile] = factor;
            denominator += head_partial[tile * stride + 1] * factor;
        }
        inverse_denominator = 1.0f / denominator;
    }
    __syncthreads();
    for (int dimension = threadIdx.x;
         dimension < head_dim;
         dimension += blockDim.x) {
        float result = 0.0f;
        for (int tile = 0; tile < tile_count; ++tile) {
            result += head_partial[tile * stride + dimension + 2]
                * tile_scale[tile];
        }
        output[head * head_dim + dimension] =
            result * inverse_denominator;
    }
}

extern "C" __global__ void kv_attention_fused_merge(
    const float* partial, float* output,
    const int heads, const int head_dim, const int tile_count
) {
    kv_attention_fused_merge_impl<128>(
        partial, output, heads, head_dim, tile_count);
}

// The 256-dim twin. The partial record stride follows maximum_head_dim, so a
// merge must be paired with the tiles kernel of the same width.
extern "C" __global__ void kv_attention_fused_merge256(
    const float* partial, float* output,
    const int heads, const int head_dim, const int tile_count
) {
    kv_attention_fused_merge_impl<256>(
        partial, output, heads, head_dim, tile_count);
}

// And the 512-dim twin, for Gemma 4's global-attention layers. The per-tile
// shared buffer grows to 16 KB, still inside the static budget.
extern "C" __global__ void kv_attention_fused_merge512(
    const float* partial, float* output,
    const int heads, const int head_dim, const int tile_count
) {
    kv_attention_fused_merge_impl<512>(
        partial, output, heads, head_dim, tile_count);
}

// Portable compatibility entry point used by the small C ABI parity tests.
// The native Qwen decode path uses the parallel score/value kernels above.
extern "C" __global__
void kv_attention(
    const float* query,
    const float* keys,
    const float* values,
    float* output,
    const int heads,
    const int kv_heads,
    const int head_dim,
    const int tokens,
    const int capacity,
    const float scale
) {
    const int head = blockIdx.x;
    if (head >= heads || threadIdx.x != 0) return;
    const int group = heads / kv_heads;
    const int kv_head = head / group;
    const float* q = query + head * head_dim;
    float maximum = -3.402823466e+38F;
    for (int token = 0; token < tokens; ++token) {
        float score = 0.0f;
        const float* k = keys + (kv_head * capacity + token) * head_dim;
        for (int d = 0; d < head_dim; ++d) score += q[d] * k[d];
        maximum = fmaxf(maximum, score * scale);
    }
    float denominator = 0.0f;
    for (int d = 0; d < head_dim; ++d) output[head * head_dim + d] = 0.0f;
    for (int token = 0; token < tokens; ++token) {
        float score = 0.0f;
        const float* k = keys + (kv_head * capacity + token) * head_dim;
        for (int d = 0; d < head_dim; ++d) score += q[d] * k[d];
        const float weight = expf(score * scale - maximum);
        denominator += weight;
        const float* v = values + (kv_head * capacity + token) * head_dim;
        for (int d = 0; d < head_dim; ++d) {
            output[head * head_dim + d] += weight * v[d];
        }
    }
    for (int d = 0; d < head_dim; ++d) {
        output[head * head_dim + d] /= denominator;
    }
}

template<typename KT, typename VT>
__device__ void kv_append_impl(
    const float* current_keys, const float* current_values,
    KT* cache_keys, VT* cache_values,
    const int kv_heads, const int head_dim, const int position, const int capacity
) {
    const int head = blockIdx.x;
    if (head >= kv_heads) return;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const long long slot = ((long long)head * capacity + position) * head_dim + d;
        kv_st(cache_keys, slot, current_keys[head * head_dim + d]);
        kv_st(cache_values, slot, current_values[head * head_dim + d]);
    }
}
#define KV_APPEND(name, KT, VT) \
extern "C" __global__ void name( \
    const float* current_keys, const float* current_values, \
    KT* cache_keys, VT* cache_values, \
    const int kv_heads, const int head_dim, const int position, const int capacity \
) { kv_append_impl<KT, VT>(current_keys, current_values, cache_keys, cache_values, kv_heads, head_dim, position, capacity); }
KV_APPEND(kv_append, float, float) // combined f32 append, used only by the MTP path
#undef KV_APPEND
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// ---- qwen4exp gated residual + PLE ----------------------------------------
// Semantics: plans/qwen4exp-semantics.md, pinned by
// native/tools/qwen4exp_reference_check.py. The heavy lifting (down/up/inject
// projections, ple key/value projections) runs through the ordinary dense
// matvec kernels; these cover only the elementwise/reduction glue.

// Stream init: the token embedding repeated hc times.
extern "C" __global__
void qwen4_hc_init(
    const float* hidden, float* streams, const int hc, const int hidden_size
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= hc * hidden_size) return;
    streams[index] = hidden[index % hidden_size];
}

// Grouped RMS norm: each group_size chunk normalized independently, one block
// per group, weight spanning the full width (baked (1+w) form).
extern "C" __global__
void qwen4_group_rms(
    const float* input, const float* weights, float* output,
    const int group_size, const float epsilon
) {
    const int group = blockIdx.x;
    const float* in = input + (long long)group * group_size;
    float* out = output + (long long)group * group_size;
    const float* w = weights + (long long)group * group_size;
    float partial = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        partial += in[i] * in[i];
    }
    partial = block_reduce_sum(partial);
    __shared__ float scale;
    if (threadIdx.x == 0)
        scale = rsqrtf(partial / (float)group_size + epsilon);
    __syncthreads();
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        out[i] = in[i] * scale * w[i];
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// hc_post's inject, the next hc_pre's grouped rms and its Q8 quantization in
// one launch: qwen4_hc_inject, qwen4_group_rms and quantize_q8_blocks over the
// normed streams, with each step's arithmetic and reduction order unchanged,
// so the streams, the normed floats and the Q8 blocks are bit-identical to
// the three-launch chain. One block per stream (as qwen4_group_rms). With a
// stride of blockDim (a multiple of 32) over a group_size that is a multiple
// of 32, the thread that norms element i is lane i%32 of the warp that owns
// Q8 block i/32, so the quantization needs no further exchange.
// block_output == nullptr skips the inject.
extern "C" __global__
void qwen4_hc_inject_rms_q8(
    float* streams, const float* block_output, const float* inject_raw,
    const float* weights, float* output, signed char* quantized,
    __half* scales, const int hc, const int group_size, const float epsilon
) {
    const int group = blockIdx.x;
    float* in = streams + (long long)group * group_size;
    float* out = output + (long long)group * group_size;
    const float* w = weights + (long long)group * group_size;
    const int lane = threadIdx.x & 31;
    // The common shape (2048 per stream, 256 threads): eight elements a
    // thread, every load issued before the first is used. The strided loop
    // below waits out one load's latency per step, twice; this is the same
    // arithmetic in the same order, so the result is identical.
    if (group_size == 8 * (int)blockDim.x) {
        float value[8], scale_w[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) value[k] = in[threadIdx.x + k * blockDim.x];
        #pragma unroll
        for (int k = 0; k < 8; ++k) scale_w[k] = w[threadIdx.x + k * blockDim.x];
        if (block_output != nullptr) {
            float added[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) added[k] = block_output[threadIdx.x + k * blockDim.x];
            const float gate = 2.0f / (1.0f + expf(-inject_raw[group] / (float)hc));
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                value[k] += gate * added[k];
                in[threadIdx.x + k * blockDim.x] = value[k];
            }
        }
        float partial = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) partial += value[k] * value[k];
        partial = block_reduce_sum(partial);
        __shared__ float fast_scale;
        if (threadIdx.x == 0)
            fast_scale = rsqrtf(partial / (float)group_size + epsilon);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = threadIdx.x + k * blockDim.x;
            const float normed = value[k] * fast_scale * scale_w[k];
            out[i] = normed;
            float maximum = fabsf(normed);
            for (int offset = 16; offset > 0; offset >>= 1)
                maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
            maximum = __shfl_sync(0xffffffff, maximum, 0);
            const float block_scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
            const long long element = (long long)group * group_size + i;
            if (lane == 0) scales[element / 32] = __float2half(block_scale);
            quantized[element] = (signed char)max(-127, min(127, __float2int_rn(normed / block_scale)));
        }
        return;
    }
    float partial = 0.0f;
    if (block_output != nullptr) {
        const float gate = 2.0f / (1.0f + expf(-inject_raw[group] / (float)hc));
        for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
            in[i] += gate * block_output[i];
            partial += in[i] * in[i];
        }
    } else {
        for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
            partial += in[i] * in[i];
        }
    }
    partial = block_reduce_sum(partial);
    __shared__ float scale;
    if (threadIdx.x == 0)
        scale = rsqrtf(partial / (float)group_size + epsilon);
    __syncthreads();
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        const float value = in[i] * scale * w[i];
        out[i] = value;
        float maximum = fabsf(value);
        for (int offset = 16; offset > 0; offset >>= 1) {
            maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
        }
        maximum = __shfl_sync(0xffffffff, maximum, 0);
        const float block_scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
        const long long element = (long long)group * group_size + i;
        if (lane == 0) scales[element / 32] = __float2half(block_scale);
        quantized[element] = (signed char)max(-127, min(127, __float2int_rn(value / block_scale)));
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// silu(x / divisor) in place; the low-rank mixer's activation.
extern "C" __global__
void qwen4_silu_scale(float* values, const int count, const float divisor) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const float x = values[index] / divisor;
    values[index] = x / (1.0f + expf(-x));
}

// hc_pre's low-rank down projection and inject logits in one launch, over
// the normed streams qwen4_group_rms just wrote: low_rank rows of `down`, then
// (when `inject` is set) hc rows of `inject`, all hc*hidden_size wide. The
// down projection used to run warp-per-row, which is 40 blocks for its 320
// rows and left most of the card idle (13.9 us for 6.5 MB). Here four warps
// split each row's columns and a block does two rows, so it is ~160 blocks
// and 11.7 us -- inject included, which was a launch of its own. The four
// partial sums add in a fixed order, so results are deterministic; against
// the warp form they differ only in fp32 summation order. 256 threads.
extern "C" __global__
void qwen4_hc_down_inject(
    const float* normed, const unsigned short* down,
    const unsigned short* inject, float* low, float* gates,
    const int low_rank, const int hc, const int width
) {
    __shared__ float parts[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 2 + (warp >> 2);
    const int part = warp & 3;
    const int rows = low_rank + (inject ? hc : 0);
    float partial = 0.0f;
    if (row < rows) {
        const unsigned short* row_weights = row < low_rank
            ? down + (long long)row * width
            : inject + (long long)(row - low_rank) * width;
        if (bf16_vectorizable(row_weights, normed, width)) {
            const uint4* packed = (const uint4*)row_weights;
            const int steps = width >> 3;
            for (int step = part * 32 + lane; step < steps; step += 128)
                partial += bf16_dot8(packed[step], normed + step * 8);
        } else {
            for (int column = part * 32 + lane; column < width; column += 128) {
                const unsigned int bits = ((unsigned int)row_weights[column]) << 16;
                partial += __uint_as_float(bits) * normed[column];
            }
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0) parts[warp] = partial;
    __syncthreads();
    if ((threadIdx.x & 127) == 0 && row < rows) {
        const int first = warp;  // 0 or 4: this row's four warps
        const float value = parts[first] + parts[first + 1]
            + parts[first + 2] + parts[first + 3];
        if (row < low_rank) low[row] = value;
        else gates[row - low_rank] = value;
    }
}

// hc_pre's back half in one launch: silu(low / divisor), the up projection
// back to hc*hidden_size, and the sigmoid-gated mean over the streams that
// makes the block input -- formerly qwen4_silu_scale, bf16_matvec_warp and
// qwen4_hc_mix. A warp owns one hidden index and computes its hc up rows
// (s*hidden_size + i) with bf16_matvec_warp's dot, then lane 0 mixes them in
// qwen4_hc_mix's order, so the result is bit-identical to that chain. `low`
// is left as the down projection wrote it. 256 threads, eight hidden indices
// per block, low_rank floats of dynamic shared memory.
extern "C" __global__
void qwen4_hc_up_mix(
    const float* low, const unsigned short* up, const float* normed,
    float* block_input, const int hc, const int hidden_size,
    const int low_rank, const float divisor
) {
    extern __shared__ float activated[];
    for (int j = threadIdx.x; j < low_rank; j += blockDim.x) {
        const float x = low[j] / divisor;
        activated[j] = x / (1.0f + expf(-x));
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (i >= hidden_size) return;
    float total = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const long long row = (long long)s * hidden_size + i;
        const unsigned short* row_weights = up + row * low_rank;
        float partial = 0.0f;
        if (bf16_vectorizable(row_weights, activated, low_rank)) {
            const uint4* packed = (const uint4*)row_weights;
            const int steps = low_rank >> 3;
            for (int step = lane; step < steps; step += 32)
                partial += bf16_dot8(packed[step], activated + step * 8);
        } else {
            for (int column = lane; column < low_rank; column += 32) {
                const unsigned int bits = ((unsigned int)row_weights[column]) << 16;
                partial += __uint_as_float(bits) * activated[column];
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            partial += __shfl_down_sync(0xffffffff, partial, offset);
        if (lane == 0) {
            const float gate = 1.0f / (1.0f + expf(-partial));
            total += gate * normed[row];
        }
    }
    if (lane == 0) block_input[i] = total / (float)hc;
}

// The Q8_0 twins of qwen4_hc_down_inject and qwen4_hc_up_mix, for
// checkpoints that store the mixers as Q8_0 (the unsloth Qwen4 GGUFs do).
// Without them hc_pre ran a quantize and a matvec per projection (one block
// per row; the up matvec, over a 256-wide input, kept 8 of 64 threads busy at
// ~260 GB/s), plus the silu and the mix. Launch shapes match the bf16 kernels.
//
// The down projection and the inject logits read the normed streams in Q8
// form (quantize_q8_blocks, written by the caller) through q80_q8_group, the
// dense matvec's own group dot, so each group sums exactly as there; only the
// order the groups add in differs, as in the bf16 kernel.
extern "C" __global__
void qwen4_hc_down_inject_q8(
    const signed char* vector, const __half* vector_scales,
    const unsigned char* down, const unsigned char* inject,
    float* low, float* gates,
    const int low_rank, const int hc, const int width
) {
    __shared__ float parts[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 2 + (warp >> 2);
    const int part = warp & 3;
    const int rows = low_rank + (inject ? hc : 0);
    const int groups = width >> 5;
    const long long row_bytes = (long long)groups * 34;
    float partial = 0.0f;
    if (row < rows) {
        const unsigned char* row_weights = row < low_rank
            ? down + (long long)row * row_bytes
            : inject + (long long)(row - low_rank) * row_bytes;
        for (int group = part * 32 + lane; group < groups; group += 128)
            partial += q80_q8_group(row_weights, vector, vector_scales, group);
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0) parts[warp] = partial;
    __syncthreads();
    if ((threadIdx.x & 127) == 0 && row < rows) {
        const int first = warp;
        const float value = parts[first] + parts[first + 1]
            + parts[first + 2] + parts[first + 3];
        if (row < low_rank) low[row] = value;
        else gates[row - low_rank] = value;
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// A warp per hidden index, as in qwen4_hc_up_mix. Its up rows are only
// low_rank/32 groups (8 at low_rank 256, 272 bytes), so four lanes share a
// group, eight values each, and the warp issues the loads of up to four
// stream rows before reducing any of them. The activation is the float
// silu(low / divisor) and the weights are d*q, as the reference dequantizes.
// 256 threads, at most 40 registers: six blocks a SM, so the 256 blocks of
// hidden 2048 fit one wave on a 46-SM card (at 48 registers it took two).
extern "C" __global__ __launch_bounds__(256, 6)
void qwen4_hc_up_mix_q8(
    const float* low, const unsigned char* up, const float* normed,
    float* block_input, const int hc, const int hidden_size,
    const int low_rank, const float divisor
) {
    extern __shared__ float activated[];
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int groups = low_rank >> 5;
    const long long row_bytes = (long long)groups * 34;
    // The common shape (low_rank 256: one unit a lane, at most four streams):
    // the weights do not depend on the activation, so their loads go out
    // before the silu and its barrier instead of after them, and the two
    // memory latencies overlap. Same products in the same order as below.
    if (groups == 8 && hc <= 4) {
        const int group = lane >> 2;
        const int quarter = lane & 3;
        float d[4];
        unsigned short bits[4][4];
        if (i < hidden_size) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k >= hc) break;
                const long long row = (long long)k * hidden_size + i;
                const unsigned char* base = up + row * row_bytes + (long long)group * 34;
                d[k] = __half2float(*(const __half*)base);
                const unsigned short* quants =
                    (const unsigned short*)(base + 2 + quarter * 8);
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) bits[k][pair] = quants[pair];
            }
        }
        for (int j = threadIdx.x; j < low_rank; j += blockDim.x) {
            const float x = low[j] / divisor;
            activated[j] = x / (1.0f + expf(-x));
        }
        __syncthreads();
        if (i >= hidden_size) return;
        const float* values = activated + group * 32 + quarter * 8;
        float total = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k >= hc) break;
            float sum = 0.0f;
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const unsigned short b = bits[k][pair];
                sum += (float)(signed char)(b & 0xff) * values[2 * pair]
                     + (float)(signed char)(b >> 8) * values[2 * pair + 1];
            }
            float value = 0.0f + sum * d[k];
            for (int offset = 16; offset > 0; offset >>= 1)
                value += __shfl_down_sync(0xffffffff, value, offset);
            if (lane == 0) {
                const long long row = (long long)k * hidden_size + i;
                const float gate = 1.0f / (1.0f + expf(-value));
                total += gate * normed[row];
            }
        }
        if (lane == 0) block_input[i] = total / (float)hc;
        return;
    }
    for (int j = threadIdx.x; j < low_rank; j += blockDim.x) {
        const float x = low[j] / divisor;
        activated[j] = x / (1.0f + expf(-x));
    }
    __syncthreads();
    if (i >= hidden_size) return;
    float total = 0.0f;
    for (int first = 0; first < hc; first += 4) {
        const int count = min(4, hc - first);
        float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int unit = lane; unit < groups * 4; unit += 32) {
            const int group = unit >> 2;
            const int quarter = unit & 3;
            const float* values = activated + group * 32 + quarter * 8;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k >= count) break;
                const long long row = (long long)(first + k) * hidden_size + i;
                const unsigned char* base = up + row * row_bytes + (long long)group * 34;
                const float d = __half2float(*(const __half*)base);
                const unsigned short* quants =
                    (const unsigned short*)(base + 2 + quarter * 8);
                float sum = 0.0f;
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const unsigned short bits = quants[pair];
                    sum += (float)(signed char)(bits & 0xff) * values[2 * pair]
                         + (float)(signed char)(bits >> 8) * values[2 * pair + 1];
                }
                partial[k] += sum * d;
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k >= count) break;
            float value = partial[k];
            for (int offset = 16; offset > 0; offset >>= 1)
                value += __shfl_down_sync(0xffffffff, value, offset);
            if (lane == 0) {
                const long long row = (long long)(first + k) * hidden_size + i;
                const float gate = 1.0f / (1.0f + expf(-value));
                total += gate * normed[row];
            }
        }
    }
    if (lane == 0) block_input[i] = total / (float)hc;
}

// block_input = mean over streams of sigmoid(up_out) * normed.
extern "C" __global__
void qwen4_hc_mix(
    const float* normed, const float* up_out, float* block_input,
    const int hc, const int hidden_size
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden_size) return;
    float total = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const long long at = (long long)s * hidden_size + i;
        const float gate = 1.0f / (1.0f + expf(-up_out[at]));
        total += gate * normed[at];
    }
    block_input[i] = total / (float)hc;
}

// streams += 2*sigmoid(inject_raw/hc)[stream] * block_output. The residual
// base is the pre-norm streams, which is exactly what `streams` still holds.
extern "C" __global__
void qwen4_hc_inject(
    float* streams, const float* block_output, const float* inject_raw,
    const int hc, const int hidden_size
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= hc * hidden_size) return;
    const int s = index / hidden_size;
    const float w =
        2.0f / (1.0f + expf(-inject_raw[s] / (float)hc));
    streams[index] += w * block_output[index % hidden_size];
}

// Per-stream gate: signed sqrt of the key.query dot over sqrt(hidden).
// Stores the raw gate; the consumer applies the sigmoid.
extern "C" __global__
void qwen4_ple_gate(
    const float* key_normed, const float* query_normed, float* gates,
    const int hidden_size
) {
    const int s = blockIdx.x;
    const float* k = key_normed + (long long)s * hidden_size;
    const float* q = query_normed + (long long)s * hidden_size;
    float partial = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x)
        partial += k[i] * q[i];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) {
        float g = partial / sqrtf((float)hidden_size);
        const float magnitude = sqrtf(fmaxf(fabsf(g), 1e-6f));
        gates[s] = g < 0.0f ? -magnitude : magnitude;
    }
}

// gated value: out[s][i] = sigmoid(gates[s]) * value[i].
extern "C" __global__
void qwen4_ple_gv(
    const float* value, const float* gates, float* out,
    const int hc, const int hidden_size
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= hc * hidden_size) return;
    const float gate = 1.0f / (1.0f + expf(-gates[index / hidden_size]));
    out[index] = gate * value[index % hidden_size];
}

// Dilated depthwise causal conv, single-token step. State is channel-major
// [(kernel-1)*dilation] per channel, oldest first; the newest column is the
// current input, which also shifts in. Output = silu(conv).
extern "C" __global__
void qwen4_ple_conv_step(
    const float* input, const float* weights, float* state, float* output,
    const int channels, const int kernel_size, const int dilation
) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const int len = (kernel_size - 1) * dilation;
    float* channel_state = state + (long long)channel * len;
    const float* channel_weights = weights + (long long)channel * kernel_size;
    const float current = input[channel];
    float value = channel_weights[kernel_size - 1] * current;
    for (int tap = 0; tap + 1 < kernel_size; ++tap) {
        // Tap `tap` reads (kernel-1-tap)*dilation steps back; newest state
        // column is time -1 at index len-1.
        value += channel_weights[tap] *
            channel_state[len - (kernel_size - 1 - tap) * dilation];
    }
    for (int index = 0; index + 1 < len; ++index)
        channel_state[index] = channel_state[index + 1];
    channel_state[len - 1] = current;
    output[channel] = value / (1.0f + expf(-value));
}

// streams += gv + conv_out (the PLE delta, added in stream space). Pure
// elementwise, so the rows path reuses it with count = rows * wide.
extern "C" __global__
void qwen4_ple_add(
    float* streams, const float* gv, const float* conv_out, const int wide
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= wide) return;
    streams[index] += gv[index] + conv_out[index];
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// ---- qwen4exp gated residual + PLE, rows (batched prefill) forms ----------
// Same math as the single-token kernels above with blockIdx.y as the row.
// qwen4_silu_scale and qwen4_ple_add serve both paths (elementwise).

extern "C" __global__
void qwen4_hc_init_rows(
    const float* hidden, float* streams, const int hc, const int hidden_size
) {
    const long long row = blockIdx.y;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= hc * hidden_size) return;
    streams[row * hc * hidden_size + index] =
        hidden[row * hidden_size + index % hidden_size];
}

extern "C" __global__
void qwen4_group_rms_rows(
    const float* input, const float* weights, float* output,
    const int groups, const int group_size, const float epsilon
) {
    const long long row = blockIdx.y;
    const int group = blockIdx.x;
    const long long at = (row * groups + group) * group_size;
    const float* in = input + at;
    float* out = output + at;
    const float* w = weights + (long long)group * group_size;
    float partial = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x)
        partial += in[i] * in[i];
    partial = block_reduce_sum(partial);
    __shared__ float scale;
    if (threadIdx.x == 0)
        scale = rsqrtf(partial / (float)group_size + epsilon);
    __syncthreads();
    for (int i = threadIdx.x; i < group_size; i += blockDim.x)
        out[i] = in[i] * scale * w[i];
}

// qwen4_group_rms_rows that also writes the Q8 copy the next dense
// projection reads, in quantize_q8_blocks_rows's layout (int8 row-major at the
// full row width, one half scale per 32 values at scale_stride halves a row).
// The hyper-connection pre-norm's 4x-hidden output was otherwise written in
// f32 and read straight back by a separate quantize pass, twice a layer.
// Each 32-value group is quantized from the exact float stored to `output`,
// so the Q8 bytes and scales equal what the separate pass produced. Needs
// group_size and blockDim to be multiples of 32, so every warp covers one
// whole group per step.
extern "C" __global__
void qwen4_group_rms_q8_rows(
    const float* input, const float* weights, float* output,
    signed char* q8, __half* scales,
    const int groups, const int group_size, const float epsilon,
    const int scale_stride
) {
    const long long row = blockIdx.y;
    const int group = blockIdx.x;
    const long long at = (row * groups + group) * group_size;
    const float* in = input + at;
    float* out = output + at;
    signed char* q = q8 + at;
    __half* s = scales + row * scale_stride + (long long)group * (group_size / 32);
    const float* w = weights + (long long)group * group_size;
    float partial = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x)
        partial += in[i] * in[i];
    partial = block_reduce_sum(partial);
    __shared__ float scale;
    if (threadIdx.x == 0)
        scale = rsqrtf(partial / (float)group_size + epsilon);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        const float value = in[i] * scale * w[i];
        out[i] = value;
        float maximum = fabsf(value);
        for (int offset = 16; offset > 0; offset >>= 1)
            maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
        maximum = __shfl_sync(0xffffffff, maximum, 0);
        const float group_scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
        if (lane == 0) s[i / 32] = __float2half(group_scale);
        q[i] = (signed char)max(-127, min(127, __float2int_rn(value / group_scale)));
    }
}

extern "C" __global__
void qwen4_hc_mix_rows(
    const float* normed, const float* up_out, float* block_input,
    const int hc, const int hidden_size
) {
    const long long row = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden_size) return;
    const long long wide = (long long)hc * hidden_size;
    float total = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const long long at = row * wide + (long long)s * hidden_size + i;
        const float gate = 1.0f / (1.0f + expf(-up_out[at]));
        total += gate * normed[at];
    }
    block_input[row * hidden_size + i] = total / (float)hc;
}

extern "C" __global__
void qwen4_hc_inject_rows(
    float* streams, const float* block_output, const float* inject_raw,
    const int hc, const int hidden_size
) {
    const long long row = blockIdx.y;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= hc * hidden_size) return;
    const int s = index / hidden_size;
    const float w = 2.0f /
        (1.0f + expf(-inject_raw[row * hc + s] / (float)hc));
    streams[row * (long long)hc * hidden_size + index] +=
        w * block_output[row * hidden_size + index % hidden_size];
}

extern "C" __global__
void qwen4_ple_gate_rows(
    const float* key_normed, const float* query_normed, float* gates,
    const int hc, const int hidden_size
) {
    const long long row = blockIdx.y;
    const int s = blockIdx.x;
    const long long at = (row * hc + s) * (long long)hidden_size;
    const float* k = key_normed + at;
    const float* q = query_normed + at;
    float partial = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x)
        partial += k[i] * q[i];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) {
        float g = partial / sqrtf((float)hidden_size);
        const float magnitude = sqrtf(fmaxf(fabsf(g), 1e-6f));
        gates[row * hc + s] = g < 0.0f ? -magnitude : magnitude;
    }
}

extern "C" __global__
void qwen4_ple_gv_rows(
    const float* value, const float* gates, float* out,
    const int hc, const int hidden_size
) {
    const long long row = blockIdx.y;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= hc * hidden_size) return;
    const float gate = 1.0f /
        (1.0f + expf(-gates[row * hc + index / hidden_size]));
    out[row * (long long)hc * hidden_size + index] =
        gate * value[row * hidden_size + index % hidden_size];
}

// Dilated depthwise causal conv over a whole chunk, sequential in time per
// channel (like delta_conv_sequence), state carried across chunks.
extern "C" __global__
void qwen4_ple_conv_sequence(
    const float* input, const float* weights, float* state, float* output,
    const int tokens, const int channels, const int kernel_size,
    const int dilation
) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const int len = (kernel_size - 1) * dilation;
    float* channel_state = state + (long long)channel * len;
    const float* channel_weights = weights + (long long)channel * kernel_size;
    for (int token = 0; token < tokens; ++token) {
        const float current = input[(long long)token * channels + channel];
        float value = channel_weights[kernel_size - 1] * current;
        for (int tap = 0; tap + 1 < kernel_size; ++tap)
            value += channel_weights[tap] *
                channel_state[len - (kernel_size - 1 - tap) * dilation];
        for (int index = 0; index + 1 < len; ++index)
            channel_state[index] = channel_state[index + 1];
        channel_state[len - 1] = current;
        output[(long long)token * channels + channel] =
            value / (1.0f + expf(-value));
    }
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// QSA indexer (qwen4exp phase 3). Runs once per token on every selecting
// layer, in all three forward paths: stores the token's raw 128-wide index
// key into the per-layer ring and, when the token completes a `ratio`-block,
// derives the block key -- fp32 mean of the ring, rms with the baked k_norm,
// then the same partial half-split rope as qwen_attention_key, anchored at
// the block's FIRST position. A completed block key never changes again.
// One thread block; blockDim must be >= key_len.
extern "C" __global__
void qsa_key_store(
    const float* raw_key, float* ring, float* block_keys,
    const float* norm_weights, const int position, const int ratio,
    const int key_len, const int rotary_dim, const float theta,
    const float epsilon
) {
    const int lane = threadIdx.x;
    const int row = position % ratio;
    if (lane < key_len) ring[row * key_len + lane] = raw_key[lane];
    __syncthreads();
    if (row != ratio - 1) return;
    float pooled = 0.0f;
    if (lane < key_len) {
        for (int r = 0; r < ratio; ++r) pooled += ring[r * key_len + lane];
        pooled /= (float)ratio;
    }
    float square = block_reduce_sum(pooled * pooled);
    __shared__ float inverse_rms;
    if (threadIdx.x == 0) inverse_rms = rsqrtf(square / (float)key_len + epsilon);
    __syncthreads();
    // Stage the normed vector in the output row so the rope pair lanes can
    // read each other, then rotate in place.
    float* out = block_keys + (long long)(position / ratio) * key_len;
    const float normed = pooled * inverse_rms *
        (lane < key_len ? norm_weights[lane] : 0.0f);
    if (lane < key_len) out[lane] = normed;
    __syncthreads();
    float value = normed;
    if (lane < rotary_dim) {
        const int half = rotary_dim / 2;
        const int pair = lane < half ? lane : lane - half;
        const float other = out[lane < half ? lane + half : lane - half];
        const float angle = (float)(position - (ratio - 1))
            / powf(theta, 2.0f * (float)pair / (float)rotary_dim);
        value = lane < half
            ? value * cosf(angle) - other * sinf(angle)
            : value * cosf(angle) + other * sinf(angle);
    }
    __syncthreads();
    if (lane < key_len) out[lane] = value;
}

// Block scores for one query: sum over the indexer heads of relu(q_h . k_b),
// scaled by rsqrt(key_len). The query is already normed and roped
// (qwen_attention_key with the indexer geometry).
extern "C" __global__
void qsa_block_scores(
    const float* query, const float* block_keys, float* scores,
    const int blocks, const int heads, const int key_len
) {
    const int block = blockIdx.x * blockDim.x + threadIdx.x;
    if (block >= blocks) return;
    const float* key = block_keys + (long long)block * key_len;
    float total = 0.0f;
    for (int head = 0; head < heads; ++head) {
        const float* q = query + head * key_len;
        float dot = 0.0f;
        for (int d = 0; d < key_len; ++d) dot += q[d] * key[d];
        total += fmaxf(dot, 0.0f);
    }
    scores[block] = total * rsqrtf((float)key_len);
}

// Sparse attention over an explicit slot list -- the ring kernels with the
// (first+token)%capacity indirection replaced by slots[token]. The list is
// the QSA selection: the top-k blocks' slots ascending plus the incomplete
// tail, so `tokens` is at most budget + ratio - 1.
template<typename KT>
__device__ void kv_scores_indexed_impl(
    const float* query, const KT* keys, const int* slots, float* scores,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity, const float scale
) {
    const int head = blockIdx.x;
    const int token = blockIdx.y * blockDim.x + threadIdx.x;
    if (head >= heads || token >= tokens) return;
    const int kv_head = head / (heads / kv_heads);
    const float* q = query + head * head_dim;
    const KT* k = keys + ((long long)kv_head * capacity + slots[token]) * head_dim;
    float score = 0.0f;
    for (int d = 0; d < head_dim; ++d) score += q[d] * kv_ld(k, d);
    scores[head * tokens + token] = score * scale;
}
#define KV_SCORES_INDEXED(name, T) \
extern "C" __global__ void name(const float* query, const T* keys, const int* slots, \
    float* scores, const int heads, const int kv_heads, const int head_dim, \
    const int tokens, const int capacity, const float scale) { \
    kv_scores_indexed_impl<T>(query, keys, slots, scores, heads, kv_heads, head_dim, tokens, capacity, scale); \
}
KV_SCORES_INDEXED(kv_attention_scores_indexed, float)
KV_SCORES_INDEXED(kv_attention_scores_f16_indexed, __half)
KV_SCORES_INDEXED(kv_attention_scores_bf16_indexed, __nv_bfloat16)
#undef KV_SCORES_INDEXED
extern "C" __global__ void kv_attention_scores_q8_indexed(
    const float* query, const unsigned char* keys, const int* slots,
    float* scores, const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity, const float scale
) {
    const int head=blockIdx.x, token=blockIdx.y*blockDim.x+threadIdx.x;
    if(head>=heads||token>=tokens)return;
    const int kv_head=head/(heads/kv_heads), blocks=head_dim/32;
    const float* q=query+head*head_dim;
    const unsigned char* k=keys+((long long)kv_head*capacity+slots[token])*blocks*34;
    float score=0.0f;
    for(int d=0;d<head_dim;++d)score+=q[d]*kv_ld_q8(k,d);
    scores[head*tokens+token]=score*scale;
}

template<typename VT>
__device__ void kv_values_indexed_impl(
    float* scores, const VT* values, const int* slots, float* output,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity
) {
    const int head=blockIdx.x;
    if(head>=heads)return;
    const int kv_head=head/(heads/kv_heads);
    float* head_scores=scores+head*tokens;
    float local_maximum=-3.402823466e+38F;
    for(int token=threadIdx.x;token<tokens;token+=blockDim.x)local_maximum=fmaxf(local_maximum,head_scores[token]);
    const float reduced_maximum=block_reduce_max(local_maximum);
    __shared__ float maximum;
    if(threadIdx.x==0)maximum=reduced_maximum;
    __syncthreads();
    float local_denominator=0.0f;
    for(int token=threadIdx.x;token<tokens;token+=blockDim.x){
        const float weight=expf(head_scores[token]-maximum);
        head_scores[token]=weight;
        local_denominator+=weight;
    }
    const float reduced_denominator=block_reduce_sum(local_denominator);
    __shared__ float inverse_denominator;
    if(threadIdx.x==0)inverse_denominator=1.0f/reduced_denominator;
    __syncthreads();
    for(int token=threadIdx.x;token<tokens;token+=blockDim.x)
        head_scores[token]*=inverse_denominator;
    __syncthreads();
    for(int d=threadIdx.x;d<head_dim;d+=blockDim.x){
        float result=0.0f;
        for(int token=0;token<tokens;++token)
            result+=head_scores[token]*
                kv_ld(values,(long long)(kv_head*capacity+slots[token])*head_dim+d);
        output[head*head_dim+d]=result;
    }
}
#define KV_VALUES_INDEXED(name, T) \
extern "C" __global__ void name(float* scores, const T* values, const int* slots, \
    float* output, const int heads, const int kv_heads, const int head_dim, \
    const int tokens, const int capacity) { \
    kv_values_indexed_impl<T>(scores, values, slots, output, heads, kv_heads, head_dim, tokens, capacity); \
}
KV_VALUES_INDEXED(kv_attention_values_indexed, float)
KV_VALUES_INDEXED(kv_attention_values_f16_indexed, __half)
KV_VALUES_INDEXED(kv_attention_values_bf16_indexed, __nv_bfloat16)
#undef KV_VALUES_INDEXED
extern "C" __global__ void kv_attention_values_q8_indexed(
    float* scores, const unsigned char* values, const int* slots, float* output,
    const int heads, const int kv_heads, const int head_dim,
    const int tokens, const int capacity
) {
    const int head=blockIdx.x;
    if(head>=heads)return;
    const int kv_head=head/(heads/kv_heads), blocks=head_dim/32;
    float* head_scores=scores+head*tokens;
    float local_maximum=-3.402823466e+38F;
    for(int token=threadIdx.x;token<tokens;token+=blockDim.x)local_maximum=fmaxf(local_maximum,head_scores[token]);
    const float reduced_maximum=block_reduce_max(local_maximum);
    __shared__ float maximum;
    if(threadIdx.x==0)maximum=reduced_maximum;
    __syncthreads();
    float local_denominator=0.0f;
    for(int token=threadIdx.x;token<tokens;token+=blockDim.x){
        const float weight=expf(head_scores[token]-maximum);
        head_scores[token]=weight;
        local_denominator+=weight;
    }
    const float reduced_denominator=block_reduce_sum(local_denominator);
    __shared__ float inverse_denominator;
    if(threadIdx.x==0)inverse_denominator=1.0f/reduced_denominator;
    __syncthreads();
    for(int token=threadIdx.x;token<tokens;token+=blockDim.x)
        head_scores[token]*=inverse_denominator;
    __syncthreads();
    for(int d=threadIdx.x;d<head_dim;d+=blockDim.x){
        float result=0.0f;
        for(int token=0;token<tokens;++token){
            const unsigned char* vrow=values+((long long)kv_head*capacity+slots[token])*blocks*34;
            result+=head_scores[token]*kv_ld_q8(vrow,d);
        }
        output[head*head_dim+d]=result;
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// ---------------------------------------------------------------------------
// Batched QSA for a prompt chunk (the rows path). The per-token kernels above
// remain the decode path and the reference. Each kernel here reproduces their
// arithmetic per output, in the same order, so block keys, block scores and
// the selection come out bit-identical to the per-row loop; only the sparse
// attention (an online softmax over 32-slot tiles) sums in another order.
//
// Block keys for every block that COMPLETES inside [base, base + rows): one
// thread block per such block, blockDim >= key_len. A block straddling the
// chunk start reads its older raw keys from the ring the previous chunk left;
// qsa_ring_rows refills the ring afterwards, as a separate launch, because a
// straddling block reads ring rows the new tail may overwrite.
extern "C" __global__
void qsa_key_store_rows(
    const float* raw_keys, const float* ring, float* block_keys,
    const float* norm_weights, const int base, const int rows,
    const int ratio, const int key_len, const int rotary_dim,
    const float theta, const float epsilon
) {
    const int block = base / ratio + (int)blockIdx.x;
    if (block >= (base + rows) / ratio) return;
    const int lane = threadIdx.x;
    float pooled = 0.0f;
    if (lane < key_len) {
        for (int r = 0; r < ratio; ++r) {
            const int position = block * ratio + r;
            const float* source = position >= base
                ? raw_keys + (long long)(position - base) * key_len
                : ring + r * key_len;
            pooled += source[lane];
        }
        pooled /= (float)ratio;
    }
    float square = block_reduce_sum(pooled * pooled);
    __shared__ float inverse_rms;
    if (threadIdx.x == 0) inverse_rms = rsqrtf(square / (float)key_len + epsilon);
    __syncthreads();
    float* out = block_keys + (long long)block * key_len;
    const float normed = pooled * inverse_rms *
        (lane < key_len ? norm_weights[lane] : 0.0f);
    if (lane < key_len) out[lane] = normed;
    __syncthreads();
    float value = normed;
    if (lane < rotary_dim) {
        const int half = rotary_dim / 2;
        const int pair = lane < half ? lane : lane - half;
        const float other = out[lane < half ? lane + half : lane - half];
        const float angle = (float)(block * ratio)
            / powf(theta, 2.0f * (float)pair / (float)rotary_dim);
        value = lane < half
            ? value * cosf(angle) - other * sinf(angle)
            : value * cosf(angle) + other * sinf(angle);
    }
    __syncthreads();
    if (lane < key_len) out[lane] = value;
}

// The ring after the chunk: raw keys of the positions in its trailing
// incomplete block. One thread block.
extern "C" __global__
void qsa_ring_rows(
    const float* raw_keys, float* ring, const int base, const int rows,
    const int ratio, const int key_len
) {
    const int end = base + rows;
    int start = end / ratio * ratio;
    if (start < base) start = base;
    for (int i = threadIdx.x; i < (end - start) * key_len; i += blockDim.x) {
        const int position = start + i / key_len, lane = i % key_len;
        ring[(position % ratio) * key_len + lane] =
            raw_keys[(long long)(position - base) * key_len + lane];
    }
}

// qwen_attention_key for every row of the chunk: grid (heads, rows), row r
// at position base + r. Same arithmetic, row-strided.
extern "C" __global__
void qsa_query_rows(
    const float* projected, const float* norm_weights, float* queries,
    const int heads, const int head_dim, const int rotary_dim,
    const int base, const float theta, const float epsilon
) {
    const int head = blockIdx.x, row = blockIdx.y;
    if (head >= heads) return;
    const int position = base + row;
    const long long offset = ((long long)row * heads + head) * head_dim;
    const float* source = projected + offset;
    float square = 0.0f;
    for (int index = threadIdx.x; index < head_dim; index += blockDim.x)
        square += source[index] * source[index];
    square = block_reduce_sum(square);
    __shared__ float inverse_rms;
    if (threadIdx.x == 0) inverse_rms = rsqrtf(square / (float)head_dim + epsilon);
    __syncthreads();
    for (int index = threadIdx.x; index < head_dim; index += blockDim.x) {
        float value = source[index] * inverse_rms * norm_weights[index];
        if (index < rotary_dim) {
            const int half = rotary_dim / 2;
            const int pair = index < half ? index : index - half;
            const float other = source[index < half ? index + half : index - half]
                * inverse_rms * norm_weights[index < half ? index + half : index - half];
            const float angle = (float)position
                / powf(theta, 2.0f * (float)pair / (float)rotary_dim);
            value = index < half
                ? value * cosf(angle) - other * sinf(angle)
                : value * cosf(angle) + other * sinf(angle);
        }
        queries[offset + index] = value;
    }
}

// Block scores for a batch of rows: scores[r][b] for every block b complete
// at row r's position. Grid (ceil(blocks / 32), ceil(rows / 32)), 256
// threads; a thread scores one block for four rows. Per score this is
// qsa_block_scores' loop exactly -- heads in order, each a serial dot over
// d -- read four lanes of d at a time. key_len <= 128, a multiple of 4.
extern "C" __global__
void qsa_block_scores_rows(
    const float* queries, const float* block_keys, float* scores,
    const int score_stride, const int base, const int rows, const int ratio,
    const int heads, const int key_len
) {
    // Key rows 132 floats apart: a quarter-warp's 16-byte reads of eight
    // different keys land on disjoint banks.
    __shared__ float4 key_tile[32 * 33];
    __shared__ float4 query_tile[32 * 32];
    const int lane = threadIdx.x & 31, group = threadIdx.x >> 5;
    const int block0 = blockIdx.x * 32, row0 = blockIdx.y * 32;
    const int blocks = (base + rows) / ratio;
    const int quads = key_len >> 2;
    for (int i = threadIdx.x; i < 32 * quads; i += blockDim.x) {
        const int b = i / quads, d = i % quads;
        key_tile[b * 33 + d] = block0 + b < blocks
            ? ((const float4*)(block_keys + (long long)(block0 + b) * key_len))[d]
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int head = 0; head < heads; ++head) {
        __syncthreads();
        for (int i = threadIdx.x; i < 32 * quads; i += blockDim.x) {
            const int r = i / quads, d = i % quads;
            query_tile[r * 32 + d] = row0 + r < rows
                ? ((const float4*)(queries + ((long long)(row0 + r) * heads + head) * key_len))[d]
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();
        const float4* key = key_tile + lane * 33;
        const float4* q0 = query_tile + (group * 4 + 0) * 32;
        const float4* q1 = query_tile + (group * 4 + 1) * 32;
        const float4* q2 = query_tile + (group * 4 + 2) * 32;
        const float4* q3 = query_tile + (group * 4 + 3) * 32;
        float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
        // A warp whose four rows are all past the batch has nothing to score
        // (a short batch leaves its last row group partly empty).
        const int live_quads = row0 + group * 4 < rows ? quads : 0;
        for (int d = 0; d < live_quads; ++d) {
            const float4 k = key[d];
            const float4 a0 = q0[d], a1 = q1[d], a2 = q2[d], a3 = q3[d];
            dot0 += a0.x * k.x; dot0 += a0.y * k.y; dot0 += a0.z * k.z; dot0 += a0.w * k.w;
            dot1 += a1.x * k.x; dot1 += a1.y * k.y; dot1 += a1.z * k.z; dot1 += a1.w * k.w;
            dot2 += a2.x * k.x; dot2 += a2.y * k.y; dot2 += a2.z * k.z; dot2 += a2.w * k.w;
            dot3 += a3.x * k.x; dot3 += a3.y * k.y; dot3 += a3.z * k.z; dot3 += a3.w * k.w;
        }
        total[0] += fmaxf(dot0, 0.0f);
        total[1] += fmaxf(dot1, 0.0f);
        total[2] += fmaxf(dot2, 0.0f);
        total[3] += fmaxf(dot3, 0.0f);
    }
    const int block = block0 + lane;
    for (int i = 0; i < 4; ++i) {
        const int row = row0 + group * 4 + i;
        if (row < rows && block < (base + row + 1) / ratio)
            scores[(long long)row * score_stride + block] =
                total[i] * rsqrtf((float)key_len);
    }
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Block scores for one row, the decode token's: grid ceil(blocks / 32), 128
// threads. Warp w scores head w (then w + 4, ...) for 32 blocks, lane =
// block, and the first warp adds the heads up in order -- qsa_block_scores'
// arithmetic exactly, with the key rows read as one coalesced tile.
// qsa_block_scores_rows for a single row left seven of its eight warps idle
// and the eighth on three empty rows. heads <= 8; key_len <= 128, a multiple
// of 4.
extern "C" __global__
void qsa_block_scores_one(
    const float* query, const float* block_keys, float* scores,
    const int blocks, const int heads, const int key_len
) {
    // Key rows 132 floats apart, as in qsa_block_scores_rows.
    __shared__ float4 key_tile[32 * 33];
    __shared__ float4 query_tile[8 * 32];
    __shared__ float head_scores[8 * 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int block0 = blockIdx.x * 32;
    const int quads = key_len >> 2;
    for (int i = threadIdx.x; i < 32 * quads; i += blockDim.x) {
        const int b = i / quads, d = i % quads;
        key_tile[b * 33 + d] = block0 + b < blocks
            ? ((const float4*)(block_keys + (long long)(block0 + b) * key_len))[d]
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (int i = threadIdx.x; i < heads * quads; i += blockDim.x)
        query_tile[(i / quads) * 32 + i % quads] =
            ((const float4*)(query + (i / quads) * key_len))[i % quads];
    __syncthreads();
    const float4* key = key_tile + lane * 33;
    for (int head = warp; head < heads; head += warps) {
        const float4* q = query_tile + head * 32;
        float dot = 0.0f;
        for (int d = 0; d < quads; ++d) {
            const float4 k = key[d], a = q[d];
            dot += a.x * k.x; dot += a.y * k.y; dot += a.z * k.z; dot += a.w * k.w;
        }
        head_scores[head * 32 + lane] = fmaxf(dot, 0.0f);
    }
    __syncthreads();
    if (warp == 0 && block0 + lane < blocks) {
        float total = 0.0f;
        for (int head = 0; head < heads; ++head) total += head_scores[head * 32 + lane];
        scores[block0 + lane] = total * rsqrtf((float)key_len);
    }
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Ascending unsigned order for a block score, as qwen_qsa_select ranks it:
// non-finite sinks to -FLT_MAX and -0 is +0 (the host compares floats, so
// the two tie and the lower block wins).
__device__ __forceinline__ unsigned int qsa_order_key(float score) {
    if (!(score == score) || score > 3.402823466e+38F || score < -3.402823466e+38F)
        score = -3.402823466e+38F;
    if (score == 0.0f) score = 0.0f;
    const unsigned int bits = __float_as_uint(score);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Exclusive prefix sum over the thread block (a multiple of 32 threads, at
// most 1024); `total` gets the block's sum. Uses `buffer` (32 ints).
__device__ __forceinline__ int qsa_block_exclusive(int value, int* total, int* buffer) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inclusive = value;
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane >= offset) inclusive += other;
    }
    if (lane == 31) buffer[warp] = inclusive;
    __syncthreads();
    int before = 0, sum = 0;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) {
        if (w < warp) before += buffer[w];
        sum += buffer[w];
    }
    __syncthreads();
    *total = sum;
    return before + inclusive - value;
}

// qwen_qsa_select on the device, one thread block per row of the batch: the
// top budget_blocks blocks by (score descending, block ascending), written as
// their positions ascending, then the incomplete tail. A row whose complete
// blocks fit the budget is not selecting and gets every position 0..p, which
// is the dense prefix the per-row loop attends. counts[r] = list length.
// Radix select over the order key, 8 bits a pass; then one ordered pass marks
// everything above the threshold plus the lowest-indexed ties it still needs.
extern "C" __global__
void qsa_select_rows(
    const float* scores, const int score_stride, int* slots,
    const int slot_stride, int* counts, const int base, const int ratio,
    const int budget_blocks
) {
    __shared__ int histogram[256];
    __shared__ int buffer[32];
    __shared__ unsigned int chosen_prefix;
    __shared__ int chosen_remaining;
    __shared__ int chosen_whole;
    const int row = blockIdx.x;
    const int visible = base + row + 1, complete = visible / ratio;
    int* out = slots + (long long)row * slot_stride;
    if (complete <= budget_blocks) {
        for (int t = threadIdx.x; t < visible; t += blockDim.x) out[t] = t;
        if (threadIdx.x == 0) counts[row] = visible;
        return;
    }
    const float* row_scores = scores + (long long)row * score_stride;
    unsigned int prefix = 0u, mask = 0u;
    int remaining = budget_blocks;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) histogram[i] = 0;
        __syncthreads();
        // Eight loads in flight before their atomics: one at a time, each
        // thread waited out ~20 L2 round trips a pass.
        for (int start = threadIdx.x; start < complete; start += 8 * blockDim.x) {
            float value[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int b = start + u * (int)blockDim.x;
                value[u] = b < complete ? row_scores[b] : 0.0f;
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const unsigned int key = qsa_order_key(value[u]);
                if (start + u * (int)blockDim.x < complete && (key & mask) == prefix)
                    atomicAdd(&histogram[(key >> shift) & 255u], 1);
            }
        }
        __syncthreads();
        // The digit is the highest one whose suffix count (it and every digit
        // above) reaches `remaining`; `left` is what that bin still has to
        // supply. Every pass's candidates hold at least `remaining`, so digit
        // 0 qualifies when nothing above does.
        if (blockDim.x >= 256) {
            // In parallel: thread t takes digit 255 - t, and the scan gives
            // it the count of every digit above its own.
            const int count = threadIdx.x < 256 ? histogram[255 - threadIdx.x] : 0;
            int total = 0;
            const int above = qsa_block_exclusive(count, &total, buffer);
            if (threadIdx.x < 256 && above < remaining && above + count >= remaining) {
                chosen_prefix = prefix | ((unsigned int)(255 - threadIdx.x) << shift);
                chosen_remaining = remaining - above;
                chosen_whole = count == remaining - above;
            }
        } else if (threadIdx.x == 0) {
            int digit = 255, left = remaining;
            for (; digit > 0; --digit) {
                if (histogram[digit] >= left) break;
                left -= histogram[digit];
            }
            chosen_prefix = prefix | ((unsigned int)digit << shift);
            chosen_remaining = left;
            chosen_whole = histogram[digit] == left;
        }
        __syncthreads();
        prefix = chosen_prefix;
        remaining = chosen_remaining;
        mask |= 255u << shift;
        // The bin is needed whole: every key under the prefix is taken, so
        // the lower digits cannot change the selection.
        if (chosen_whole) break;
    }
    // Under `mask`, `prefix` is now the key of the budget_blocks-th best block
    // and `remaining` how many blocks equal to it are still needed. A thread
    // takes eight consecutive blocks of a chunk, so the chunk needs one block
    // scan, which carries both counts: above the threshold in the low half,
    // ties in the high one (a chunk is at most 8192 blocks).
    const int span = 8 * (int)blockDim.x;
    int taken = 0, ties_seen = 0;
    for (int chunk = 0; chunk < complete; chunk += span) {
        const int first = chunk + 8 * (int)threadIdx.x;
        float value[8];
#pragma unroll
        for (int u = 0; u < 8; ++u)
            value[u] = first + u < complete ? row_scores[first + u] : 0.0f;
        int local = 0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const unsigned int key = qsa_order_key(value[u]) & mask;
            if (first + u < complete) local += key > prefix ? 1 : key == prefix ? 1 << 16 : 0;
        }
        int total = 0;
        const int before = qsa_block_exclusive(local, &total, buffer);
        // Ties go in lowest block first until `remaining` are taken.
        const int ties_taken = min(ties_seen, remaining);
        int above_rank = before & 0xffff, tie_rank = ties_seen + (before >> 16);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int b = first + u;
            const unsigned int key = qsa_order_key(value[u]) & mask;
            const int above = b < complete && key > prefix;
            const int tie = b < complete && key == prefix;
            if (above || (tie && tie_rank < remaining)) {
                const int index = taken + above_rank + min(tie_rank, remaining) - ties_taken;
                for (int j = 0; j < ratio; ++j) out[index * ratio + j] = b * ratio + j;
            }
            above_rank += above;
            tie_rank += tie;
        }
        taken += (total & 0xffff) + min(ties_seen + (total >> 16), remaining) - ties_taken;
        ties_seen += total >> 16;
    }
    const int tail = complete * ratio;
    for (int t = tail + (int)threadIdx.x; t < visible; t += blockDim.x)
        out[budget_blocks * ratio + (t - tail)] = t;
    if (threadIdx.x == 0) counts[row] = budget_blocks * ratio + (visible - tail);
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Sparse attention for a batch of rows over their QSA slot lists: q8_0 cache,
// 256-dim heads, one thread block per (row, kv head) and one warp per query
// head of the group (heads / kv_heads <= 8, blockDim 256). Each 32-slot K and
// V tile is widened to f32 in shared memory once for the whole group; every
// warp keeps its own online softmax, and the epilogue applies Qwen's sigmoid
// output gate (qwen_attention_gate's formula). Rows are batch-relative in
// queries, gates, output, slot lists and counts.
//
// Widening: thread i takes slot i / 8 and q8 block i % 8 -- one 34-byte block,
// read as seventeen 2-byte words (blocks are only 2-aligned). Element d of
// slot t sits at t * 265 + (d / 32) * 33 + d % 32: the writes, the score
// pass (lane = slot) and the value pass (lane = d % 32) are all free of bank
// conflicts.
__device__ __forceinline__ void qsa_widen_q8_tile(
    float* tile, const unsigned char* cache, const int* slots, const int n,
    const int kv_head, const int capacity
) {
    const int t = threadIdx.x >> 3, b = threadIdx.x & 7;
    float* out = tile + t * 265 + b * 33;
    if (t < n) {
        const unsigned short* words = (const unsigned short*)(cache
            + ((long long)kv_head * capacity + slots[t]) * (8 * 34) + b * 34);
        unsigned short raw[17];
        for (int w = 0; w < 17; ++w) raw[w] = words[w];
        const float scale = __half2float(__ushort_as_half(raw[0]));
        for (int w = 1; w < 17; ++w) {
            out[2 * w - 2] = scale * (float)(signed char)(raw[w] & 0xffu);
            out[2 * w - 1] = scale * (float)(signed char)(raw[w] >> 8);
        }
    } else {
        for (int j = 0; j < 32; ++j) out[j] = 0.0f;
    }
}

extern "C" __global__
void qsa_attention_rows_q8_256(
    const float* queries, const float* gates, const unsigned char* keys,
    const unsigned char* values, const int* slots, const int slot_stride,
    const int* counts, float* output, const int heads, const int kv_heads,
    const int capacity, const float scale
) {
    __shared__ float tile[32 * 265];
    __shared__ float query_tile[8 * 256];
    const int row = blockIdx.x, kv_head = blockIdx.y;
    const int group = heads / kv_heads;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool active = warp < group;
    const int head = kv_head * group + warp;
    const int count = counts[row];
    const int* row_slots = slots + (long long)row * slot_stride;
    const long long row_base = (long long)row * heads * 256;
    for (int i = threadIdx.x; i < group * 256; i += blockDim.x)
        query_tile[i] = queries[row_base + (long long)kv_head * group * 256 + i];
    float accumulator[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float maximum = -3.402823466e+38F, denominator = 0.0f;
    for (int first = 0; first < count; first += 32) {
        const int n = count - first < 32 ? count - first : 32;
        __syncthreads();
        qsa_widen_q8_tile(tile, keys, row_slots + first, n, kv_head, capacity);
        __syncthreads();
        float score = -3.402823466e+38F;
        if (active && lane < n) {
            const float* q = query_tile + warp * 256;
            const float* k = tile + lane * 265;
            float dot = 0.0f;
            for (int b = 0; b < 8; ++b)
                for (int j = 0; j < 32; ++j) dot += q[b * 32 + j] * k[b * 33 + j];
            score = dot * scale;
        }
        float tile_maximum = score;
        for (int offset = 16; offset > 0; offset >>= 1)
            tile_maximum = fmaxf(tile_maximum, __shfl_xor_sync(0xffffffffu, tile_maximum, offset));
        const float next = fmaxf(maximum, tile_maximum);
        const float weight = active && lane < n ? expf(score - next) : 0.0f;
        const float correction = expf(maximum - next);
        float weight_sum = weight;
        for (int offset = 16; offset > 0; offset >>= 1)
            weight_sum += __shfl_xor_sync(0xffffffffu, weight_sum, offset);
        denominator = denominator * correction + weight_sum;
        for (int j = 0; j < 8; ++j) accumulator[j] *= correction;
        maximum = next;
        __syncthreads();
        qsa_widen_q8_tile(tile, values, row_slots + first, n, kv_head, capacity);
        __syncthreads();
        for (int t = 0; t < n; ++t) {
            const float p = __shfl_sync(0xffffffffu, weight, t);
            const float* v = tile + t * 265 + lane;
            for (int j = 0; j < 8; ++j) accumulator[j] += p * v[j * 33];
        }
    }
    if (!active) return;
    for (int j = 0; j < 8; ++j) {
        const long long index = row_base + (long long)head * 256 + j * 32 + lane;
        output[index] = accumulator[j] / denominator
            / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gates[index]))));
    }
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// ---------------------------------------------------------------------------
// K2-Horizon MoVA value experts.
//
// The value projection of a MoVA block is a routed mixture: each selected
// expert is a whole hidden x kv_size matrix, its projection goes through SiLU
// and the results are summed under the router's weights. Unlike the SwiGLU
// experts there is no second matrix and no down projection, and the
// activation sits on the *reduced* dot product, so a fused kernel does one
// block per output channel and walks the selected experts inside it: dot,
// reduce, SiLU, weight, accumulate. Output is accumulated (+=) so a host
// partial for the experts that missed the cache can be folded in beside it.
//
// One instantiation per weight type the K-quant family ships; the decoder
// macro is the same q*k_value() the grouped SwiGLU kernels use.
#define FLYWEIGHT_VALUE_EXPERTS(prefix, decode)                                 \
extern "C" __global__                                                          \
void prefix##_value_experts(                                                   \
    const unsigned long long* ptrs,                                            \
    const float* weights,                                                      \
    const float* vector,                                                       \
    float* output,                                                             \
    const int input_size,                                                      \
    const int output_size,                                                     \
    const int experts                                                          \
) {                                                                            \
    const int row = blockIdx.x;                                                \
    if (row >= output_size) return;                                            \
    float accumulated = 0.0f;                                                  \
    for (int expert = 0; expert < experts; ++expert) {                         \
        const unsigned char* packed = (const unsigned char*)ptrs[expert];      \
        float partial = 0.0f;                                                  \
        for (int input = threadIdx.x; input < input_size; input += blockDim.x) \
            partial += decode(packed, row * input_size + input) * vector[input]; \
        partial = block_reduce_sum(partial);                                   \
        if (threadIdx.x == 0)                                                  \
            accumulated += weights[expert] * (partial /                        \
                (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, partial)))));         \
        /* block_reduce_sum leaves its warp sums live for thread 0; the next */ \
        /* expert's reduction must not overwrite them first. */                \
        __syncthreads();                                                       \
    }                                                                          \
    if (threadIdx.x == 0) output[row] += accumulated;                          \
}                                                                              \
extern "C" __global__                                                          \
void prefix##_value_experts_rows(                                              \
    const unsigned long long* ptrs,                                            \
    const float* weights,                                                      \
    const int* counts,                                                         \
    const float* vectors,                                                      \
    float* output,                                                             \
    const int input_size,                                                      \
    const int output_size,                                                     \
    const int top_k,                                                           \
    const int rows                                                             \
) {                                                                            \
    const int row = blockIdx.x;                                                \
    const int token = blockIdx.y;                                              \
    if (row >= output_size || token >= rows) return;                           \
    const float* vector = vectors + (long long)token * input_size;             \
    const int base = token * top_k;                                            \
    const int count = counts[token];                                           \
    float accumulated = 0.0f;                                                  \
    for (int rank = 0; rank < count; ++rank) {                                 \
        const int route = base + rank;                                         \
        const unsigned char* packed = (const unsigned char*)ptrs[route];       \
        float partial = 0.0f;                                                  \
        for (int input = threadIdx.x; input < input_size; input += blockDim.x) \
            partial += decode(packed, row * input_size + input) * vector[input]; \
        partial = block_reduce_sum(partial);                                   \
        if (threadIdx.x == 0)                                                  \
            accumulated += weights[route] * (partial /                         \
                (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, partial)))));         \
        __syncthreads();                                                       \
    }                                                                          \
    if (threadIdx.x == 0)                                                      \
        output[(long long)token * output_size + row] += accumulated;           \
}

__device__ __forceinline__ float q8_0_value_at(
    const unsigned char* packed, int absolute
) {
    const int block = absolute >> 5;
    const int within = absolute & 31;
    const float scale = __half2float(*((const __half*)(packed + block * 34)));
    const signed char quant = *((const signed char*)(packed + block * 34 + 2 + within));
    return (float)quant * scale;
}

FLYWEIGHT_VALUE_EXPERTS(q4k, q4k_value)
FLYWEIGHT_VALUE_EXPERTS(q5k, q5k_value)
FLYWEIGHT_VALUE_EXPERTS(q6k, q6k_value)
FLYWEIGHT_VALUE_EXPERTS(q8, q8_0_value_at)
#undef FLYWEIGHT_VALUE_EXPERTS
)FLYWEIGHT_CUDA";
}
