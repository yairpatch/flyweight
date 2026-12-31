#pragma once

// Device kernels of the Mistral 5 ("NemoChonk") runtime. Compiled after the
// Qwen corpus, whose matmul and quantization kernels the runtime also launches,
// and -- like every corpus header -- a second time as host C++ for the CPU
// backend, which is how tests/test_v2_mistral5_device.py checks them without a
// GPU. The math each one implements is in flyweight_v2_mistral5.hpp.
//
// Conventions: tensors are [rows][features], `rows` being the tokens of the
// chunk; one launch covers a chunk whenever tokens do not depend on each other.

namespace flyweight::v2 {

inline constexpr char mistral5_cuda_source[] = R"FLYWEIGHT_CUDA(
// The sum of one value per thread, returned to every thread of the block.
__device__ __forceinline__ float mistral5_block_sum(float value) {
    __shared__ float mistral5_sums[32];
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_down_sync(0xffffffff, value, offset);
    if ((threadIdx.x & 31) == 0) mistral5_sums[threadIdx.x >> 5] = value;
    __syncthreads();
    const int warps = (int)((blockDim.x + 31) >> 5);
    float total = 0.0f;
    for (int warp = 0; warp < warps; ++warp) total += mistral5_sums[warp];
    // Nobody may start the next reduction while a thread still reads this one.
    __syncthreads();
    return total;
}

__device__ __forceinline__ float mistral5_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float mistral5_relu2(float x, float clamp) {
    if (x <= 0.0f) return 0.0f;
    const float y = clamp > 0.0f ? clamp * tanhf(x / clamp) : x;
    return y * y;
}

// Every residual lane starts as the token embedding. Grid (hidden, rows).
extern "C" __global__
void mistral5_lane_init(const float* embedding, float* lanes, int hidden, int lane_count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const long long row = blockIdx.y;
    const float value = embedding[row * hidden + i];
    float* out = lanes + row * hidden * lane_count + i;
    for (int k = 0; k < lane_count; ++k) out[(long long)k * hidden] = value;
}

// A connection's read and the RMS norm behind it. One block per row.
// Every load is issued before the first store (the compiler cannot tell the
// output from the lanes, so a store between them would order every later
// load behind it), and up to MISTRAL5_LANE_CACHE values per thread stay in
// registers for the scaling pass. The sum runs in the same order either way.
#define MISTRAL5_LANE_CACHE 16
extern "C" __global__
void mistral5_lane_read(
    const float* lanes, const float* gains, const float* weight, float* output,
    int hidden, int lane_count, float epsilon
) {
    const long long row = blockIdx.x;
    const float* in = lanes + row * hidden * lane_count;
    float* out = output + row * hidden;
    float gain[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) gain[k] = k < lane_count ? gains[k] : 0.0f;
    float value[MISTRAL5_LANE_CACHE];
    float square = 0.0f;
    #pragma unroll
    for (int c = 0; c < MISTRAL5_LANE_CACHE; ++c) {
        const int i = threadIdx.x + c * blockDim.x;
        value[c] = 0.0f;
        if (i < hidden) {
            float v = gain[0] * in[i];
            if (lane_count <= 4) {
                #pragma unroll
                for (int k = 1; k < 4; ++k)
                    if (k < lane_count) v += gain[k] * in[(long long)k * hidden + i];
            } else {
                for (int k = 1; k < lane_count; ++k) v += gains[k] * in[(long long)k * hidden + i];
            }
            value[c] = v;
            square += v * v;
        }
    }
    // Past the cache: the old two-pass form.
    for (int i = threadIdx.x + MISTRAL5_LANE_CACHE * blockDim.x; i < hidden; i += blockDim.x) {
        float v = gains[0] * in[i];
        for (int k = 1; k < lane_count; ++k) v += gains[k] * in[(long long)k * hidden + i];
        out[i] = v;
        square += v * v;
    }
    const float scale = rsqrtf(mistral5_block_sum(square) / (float)hidden + epsilon);
    #pragma unroll
    for (int c = 0; c < MISTRAL5_LANE_CACHE; ++c) {
        const int i = threadIdx.x + c * blockDim.x;
        if (i < hidden) out[i] = value[c] * (scale * weight[i]);
    }
    for (int i = threadIdx.x + MISTRAL5_LANE_CACHE * blockDim.x; i < hidden; i += blockDim.x)
        out[i] *= scale * weight[i];
}

// lane_k = keep[k] * lane_k + add[k] * (update + second). Grid (hidden, rows).
// All loads go before the first store (see mistral5_lane_read).
extern "C" __global__
void mistral5_lane_write(
    float* lanes, const float* keep, const float* add, const float* update,
    const float* second, int hidden, int lane_count
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const long long row = blockIdx.y;
    float value = update[row * hidden + i];
    if (second) value += second[row * hidden + i];
    float* lane = lanes + row * hidden * lane_count + i;
    if (lane_count <= 4) {
        float old[4], k_keep[4], k_add[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            if (k < lane_count) {
                old[k] = lane[(long long)k * hidden];
                k_keep[k] = keep[k];
                k_add[k] = add[k];
            }
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            if (k < lane_count) lane[(long long)k * hidden] = k_keep[k] * old[k] + k_add[k] * value;
        return;
    }
    for (int k = 0; k < lane_count; ++k) {
        float* at = lane + (long long)k * hidden;
        *at = keep[k] * *at + add[k] * value;
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
extern "C" __global__
void mistral5_activate(float* values, int count, float clamp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) values[i] = mistral5_relu2(values[i], clamp);
}

// LayerNorm of rows `stride` apart. One block per row.
extern "C" __global__
void mistral5_layer_norm(
    const float* input, const float* weight, const float* bias, float* output,
    int size, int stride, float epsilon
) {
    const long long row = blockIdx.x;
    const float* in = input + row * stride;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) sum += in[i];
    const float mean = mistral5_block_sum(sum) / (float)size;
    float square = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x)
        square += (in[i] - mean) * (in[i] - mean);
    const float scale = rsqrtf(mistral5_block_sum(square) / (float)size + epsilon);
    for (int i = threadIdx.x; i < size; i += blockDim.x)
        output[row * size + i] = (in[i] - mean) * scale * weight[i] + bias[i];
}

// One channel of row t through its causal convolution and the SiLU behind it.
// `history` holds the conv-1 raw rows before the chunk, oldest first.
__device__ __forceinline__ float mistral5_delta_conv(
    const float* raw, const float* history, const float* taps,
    int stride, int channels, int conv, int t, int channel
) {
    float mixed = 0.0f;
    for (int j = 0; j < conv; ++j) {
        const int from = t - (conv - 1) + j;
        const float x = from >= 0
            ? raw[(long long)from * stride + channel]
            : history[(long long)(conv - 1 + from) * channels + channel];
        mixed += taps[(long long)channel * conv + j] * x;
    }
    return mixed * mistral5_sigmoid(mixed);
}

// A chunk's queries, keys and values through their causal convolutions and the
// SiLU behind them. Nothing here depends on the recurrent state, so it runs for
// every token at once. Grid (channels / 256, rows).
extern "C" __global__
void mistral5_delta_convolve(
    const float* raw, const float* history, const float* taps, float* output,
    int stride, int channels, int conv
) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (channel >= channels) return;
    output[(long long)t * channels + channel] =
        mistral5_delta_conv(raw, history, taps, stride, channels, conv, t, channel);
}

// The gated delta product over a chunk: decay, `updates` successive corrections
// of the head's [key][value] state, the query's read of it, the SiLU gate and
// the per-head norm.
//
// One block of 256 threads per head. A warp owns 8 value columns of the state,
// four threads to a column with every fourth key each. That leaves a thread 32
// cells, few enough to stay in registers for the whole chunk (hence the fully
// unrolled loops), and a sum over the keys is two shuffles. Tokens are
// sequential by nature, so what counts is how long one takes: the passes over
// the state are fused, each update writing the cells while the next prediction
// is being summed from them, and a token's inputs are read into registers while
// the token before it is still updating the state.
//
// `raw` rows hold q | k | v | gate | beta | decay, `mixed` rows the convolved
// q | k | v. `history` carries the last conv-1 raw q | k | v rows between
// chunks, oldest first.
extern "C" __global__
void mistral5_delta_chunk(
    const float* raw, const float* mixed, float* history, float* state,
    const float* rates, const float* gain, float* output,
    int rows, int stride, int heads, int key_dim, int value_dim, int updates,
    int update_major, int conv, float lower_bound, float epsilon,
    float* kept_state, float* kept_history
) {
    // `kept_state` and `kept_history`, unless null, receive what a chunk of
    // the first row alone would have left, for taking the others back.
    __shared__ float vectors[5 * 128];   // the updates' keys, then the query
    __shared__ float squares[8][5];
    __shared__ float outputs[8];
    const int head = blockIdx.x;
    const int thread = threadIdx.x;
    const int lane = thread & 31, warp = thread >> 5;
    const int column = warp * 8 + (lane >> 2);
    const bool active = column < value_dim, first = (lane & 3) == 0;
    const int part = lane & 3, key_steps = key_dim / 4, steps = active ? key_steps : 0;
    const int query_size = heads * key_dim;
    const int key_size = query_size * updates;
    const int value_size = heads * value_dim * updates;
    const int history_stride = query_size + key_size + value_size;
    const int query_at = head * key_dim;
    // See DeltaShape::update_major.
    const int entry = update_major ? head : head * updates;
    const int entry_step = update_major ? heads : 1;
    const int key_at = query_size + entry * key_dim, key_step = entry_step * key_dim;
    const int value_at = query_size + key_size + entry * value_dim;
    const int value_step = entry_step * value_dim;
    const int gate_at = history_stride + head * value_dim;
    const int beta_at = history_stride + heads * value_dim + entry;
    const int decay_at = history_stride + heads * value_dim + heads * updates + head;
    const int vector_count = (updates + 1) * key_dim;
    const float query_scale = rsqrtf((float)key_dim);

    float* own_state = state + (long long)head * key_dim * value_dim;
    float cells[32], key[32];
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        cells[k] = k < steps ? own_state[(k * 4 + part) * value_dim + column] : 0.0f;
        key[k] = 0.0f;
    }

    // Over the four threads of a column.
    #define MISTRAL5_COLUMN_SUM(value)                          \
        value += __shfl_xor_sync(0xffffffff, value, 1);         \
        value += __shfl_xor_sync(0xffffffff, value, 2);

    // A token's inputs, read ahead: this thread's share of the keys and the
    // query (at most 5 x 128 values over 256 threads), its column's targets,
    // the gate, the betas and the decay's argument.
    float ahead_vectors[3], ahead_targets[4], ahead_betas[4], ahead_gate = 0.0f, ahead_z = 0.0f;
    #define MISTRAL5_READ_AHEAD(t)                                                          \
        {                                                                                   \
            const float* ahead_row = raw + (long long)(t) * stride;                         \
            const float* ahead_now = mixed + (long long)(t) * history_stride;               \
            _Pragma("unroll")                                                               \
            for (int j = 0; j < 3; ++j) {                                                   \
                const int at = thread + j * (int)blockDim.x;                                \
                const int vector = at / key_dim, i = at - vector * key_dim;                 \
                ahead_vectors[j] = at < vector_count                                        \
                    ? ahead_now[vector < updates ? key_at + vector * key_step + i           \
                                                 : query_at + i] : 0.0f;                    \
            }                                                                               \
            _Pragma("unroll")                                                               \
            for (int u = 0; u < 4; ++u) {                                                   \
                ahead_targets[u] = active && u < updates                                    \
                    ? ahead_now[value_at + u * value_step + column] : 0.0f;                 \
                ahead_betas[u] = u < updates ? ahead_row[beta_at + u * entry_step] : 0.0f;  \
            }                                                                               \
            ahead_gate = active ? ahead_row[gate_at + column] : 0.0f;                       \
            ahead_z = ahead_row[decay_at];                                                  \
        }
    if (rows > 0) MISTRAL5_READ_AHEAD(0)

    for (int t = 0; t < rows; ++t) {
        float square[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int at = thread + j * (int)blockDim.x;
            if (at >= vector_count) break;
            const int vector = at / key_dim, i = at - vector * key_dim;
            vectors[vector * 128 + i] = ahead_vectors[j];
            square[vector] += ahead_vectors[j] * ahead_vectors[j];
        }
        for (int v = 0; v <= updates; ++v) {
            for (int offset = 16; offset > 0; offset >>= 1)
                square[v] += __shfl_down_sync(0xffffffff, square[v], offset);
            if (lane == 0) squares[warp][v] = square[v];
        }
        float targets[4], betas[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            targets[u] = ahead_targets[u];
            betas[u] = ahead_betas[u];
        }
        const float gate = ahead_gate;
        const float z = ahead_z + rates[head * 2 + 1];
        if (t + 1 < rows) MISTRAL5_READ_AHEAD(t + 1)
        const float softplus = z > 20.0f ? z : log1pf(expf(z));
        float exponent = -rates[head * 2] * softplus;
        if (lower_bound < 0.0f) exponent = fmaxf(exponent, lower_bound);
        const float decay = expf(exponent);
        __syncthreads();

        for (int v = 0; v <= updates; ++v) {
            square[v] = 1e-6f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) square[v] += squares[w][v];
        }
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            if (k < key_steps) key[k] = vectors[k * 4 + part];
            cells[k] *= decay;
            sum += key[k] * cells[k];
        }
        MISTRAL5_COLUMN_SUM(sum)
        for (int u = 0; u < updates; ++u) {
            const float inverse = rsqrtf(square[u]);
            const float gap = mistral5_sigmoid(betas[u]) *
                              (targets[u] - sum * inverse) * inverse;
            const float* next = vectors + (u + 1) * 128 + part;
            sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                cells[k] += key[k] * gap;
                if (k < key_steps) key[k] = next[k * 4];
                sum += key[k] * cells[k];
            }
            MISTRAL5_COLUMN_SUM(sum)
        }
        if (kept_state && t == 0) {
            float* own_kept = kept_state + (long long)head * key_dim * value_dim;
            #pragma unroll
            for (int k = 0; k < 32; ++k)
                if (k < steps) own_kept[(k * 4 + part) * value_dim + column] = cells[k];
        }
        const float result =
            sum * rsqrtf(square[updates]) * query_scale * gate * mistral5_sigmoid(gate);
        float power = first ? result * result : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            power += __shfl_down_sync(0xffffffff, power, offset);
        if (lane == 0) outputs[warp] = power;
        __syncthreads();
        if (active && first) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) total += outputs[w];
            const int at = head * value_dim + column;
            output[(long long)t * heads * value_dim + at] =
                result * rsqrtf(total / (float)value_dim + epsilon) * gain[at];
        }
        // The next token overwrites `vectors` and `outputs`.
        __syncthreads();
    }
    #undef MISTRAL5_COLUMN_SUM
    #undef MISTRAL5_READ_AHEAD

    #pragma unroll
    for (int k = 0; k < 32; ++k)
        if (k < steps) own_state[(k * 4 + part) * value_dim + column] = cells[k];
    // This head's share of the last conv-1 rows. Ascending, because a chunk
    // shorter than the window shifts the old rows down in place.
    const int own = vector_count + updates * value_dim;
    for (int at = thread; at < own; at += blockDim.x) {
        const int key = at - key_dim, value = at - vector_count;
        const int channel = at < key_dim ? query_at + at
            : at < vector_count ? key_at + key / key_dim * key_step + key % key_dim
                                : value_at + value / value_dim * value_step + value % value_dim;
        if (kept_history)
            for (int j = 0; j < conv - 1; ++j)
                kept_history[(long long)j * history_stride + channel] = j == conv - 2
                    ? raw[channel] : history[(long long)(j + 1) * history_stride + channel];
        for (int j = 0; j < conv - 1; ++j) {
            const int from = rows - (conv - 1) + j;
            history[(long long)j * history_stride + channel] = from >= 0
                ? raw[(long long)from * stride + channel]
                : history[(long long)(conv - 1 + from) * history_stride + channel];
        }
    }
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// --- Attention of many queries on the tensor cores --------------------------
//
// One query row's heads that share a key head (at most 16, the MMA's rows)
// against its selected positions, 32 at a time: the scores Q K^T and the sum
// P V as f16 or bf16 MMAs with f32 sums, the softmax online between them, the
// way flash attention does it. The positions differ from row to row, so a
// block takes one row and gathers its keys and values into shared memory;
// grid.y splits a row's positions so that a batch of rows fills the device.
// With one split the block writes the row's output; with more it writes its
// unnormalized sum, maximum and total to `parts` [row][split][head] for
// mistral5_attention_merge. Grid (rows, splits x key heads), block 128.
#define MISTRAL5_MMA_KEYS 32
#define MISTRAL5_MMA_PITCH (256 + 8)                // halves per staged row
#define MISTRAL5_MMA_P_PITCH (MISTRAL5_MMA_KEYS + 8)
template <typename T, int HD>
__device__ __forceinline__ void mistral5_attention_mma_t(
    const float* raw, const unsigned char* keys, const unsigned char* values, const int* selected,
    float* output, float* parts, int key_stride, int value_stride, int stride, int heads,
    int kv_heads, int first, int top_k, int splits,
    T* q_s, T* k_s, T* v_s, T* p_s, float (*reduce_s)[16]
) {
    constexpr int TILES = HD / 32;                  // a warp's 8-wide output tiles
    const int row = blockIdx.x, split = blockIdx.y % splits, kv = blockIdx.y / splits;
    const int thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
    const int quad = lane >> 2, slot = lane & 3;
    const int per_kv = heads / kv_heads, head_base = kv * per_kv;
    const int count = min(first + row, top_k);
    const int tiles = (count + MISTRAL5_MMA_KEYS - 1) / MISTRAL5_MMA_KEYS;
    const int tile_begin = split * tiles / splits, tile_end = (split + 1) * tiles / splits;
    const float* query = raw + (long long)row * stride;
    for (int i = thread; i < 16 * HD / 2; i += blockDim.x) {
        const int h = (2 * i) / HD, d = (2 * i) % HD;
        const bool live = h < per_kv;
        const float a = live ? query[(head_base + h) * HD + d] : 0.0f;
        const float b = live ? query[(head_base + h) * HD + d + 1] : 0.0f;
        *(unsigned int*)(q_s + h * MISTRAL5_MMA_PITCH + d) = kv_mma_pack<T>(a, b);
    }
    const float scale = rsqrtf((float)HD);
    float best[2] = {-1.0e30f, -1.0e30f}, total[2] = {0.0f, 0.0f};
    float o[TILES][4];
    #pragma unroll
    for (int j = 0; j < TILES; ++j)
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[j][i] = 0.0f;
    for (int tile = tile_begin; tile < tile_end; ++tile) {
        const int base = tile * MISTRAL5_MMA_KEYS;
        __syncthreads();   // the last tile's keys, values and P are read
        for (int c = thread; c < MISTRAL5_MMA_KEYS * (HD / 8); c += blockDim.x) {
            const int key = c / (HD / 8), chunk = (c % (HD / 8)) * 8;
            const int place = base + key;
            uint4 k8 = make_uint4(0, 0, 0, 0), v8 = make_uint4(0, 0, 0, 0);
            if (place < count) {
                const long long at = selected ? selected[(long long)row * top_k + place] : place;
                const long long element = ((long long)kv * HD + chunk) * 2;
                k8 = *(const uint4*)(keys + at * key_stride + element);
                v8 = *(const uint4*)(values + at * value_stride + element);
            }
            *(uint4*)(k_s + key * MISTRAL5_MMA_PITCH + chunk) = k8;
            *(uint4*)(v_s + key * MISTRAL5_MMA_PITCH + chunk) = v8;
        }
        __syncthreads();
        // Scores: warp w takes positions 8w .. 8w + 7.
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kk = 0; kk < HD / 32; ++kk) {
            unsigned int b[4], a0[4], a1[4];
            kv_mma_ldmatrix(b, k_s + (warp * 8 + (lane & 7)) * MISTRAL5_MMA_PITCH + kk * 32 + (lane >> 3) * 8);
            kv_mma_ldmatrix(a0, q_s + (lane & 15) * MISTRAL5_MMA_PITCH + kk * 32 + (lane >> 4) * 8);
            kv_mma_ldmatrix(a1, q_s + (lane & 15) * MISTRAL5_MMA_PITCH + kk * 32 + 16 + (lane >> 4) * 8);
            kv_mma_m16n8k16(s, a0, b, (const T*)0);
            kv_mma_m16n8k16(s, a1, b + 2, (const T*)0);
        }
        float most[2];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int place = base + warp * 8 + slot * 2 + (i & 1);
            s[i] = place < count ? s[i] * scale : -1.0e30f;
        }
        most[0] = fmaxf(s[0], s[1]);
        most[1] = fmaxf(s[2], s[3]);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            most[r] = fmaxf(most[r], __shfl_xor_sync(0xffffffff, most[r], 1));
            most[r] = fmaxf(most[r], __shfl_xor_sync(0xffffffff, most[r], 2));
        }
        if (slot == 0) {
            reduce_s[warp][quad] = most[0];
            reduce_s[warp][quad + 8] = most[1];
        }
        __syncthreads();
        float alpha[2], sum[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int h = quad + 8 * r;
            const float tile_most = fmaxf(fmaxf(reduce_s[0][h], reduce_s[1][h]),
                                          fmaxf(reduce_s[2][h], reduce_s[3][h]));
            const float next = fmaxf(best[r], tile_most);
            alpha[r] = expf(best[r] - next);
            best[r] = next;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = expf(s[i] - best[i >> 1]);
        sum[0] = s[0] + s[1];
        sum[1] = s[2] + s[3];
        *(unsigned int*)(p_s + quad * MISTRAL5_MMA_P_PITCH + warp * 8 + slot * 2) = kv_mma_pack<T>(s[0], s[1]);
        *(unsigned int*)(p_s + (quad + 8) * MISTRAL5_MMA_P_PITCH + warp * 8 + slot * 2) = kv_mma_pack<T>(s[2], s[3]);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            sum[r] += __shfl_xor_sync(0xffffffff, sum[r], 1);
            sum[r] += __shfl_xor_sync(0xffffffff, sum[r], 2);
        }
        __syncthreads();   // the maxima are read and P is written
        if (slot == 0) {
            reduce_s[warp][quad] = sum[0];
            reduce_s[warp][quad + 8] = sum[1];
        }
        #pragma unroll
        for (int j = 0; j < TILES; ++j) {
            o[j][0] *= alpha[0]; o[j][1] *= alpha[0];
            o[j][2] *= alpha[1]; o[j][3] *= alpha[1];
        }
        // P V: warp w takes dimensions w HD/4 .. (w + 1) HD/4.
        #pragma unroll
        for (int ks = 0; ks < MISTRAL5_MMA_KEYS / 16; ++ks) {
            unsigned int a[4];
            kv_mma_ldmatrix(a, p_s + (lane & 15) * MISTRAL5_MMA_P_PITCH + ks * 16 + (lane >> 4) * 8);
            #pragma unroll
            for (int j = 0; j < TILES; j += 2) {
                unsigned int b[4];
                const int d0 = warp * (HD / 4) + j * 8;
                kv_mma_ldmatrix_trans(b, v_s + (ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * MISTRAL5_MMA_PITCH
                                             + d0 + (lane >> 4) * 8);
                kv_mma_m16n8k16(o[j], a, b, (const T*)0);
                kv_mma_m16n8k16(o[j + 1], a, b + 2, (const T*)0);
            }
        }
        __syncthreads();   // the totals are written
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int h = quad + 8 * r;
            total[r] = total[r] * alpha[r] + reduce_s[0][h] + reduce_s[1][h] + reduce_s[2][h] + reduce_s[3][h];
        }
    }
    const int query_size = heads * HD;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int h = quad + 8 * r;
        if (h >= per_kv) continue;
        const long long part = ((long long)row * splits + split) * heads + head_base + h;
        const float inverse = splits == 1 ? 1.0f / total[r] : 1.0f;
        #pragma unroll
        for (int j = 0; j < TILES; ++j) {
            const int d = warp * (HD / 4) + j * 8 + slot * 2;
            const float x = o[j][2 * r] * inverse, y = o[j][2 * r + 1] * inverse;
            float* to = splits == 1 ? output + (long long)row * query_size + (head_base + h) * HD + d
                                    : parts + part * (HD + 2) + d;
            to[0] = x;
            to[1] = y;
        }
        if (splits > 1 && warp == 0 && slot == 0) {
            parts[part * (HD + 2) + HD] = best[r];
            parts[part * (HD + 2) + HD + 1] = total[r];
        }
    }
}
extern "C" __global__ __launch_bounds__(128)
void mistral5_attention_mma(
    const float* raw, const unsigned char* keys, const unsigned char* values, const int* selected,
    float* output, float* parts, int key_stride, int value_stride, int type, int stride, int heads,
    int kv_heads, int head_dim, int first, int top_k, int splits
) {
    __shared__ uint4 q_store[16 * MISTRAL5_MMA_PITCH / 8];
    __shared__ uint4 k_store[MISTRAL5_MMA_KEYS * MISTRAL5_MMA_PITCH / 8];
    __shared__ uint4 v_store[MISTRAL5_MMA_KEYS * MISTRAL5_MMA_PITCH / 8];
    __shared__ uint4 p_store[16 * MISTRAL5_MMA_P_PITCH / 8];
    __shared__ float reduce_s[4][16];
    #define MISTRAL5_MMA_CASE(T, HD)                                                           \
        mistral5_attention_mma_t<T, HD>(raw, keys, values, selected, output, parts, key_stride,  \
            value_stride, stride, heads, kv_heads, first, top_k, splits, (T*)q_store, (T*)k_store,       \
            (T*)v_store, (T*)p_store, reduce_s)
    if (type == 2) {
        if (head_dim == 256) MISTRAL5_MMA_CASE(__nv_bfloat16, 256);
        else if (head_dim == 128) MISTRAL5_MMA_CASE(__nv_bfloat16, 128);
        else MISTRAL5_MMA_CASE(__nv_bfloat16, 64);
    } else {
        if (head_dim == 256) MISTRAL5_MMA_CASE(__half, 256);
        else if (head_dim == 128) MISTRAL5_MMA_CASE(__half, 128);
        else MISTRAL5_MMA_CASE(__half, 64);
    }
    #undef MISTRAL5_MMA_CASE
}

// The splits of mistral5_attention_mma into each head's output. Grid (rows,
// heads), block head_dim.
extern "C" __global__
void mistral5_attention_merge(const float* parts, float* output, int splits, int heads, int head_dim) {
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const float* first = parts + ((long long)row * splits * heads + head) * (head_dim + 2);
    const long long step = (long long)heads * (head_dim + 2);
    float most = -1.0e30f;
    for (int s = 0; s < splits; ++s) most = fmaxf(most, first[s * step + head_dim]);
    float sum = 0.0f, total = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float weight = expf(first[s * step + head_dim] - most);
        sum += first[s * step + d] * weight;
        total += first[s * step + head_dim + 1] * weight;
    }
    output[(long long)row * heads * head_dim + head * head_dim + d] = sum / total;
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// --- The delta product in chunked form ---------------------------------------
//
// A token's `updates` corrections are the steps of a gated delta rule over a
// sequence `updates` times as long: step u of token t is row t * updates + u,
// with the token's decay on its first step and none on the others, and the
// query read after the last. That is what the WY kernels shared with Qwen
// (qwen_delta_wy_scores, _solve, qwen_delta_state_pass) compute, with a
// chunk's steps as matrix work instead of one token after another. They want
// 128-wide heads laid out q | k | v with Qwen's decay, so these kernels expand
// a chunk into that form, zero-padding the values to 128, and read the result
// back.

// Grid (rows * updates, heads), block 128. `expanded` rows are
// q | k | v at 128 per head; the betas and decay logits are [row][head].
// Qwen's pass takes the log decay as -softplus(logit): the logit handed over
// is the one whose softplus is this model's (clamped) exponent, negated.
// The convolution happens here, from the raw rows: every convolved channel
// is read exactly once (a query on its token's last step), so a separate
// convolve pass only wrote the chunk out and read it back.
extern "C" __global__
void mistral5_delta_expand(
    const float* raw, const float* history, const float* taps, const float* rates,
    float* expanded, float* beta_logits, float* decay_logits,
    int stride, int heads, int key_dim, int value_dim, int updates, int update_major,
    int conv, float lower_bound
) {
    const int step = blockIdx.x, head = blockIdx.y, i = threadIdx.x;
    const int t = step / updates, u = step - t * updates;
    const int query_size = heads * key_dim, key_size = query_size * updates;
    const int channels = query_size + key_size + heads * value_dim * updates;
    const int entry = (update_major ? head : head * updates) + u * (update_major ? heads : 1);
    const int width = heads * 128;
    float* out = expanded + (long long)step * 3 * width + head * 128;
    out[i] = u == updates - 1
        ? mistral5_delta_conv(raw, history, taps, stride, channels, conv, t, head * key_dim + i) : 0.0f;
    out[width + i] =
        mistral5_delta_conv(raw, history, taps, stride, channels, conv, t, query_size + entry * key_dim + i);
    out[2 * width + i] = i < value_dim
        ? mistral5_delta_conv(raw, history, taps, stride, channels, conv, t,
                              query_size + key_size + entry * value_dim + i)
        : 0.0f;
    if (i != 0) return;
    const float* row = raw + (long long)t * stride + channels + heads * value_dim;
    beta_logits[(long long)step * heads + head] = row[entry];
    float logit = -1.0e30f;   // no decay: softplus(logit) is 0
    if (u == 0) {
        const float z = row[heads * updates + head] + rates[head * 2 + 1];
        const float softplus = z > 20.0f ? z : log1pf(expf(z));
        float exponent = -rates[head * 2] * softplus;
        if (lower_bound < 0.0f) exponent = fmaxf(exponent, lower_bound);
        const float y = -exponent;
        logit = y > 20.0f ? y : logf(expm1f(y));
    }
    decay_logits[(long long)step * heads + head] = logit;
}

// A head's [key_dim][value_dim] state to or from the WY kernels'
// [128][128]. Grid (heads * key_dim), block 128.
extern "C" __global__
void mistral5_delta_state_copy(float* state, float* padded, int key_dim, int value_dim, int to_padded) {
    const int at = blockIdx.x, c = threadIdx.x;   // at = head * key_dim + key
    const int head = at / key_dim, key = at - head * key_dim;
    float* wide = padded + ((long long)head * 128 + key) * 128 + c;
    if (to_padded) *wide = c < value_dim ? state[(long long)at * value_dim + c] : 0.0f;
    else if (c < value_dim) state[(long long)at * value_dim + c] = *wide;
}

// The read after each token's last step, gated and normalized as
// mistral5_delta_chunk ends a token. Grid (rows, heads), block 128.
extern "C" __global__
void mistral5_delta_finish(
    const float* core, const float* raw, const float* gain, float* output,
    int stride, int heads, int key_dim, int value_dim, int updates, float epsilon
) {
    __shared__ float powers[4];
    const int t = blockIdx.x, head = blockIdx.y, c = threadIdx.x;
    const int channels = heads * key_dim * (1 + updates) + heads * value_dim * updates;
    float result = 0.0f;
    if (c < value_dim) {
        const float sum = core[((long long)(t * updates + updates - 1) * heads + head) * 128 + c];
        const float gate = raw[(long long)t * stride + channels + head * value_dim + c];
        result = sum * gate * mistral5_sigmoid(gate);
    }
    float power = result * result;
    for (int offset = 16; offset > 0; offset >>= 1)
        power += __shfl_down_sync(0xffffffff, power, offset);
    if ((c & 31) == 0) powers[c >> 5] = power;
    __syncthreads();
    if (c >= value_dim) return;
    const float total = powers[0] + powers[1] + powers[2] + powers[3];
    const int at = head * value_dim + c;
    output[(long long)t * heads * value_dim + at] =
        result * rsqrtf(total / (float)value_dim + epsilon) * gain[at];
}

// The last conv-1 raw q | k | v rows, as mistral5_delta_chunk leaves them.
// Grid (channels / 256), block 256.
extern "C" __global__
void mistral5_delta_history(const float* raw, float* history, int rows, int stride, int channels, int conv) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    // Ascending, because a chunk shorter than the window shifts the old rows
    // down in place.
    for (int j = 0; j < conv - 1; ++j) {
        const int from = rows - (conv - 1) + j;
        history[(long long)j * channels + channel] = from >= 0
            ? raw[(long long)from * stride + channel]
            : history[(long long)(conv - 1 + from) * channels + channel];
    }
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// --- Sparse attention --------------------------------------------------------
//
// `raw` rows hold q | k | v | index key | index mix. `first` is how many
// positions the chunk's first row may attend to, itself included.
//
// A cache holds one row per position, `stride` bytes apart, in one of the
// `--cache-type` codes of flyweight_v2.h: 0 f32, 1 f16, 2 bf16, 3 ggml's Q8_0
// (blocks of a half scale and 32 signed bytes, the last one padded with zeros),
// 4 turbo3 and 5 turbo4 (the Qwen corpus's TurboQuant blocks). A turbo row holds
// each head rotated: keys by stream 0 and values by stream 1, so attention
// rotates its queries by the first and its outputs back by the second, and
// never a cache entry. The index keys are stored as the keys are, or as Q8_0
// beside turbo keys.

// One value of a row. The attention kernels are specialized per type, so
// their inner loops carry no switch on it.
template <int TYPE>
__device__ __forceinline__ float mistral5_cache_load_t(const unsigned char* row, int i) {
    if (TYPE == 0) return ((const float*)row)[i];
    if (TYPE == 2) return __bfloat162float(((const __nv_bfloat16*)row)[i]);
    if (TYPE == 3) {
        const unsigned char* block = row + (i >> 5) * 34;
        return __half2float(*(const __half*)block) * (float)((const signed char*)block)[2 + (i & 31)];
    }
    if (TYPE == 4) return kv_ld_turbo<3>(row, i);
    if (TYPE == 5) return kv_ld_turbo<4>(row, i);
    return __half2float(((const __half*)row)[i]);
}

// By all threads of a block, a multiple of 32. A turbo `type` takes `size` as
// whole heads of `head_dim`, a power of two of at most TURBO_MAX_DIM, rotated
// under `stream`.
__device__ __forceinline__ void mistral5_cache_store(
    const float* in, unsigned char* row, int size, int type, int head_dim, unsigned stream
) {
    if (type == 4 || type == 5) {
        __shared__ float rotated[TURBO_MAX_DIM];
        const int blocks = head_dim >> 5, bytes = type == 4 ? 14 : 18;
        for (int head = 0; head * head_dim < size; ++head) {
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
                rotated[d] = in[head * head_dim + d] * turbo_sign_d(d, stream);
            __syncthreads();
            turbo_fwht_shared(rotated, head_dim);
            unsigned char* out = row + head * blocks * bytes;
            for (int b = threadIdx.x; b < blocks; b += blockDim.x) {
                if (type == 4) turbo_encode_block_d<3>(rotated + b * 32, out + b * bytes);
                else turbo_encode_block_d<4>(rotated + b * 32, out + b * bytes);
            }
            __syncthreads();
        }
        return;
    }
    if (type != 3) {
        for (int i = threadIdx.x; i < size; i += blockDim.x) {
            if (type == 0) ((float*)row)[i] = in[i];
            else if (type == 2) ((__nv_bfloat16*)row)[i] = __float2bfloat16(in[i]);
            else ((__half*)row)[i] = __float2half(in[i]);
        }
        return;
    }
    const int lane = threadIdx.x & 31;
    for (int b = threadIdx.x >> 5; b * 32 < size; b += blockDim.x >> 5) {
        const int i = b * 32 + lane;
        const float value = i < size ? in[i] : 0.0f;
        float largest = fabsf(value);
        for (int offset = 16; offset > 0; offset >>= 1)
            largest = fmaxf(largest, __shfl_xor_sync(0xffffffff, largest, offset));
        // Divide by the scale as it is stored, so that its rounding is not an
        // error of every value.
        const __half stored = __float2half(largest / 127.0f);
        const float scale = __half2float(stored);
        const float level = scale > 0.0f ? rintf(value / scale) : 0.0f;
        unsigned char* block = row + b * 34;
        if (lane == 0) *(__half*)block = stored;
        ((signed char*)block)[2 + lane] = (signed char)fminf(fmaxf(level, -127.0f), 127.0f);
    }
}

// Append a chunk's keys and values, and its index keys, which are normalized
// in place first. One block per row.
extern "C" __global__
void mistral5_attention_append(
    float* raw, const float* weight, const float* bias, unsigned char* keys,
    unsigned char* values, unsigned char* index_keys, int key_stride,
    int value_stride, int index_stride, int key_type, int value_type, int index_type,
    int stride, int query_size, int kv_size, int head_dim, int index_dim, int position,
    float epsilon
) {
    const long long row = blockIdx.x;
    const long long slot = position + row;
    float* in = raw + row * stride + query_size;
    mistral5_cache_store(in, keys + slot * key_stride, kv_size, key_type, head_dim, 0u);
    mistral5_cache_store(in + kv_size, values + slot * value_stride, kv_size, value_type,
                         head_dim, 1u);
    in += 2 * kv_size;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < index_dim; i += blockDim.x) sum += in[i];
    const float mean = mistral5_block_sum(sum) / (float)index_dim;
    float square = 0.0f;
    for (int i = threadIdx.x; i < index_dim; i += blockDim.x)
        square += (in[i] - mean) * (in[i] - mean);
    const float scale = rsqrtf(mistral5_block_sum(square) / (float)index_dim + epsilon);
    for (int i = threadIdx.x; i < index_dim; i += blockDim.x)
        in[i] = (in[i] - mean) * scale * weight[i] + bias[i];
    __syncthreads();
    mistral5_cache_store(in, index_keys + slot * index_stride, index_dim, index_type, index_dim, 0u);
}

// Each head of `rows` rows of `heads` x `head_dim` floats, `stride` floats
// apart, rotated in place as a turbo cache rotates under `stream`, or back.
// Grid (heads, rows).
extern "C" __global__
void mistral5_rotate_heads(
    float* data, int stride, int head_dim, unsigned stream, int inverse
) {
    __shared__ float rotated[TURBO_MAX_DIM];
    float* head = data + (long long)blockIdx.y * stride + (long long)blockIdx.x * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        rotated[d] = inverse ? head[d] : head[d] * turbo_sign_d(d, stream);
    __syncthreads();
    turbo_fwht_shared(rotated, head_dim);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        head[d] = inverse ? rotated[d] * turbo_sign_d(d, stream) : rotated[d];
}

// How much each query wants each past position: the index heads' rectified
// dot products, mixed by the query's own weights. A GEMM of 64 positions by 16
// queries x 4 heads to a block of 256 threads, 16 dimensions at a time.
template <int TYPE>
__device__ __forceinline__ void mistral5_index_scores_t(
    const float* queries, const float* mixes, const unsigned char* index_keys,
    float* scores, int index_stride, int type, int rows, int mix_stride, int heads,
    int index_dim, int first, int score_stride,
    float (*key_tile)[64 + 4], float (*query_tile)[64 + 4]
) {
    const int thread = threadIdx.x;
    const int position_base = blockIdx.x * 64;
    const int row_base = blockIdx.y * 16;
    const int tx = thread & 15, ty = thread >> 4;
    const int load = thread >> 2, load_k = (thread & 3) * 4;
    const int visible = first + rows - 1;
    float sums[4][4] = {};
    for (int base = 0; base < index_dim; base += 16) {
        const int position = position_base + load;
        const int query = row_base + (load >> 2), head = load & 3;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int k = base + load_k + step;
            key_tile[load_k + step][load] = position < visible && k < index_dim
                ? mistral5_cache_load_t<TYPE>(index_keys + (long long)position * index_stride, k) : 0.0f;
            query_tile[load_k + step][load] = query < rows && head < heads && k < index_dim
                ? queries[((long long)query * heads + head) * index_dim + k] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k)
            #pragma unroll
            for (int h = 0; h < 4; ++h)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    sums[h][j] = fmaf(query_tile[k][ty * 4 + h], key_tile[k][tx * 4 + j], sums[h][j]);
        __syncthreads();
    }
    const int query = row_base + ty;
    if (query >= rows) return;
    const float scale = rsqrtf((float)(heads * index_dim));
    const float* mix = mixes + (long long)query * mix_stride;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int position = position_base + tx * 4 + j;
        if (position >= first + query) continue;
        float score = 0.0f;
        for (int h = 0; h < heads; ++h) score += mix[h] * scale * fmaxf(sums[h][j], 0.0f);
        scores[(long long)query * score_stride + position] = score;
    }
}
extern "C" __global__
void mistral5_index_scores(
    const float* queries, const float* mixes, const unsigned char* index_keys,
    float* scores, int index_stride, int type, int rows, int mix_stride, int heads,
    int index_dim, int first, int score_stride
) {
    __shared__ float key_tile[16][64 + 4];
    __shared__ float query_tile[16][64 + 4];
    switch (type) {
    case 0: mistral5_index_scores_t<0>(queries, mixes, index_keys, scores, index_stride, type, rows, mix_stride, heads, index_dim, first, score_stride, key_tile, query_tile); return;
    case 2: mistral5_index_scores_t<2>(queries, mixes, index_keys, scores, index_stride, type, rows, mix_stride, heads, index_dim, first, score_stride, key_tile, query_tile); return;
    case 3: mistral5_index_scores_t<3>(queries, mixes, index_keys, scores, index_stride, type, rows, mix_stride, heads, index_dim, first, score_stride, key_tile, query_tile); return;
    default: mistral5_index_scores_t<1>(queries, mixes, index_keys, scores, index_stride, type, rows, mix_stride, heads, index_dim, first, score_stride, key_tile, query_tile); return;
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// A float as an unsigned integer that sorts the same way.
__device__ __forceinline__ unsigned int mistral5_order(float value) {
    const unsigned int bits = __float_as_uint(value + 0.0f);   // -0 becomes +0
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// The `top_k` best positions of each query, ascending, ties to the older one;
// every visible position while there are no more than that. One block per query.
//
// Exact, by radix: three histogram passes over the score's bits find the
// smallest key that still makes the cut, and one more pass writes the winners.
extern "C" __global__
void mistral5_index_select(
    const float* scores, int* selected, int first, int score_stride, int top_k
) {
    __shared__ int bins[2048];
    __shared__ int above[256];
    __shared__ int equal[256];
    __shared__ int found_digit;
    __shared__ int found_above;
    const int thread = threadIdx.x, threads = blockDim.x;
    const int query = blockIdx.x;
    const int count = first + query;
    int* out = selected + (long long)query * top_k;
    if (count <= top_k) {
        for (int i = thread; i < count; i += threads) out[i] = i;
        return;
    }
    const float* row = scores + (long long)query * score_stride;
    unsigned int prefix = 0;
    int need = top_k;
    for (int round = 0; round < 3; ++round) {
        const int shift = round == 0 ? 21 : round == 1 ? 10 : 0;
        const int bits = round == 2 ? 10 : 11;
        const int digits = 1 << bits;
        for (int b = thread; b < digits; b += threads) bins[b] = 0;
        __syncthreads();
        for (int i = thread; i < count; i += threads) {
            const unsigned int key = mistral5_order(row[i]);
            if (round == 0 || (key >> (shift + bits)) == prefix)
                atomicAdd(&bins[(key >> shift) & (unsigned int)(digits - 1)], 1);
        }
        __syncthreads();
        // The largest digit whose bins from the top reach `need`. Each thread
        // totals a stretch of bins, thread 0 the highest; a prefix sum over the
        // threads finds the stretch the cut falls in, and only its owner walks
        // its bins. (One thread walking all 2048 cost a decoded token ~100 us.)
        const int per = (digits + threads - 1) / threads;
        const int high = max(0, digits - thread * per), low = max(0, high - per);
        int mine = 0;
        for (int b = low; b < high; ++b) mine += bins[b];
        above[thread] = mine;
        __syncthreads();
        for (int offset = 1; offset < threads; offset <<= 1) {
            const int add = thread >= offset ? above[thread - offset] : 0;
            __syncthreads();
            above[thread] += add;
            __syncthreads();
        }
        const int before = above[thread] - mine;
        // The stretch holding bin 0 also answers when nothing reaches `need`.
        if (high > low && ((before < need && above[thread] >= need) ||
                           (low == 0 && above[thread] < need))) {
            int digit = high - 1, sum = before;
            while (digit > 0 && sum + bins[digit] < need) sum += bins[digit--];
            found_digit = digit;
            found_above = sum;
        }
        __syncthreads();
        prefix = (prefix << bits) | (unsigned int)found_digit;
        need -= found_above;
        __syncthreads();
    }
    // `prefix` is now the whole key of the last winner, and `need` how many
    // positions holding exactly that key are in. Threads take consecutive
    // stretches, so counting what earlier threads keep gives each its place.
    const int begin = (int)((long long)count * thread / threads);
    const int end = (int)((long long)count * (thread + 1) / threads);
    int more = 0, same = 0;
    for (int i = begin; i < end; ++i) {
        const unsigned int key = mistral5_order(row[i]);
        more += key > prefix;
        same += key == prefix;
    }
    above[thread] = more;
    equal[thread] = same;
    __syncthreads();
    int place = 0, ties = 0;
    for (int other = 0; other < thread; ++other) {
        place += above[other];
        ties += equal[other];
    }
    ties = min(ties, need);
    place += ties;
    int left = need - ties;
    for (int i = begin; i < end; ++i) {
        const unsigned int key = mistral5_order(row[i]);
        if (key > prefix || (key == prefix && left-- > 0)) out[place++] = i;
    }
}

// Scaled dot products of every head with its query's positions: 64 positions
// by up to 16 heads sharing one key head, to a block of 256 threads. Grid
// (position tiles x head tiles, rows). A null `selected` means the positions
// are 0, 1, 2, ...
template <int TYPE>
__device__ __forceinline__ void mistral5_attention_scores_t(
    const float* raw, const unsigned char* keys, const int* selected, float* logits,
    int key_stride, int type, int stride, int heads, int kv_heads, int head_dim,
    int first, int top_k, int position_tiles,
    float (*key_tile)[64 + 4], float (*query_tile)[16]
) {
    const int thread = threadIdx.x;
    const int tx = thread & 15, ty = thread >> 4;
    const int row = blockIdx.y;
    const int per_kv = heads / kv_heads;
    const int tiles_per_kv = (per_kv + 15) / 16;
    const int head_tile = blockIdx.x / position_tiles;
    const int kv_head = head_tile / tiles_per_kv;
    const int head_base = kv_head * per_kv + (head_tile % tiles_per_kv) * 16;
    const int head_end = (kv_head + 1) * per_kv;
    const int place_base = (blockIdx.x % position_tiles) * 64;
    const int count = min(first + row, top_k);
    if (place_base >= count) return;
    const int load = thread >> 2, load_k = (thread & 3) * 4;
    const int place = place_base + load;
    const unsigned char* key_row = place >= count ? 0
        : keys + (long long)(selected ? selected[(long long)row * top_k + place] : place) * key_stride;
    const int key_base = kv_head * head_dim;
    const float* query = raw + (long long)row * stride;
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int base = 0; base < head_dim; base += 16) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int k = base + load_k + step;
            key_tile[load_k + step][load] =
                key_row && k < head_dim ? mistral5_cache_load_t<TYPE>(key_row, key_base + k) : 0.0f;
        }
        query_tile[tx][ty] = head_base + ty < head_end && base + tx < head_dim
            ? query[(head_base + ty) * head_dim + base + tx] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                sums[j] = fmaf(query_tile[k][ty], key_tile[k][tx * 4 + j], sums[j]);
        __syncthreads();
    }
    if (head_base + ty >= head_end) return;
    const float scale = rsqrtf((float)head_dim);
    float* out = logits + ((long long)row * heads + head_base + ty) * top_k + place_base + tx * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        if (place_base + tx * 4 + j < count) out[j] = sums[j] * scale;
}
extern "C" __global__
void mistral5_attention_scores(
    const float* raw, const unsigned char* keys, const int* selected, float* logits,
    int key_stride, int type, int stride, int heads, int kv_heads, int head_dim,
    int first, int top_k, int position_tiles
) {
    __shared__ float key_tile[16][64 + 4];
    __shared__ float query_tile[16][16];
    switch (type) {
    case 0: mistral5_attention_scores_t<0>(raw, keys, selected, logits, key_stride, type, stride, heads, kv_heads, head_dim, first, top_k, position_tiles, key_tile, query_tile); return;
    case 2: mistral5_attention_scores_t<2>(raw, keys, selected, logits, key_stride, type, stride, heads, kv_heads, head_dim, first, top_k, position_tiles, key_tile, query_tile); return;
    case 3: mistral5_attention_scores_t<3>(raw, keys, selected, logits, key_stride, type, stride, heads, kv_heads, head_dim, first, top_k, position_tiles, key_tile, query_tile); return;
    case 4: mistral5_attention_scores_t<4>(raw, keys, selected, logits, key_stride, type, stride, heads, kv_heads, head_dim, first, top_k, position_tiles, key_tile, query_tile); return;
    case 5: mistral5_attention_scores_t<5>(raw, keys, selected, logits, key_stride, type, stride, heads, kv_heads, head_dim, first, top_k, position_tiles, key_tile, query_tile); return;
    default: mistral5_attention_scores_t<1>(raw, keys, selected, logits, key_stride, type, stride, heads, kv_heads, head_dim, first, top_k, position_tiles, key_tile, query_tile); return;
    }
}

// Softmax and the weighted sum of values, for up to four heads sharing one
// value head: a thread per output dimension. Grid (heads in fours x splits,
// rows). A decoded token is one row and one value head, which is four blocks;
// `splits` > 1 gives each block a share of the positions instead, writing its
// part of the sum to `partial` [split][row][head][dim] for
// mistral5_attention_reduce to add up. Every split still normalizes over all
// positions, so the parts only need adding. The shares of a block's positions
// sit in shared memory, 4 x ceil(top_k / splits) floats, sized by the launch.
template <int TYPE>
__device__ __forceinline__ void mistral5_attention_values_t(
    const float* logits, const unsigned char* values, const int* selected, float* output,
    int value_stride, int type, int heads, int kv_heads, int head_dim, int first, int top_k,
    int splits, float* partial,
    float* largest
) {
    extern __shared__ float mistral5_shares[];
    const int thread = threadIdx.x, threads = blockDim.x;
    const int row = blockIdx.y;
    const int split = blockIdx.x % splits, group = blockIdx.x / splits;
    const int per_kv = heads / kv_heads;
    const int groups_per_kv = (per_kv + 3) / 4;
    const int kv_head = group / groups_per_kv;
    const int head_base = kv_head * per_kv + (group % groups_per_kv) * 4;
    const int own = min(4, (kv_head + 1) * per_kv - head_base);
    const int count = min(first + row, top_k);
    const int span = (top_k + splits - 1) / splits;
    const int begin = min(count, split * span), end = min(count, begin + span);
    float inverse[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int h = 0; h < own; ++h) {
        const float* in = logits + ((long long)row * heads + head_base + h) * top_k;
        float best = -3.0e38f;
        for (int s = thread; s < count; s += threads) best = fmaxf(best, in[s]);
        largest[thread] = best;
        __syncthreads();
        for (int half = threads >> 1; half > 0; half >>= 1) {
            if (thread < half) largest[thread] = fmaxf(largest[thread], largest[thread + half]);
            __syncthreads();
        }
        best = largest[0];
        float total = 0.0f;
        for (int s = thread; s < count; s += threads) {
            const float share = expf(in[s] - best);
            if (s >= begin && s < end) mistral5_shares[h * span + s - begin] = share;
            total += share;
        }
        // Also the barrier between reading `largest` and the next head's use.
        inverse[h] = 1.0f / mistral5_block_sum(total);
    }
    float* out = splits > 1 ? partial + (long long)split * gridDim.y * heads * head_dim : output;
    for (int d = thread; d < head_dim; d += threads) {
        float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = begin; s < end; ++s) {
            const long long position = selected ? selected[(long long)row * top_k + s] : s;
            const float value =
                mistral5_cache_load_t<TYPE>(values + position * value_stride, kv_head * head_dim + d);
            #pragma unroll
            for (int h = 0; h < 4; ++h)
                if (h < own) sums[h] = fmaf(mistral5_shares[h * span + s - begin], value, sums[h]);
        }
        for (int h = 0; h < own; ++h)
            out[((long long)row * heads + head_base + h) * head_dim + d] = sums[h] * inverse[h];
    }
}
extern "C" __global__
void mistral5_attention_values(
    const float* logits, const unsigned char* values, const int* selected, float* output,
    int value_stride, int type, int heads, int kv_heads, int head_dim, int first, int top_k,
    int splits, float* partial
) {
    __shared__ float largest[256];
    switch (type) {
    case 0: mistral5_attention_values_t<0>(logits, values, selected, output, value_stride, type, heads, kv_heads, head_dim, first, top_k, splits, partial, largest); return;
    case 2: mistral5_attention_values_t<2>(logits, values, selected, output, value_stride, type, heads, kv_heads, head_dim, first, top_k, splits, partial, largest); return;
    case 3: mistral5_attention_values_t<3>(logits, values, selected, output, value_stride, type, heads, kv_heads, head_dim, first, top_k, splits, partial, largest); return;
    case 4: mistral5_attention_values_t<4>(logits, values, selected, output, value_stride, type, heads, kv_heads, head_dim, first, top_k, splits, partial, largest); return;
    case 5: mistral5_attention_values_t<5>(logits, values, selected, output, value_stride, type, heads, kv_heads, head_dim, first, top_k, splits, partial, largest); return;
    default: mistral5_attention_values_t<1>(logits, values, selected, output, value_stride, type, heads, kv_heads, head_dim, first, top_k, splits, partial, largest); return;
    }
}

// output[row][i] = the sum over splits of partial[split][row][i], in split
// order. Grid (width / 256, rows).
extern "C" __global__
void mistral5_attention_reduce(const float* partial, float* output, int splits, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const long long row = blockIdx.y, rows = gridDim.y;
    float sum = 0.0f;
    for (int s = 0; s < splits; ++s) sum += partial[(s * rows + row) * width + i];
    output[row * width + i] = sum;
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// --- Routed experts ----------------------------------------------------------

// The experts each token goes to and their weights. Selection ranks the
// sigmoid score plus the load-balancing bias, ties to the lower id; the weights
// use the score alone. One block per token; at most 1024 experts.
extern "C" __global__
void mistral5_route(
    const float* logits, const float* bias, int* ids, float* weights,
    int experts, int used, float scale
) {
    __shared__ float ranks[1024];
    __shared__ float shares[64];
    const long long row = blockIdx.x;
    const float* in = logits + row * experts;
    for (int e = threadIdx.x; e < experts; e += blockDim.x)
        ranks[e] = mistral5_sigmoid(in[e]) + bias[e];
    __syncthreads();
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        const float own = ranks[e];
        int better = 0;
        for (int other = 0; other < experts; ++other)
            better += ranks[other] > own || (ranks[other] == own && other < e);
        if (better >= used) continue;
        ids[row * used + better] = e;
        shares[better] = mistral5_sigmoid(in[e]);
    }
    __syncthreads();
    float total = 0.0f;
    for (int k = 0; k < used; ++k) total += shares[k];
    if ((int)threadIdx.x < used)
        weights[row * used + threadIdx.x] = shares[threadIdx.x] * (scale / total);
}

// An expert matrix on the device is two planes: 4-bit E2M1 codes, the lower
// nibble first, then one power-of-two scale byte for every 32 of them.
//
// A code's three magnitude bits dropped under a float's exponent give its value
// times 2^-126, subnormals included, so one multiplication decodes it.
__device__ __forceinline__ float mistral5_e2m1(unsigned int code) {
    return __uint_as_float(((code & 7u) << 22) | ((code & 8u) << 28)) * 8.507059173023462e37f;
}
__device__ __forceinline__ float mistral5_e8m0(unsigned int exponent) {
    return exponent ? __uint_as_float(exponent << 23) : 5.877471754111438e-39f;
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Four E2M1 codes, the nibbles of `codes` lowest first, as four int8 lanes
// holding twice their value: 0, 1, 2, 3, 4, 6, 8, 12 and the negatives. Every
// one is a whole number, so an expert enters the integer product exactly and
// only the activations round, as they do in every batched projection here.
__device__ __forceinline__ int mistral5_e2m1_x4(unsigned int codes) {
    const unsigned int magnitude = __byte_perm(0x03020100u, 0x0C080604u, codes & 0x7777u);
    const unsigned int signs = (codes & 0x8888u) >> 3;
    const unsigned int spread = (signs & 1u) | ((signs & 0x10u) << 4) |
                                ((signs & 0x100u) << 8) | ((signs & 0x1000u) << 12);
    const unsigned int mask = spread * 0xFFu;
    return (int)__vsub4(magnitude ^ mask, mask);
}

// The GGUF types an expert matrix may have on the device. MXFP4 is the two
// planes above; the IQ2 and IQ3 types stay the rows the GGUF stores (super-blocks
// of 256, so the width is a multiple of 256), copied as they are.
#define MISTRAL5_TYPE_MXFP4 39
#define MISTRAL5_TYPE_IQ3_S 21
#define MISTRAL5_TYPE_IQ3_XXS 18
#define MISTRAL5_TYPE_IQ2_XXS 16
#define MISTRAL5_TYPE_IQ2_XS 17
#define MISTRAL5_TYPE_IQ2_S 22

// Whether the two 16-weight halves of a group have scales of their own.
__device__ __forceinline__ bool mistral5_split_scales(int type) {
    return type == MISTRAL5_TYPE_IQ2_XS || type == MISTRAL5_TYPE_IQ2_S;
}

// Group `group` (32 weights) of row `row` of an expert matrix of `type`: eight
// words of four int8 values in order, and the factors of the first 16 and the
// last 16, which only differ for mistral5_split_scales types. Every type here
// is whole numbers under those scales, so this is exact; the IQ types use the
// Qwen corpus's batched decoders.
__device__ __forceinline__ float2 mistral5_expert_group(
    const unsigned char* matrix, int type, int width, int height, long long row, int group,
    int* words
) {
    float low, high;
    if (type != MISTRAL5_TYPE_MXFP4) {
        const long long blocks = row * (width / 256);
        if (type == MISTRAL5_TYPE_IQ3_S)
            iq3s_q8_decode(matrix + blocks * 110, group, words, &low, &high);
        else if (type == MISTRAL5_TYPE_IQ3_XXS)
            iq3xxs_q8_decode(matrix + blocks * 98, group, words, &low, &high);
        else if (type == MISTRAL5_TYPE_IQ2_S)
            iq2s_q8_decode(matrix + blocks * 82, group, words, &low, &high);
        else if (type == MISTRAL5_TYPE_IQ2_XS)
            iq2xs_q8_decode(matrix + blocks * 74, group, words, &low, &high);
        else
            iq2xxs_q8_decode(matrix + blocks * 66, group, words, &low, &high);
        return make_float2(low, high);
    }
    const uint4 packed = *(const uint4*)(matrix + row * (width / 2) + group * 16);
    words[0] = mistral5_e2m1_x4(packed.x & 0xFFFFu);
    words[1] = mistral5_e2m1_x4(packed.x >> 16);
    words[2] = mistral5_e2m1_x4(packed.y & 0xFFFFu);
    words[3] = mistral5_e2m1_x4(packed.y >> 16);
    words[4] = mistral5_e2m1_x4(packed.z & 0xFFFFu);
    words[5] = mistral5_e2m1_x4(packed.z >> 16);
    words[6] = mistral5_e2m1_x4(packed.w & 0xFFFFu);
    words[7] = mistral5_e2m1_x4(packed.w >> 16);
    low = 0.5f * mistral5_e8m0(matrix[(long long)height * (width / 2) + row * (width / 32) + group]);
    return make_float2(low, low);
}

// Value `i` (0 to 31) of a group's words.
__device__ __forceinline__ float mistral5_word_value(const int* words, int i) {
    return (float)(signed char)(words[i >> 2] >> (8 * (i & 3)));
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(

// One expert matrix against one vector, for many (matrix, vector) routes at
// once: a warp per weight row, each thread decoding one 8-lane word at a time.
// `rows_in` and `rows_out` say which row of `input` a route reads and which of
// `output` it writes; null means the route's own number. A matrix of another
// `type` than MXFP4 goes a 32-weight group a thread. A route without a matrix
// (0: the host computes it) is left out. Grid (rows / 8, routes).
//
// The input is read four values at a time, and for the group types from a copy
// in shared memory where the lanes of a warp find theirs side by side. Read
// value by value, 32 lanes 32 values apart touch 32 cache lines a load, and
// those loads were four fifths of the kernel's time.
extern "C" __global__
void mistral5_expert_rows(
    const unsigned long long* matrices, const int* rows_in, const int* rows_out,
    const float* input, float* output, int width, int height, int activate, float clamp, int type
) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
    const int route = blockIdx.y;
    if (row >= height || !matrices[route]) return;
    const float4* x = (const float4*)(
        input + (long long)(rows_in ? rows_in[route] : route) * width);
    float sum = 0.0f;
    if (type != MISTRAL5_TYPE_MXFP4) {
        __shared__ float4 copy[8][128];
        const bool copied = width <= 8 * 128 * 4;
        if (copied) {
            for (int i = threadIdx.x; i < width / 4; i += blockDim.x) copy[i & 7][i >> 3] = x[i];
            __syncthreads();
        }
        const unsigned char* matrix = (const unsigned char*)matrices[route];
        for (int group = lane; group < width / 32; group += 32) {
            int words[8];
            const float2 scale = mistral5_expert_group(matrix, type, width, height, row, group, words);
            float first = 0.0f, second = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 a = copied ? copy[i][group] : x[group * 8 + i];
                const float4 b = copied ? copy[i + 4][group] : x[group * 8 + i + 4];
                first += mistral5_word_value(words, i * 4) * a.x;
                first += mistral5_word_value(words, i * 4 + 1) * a.y;
                first += mistral5_word_value(words, i * 4 + 2) * a.z;
                first += mistral5_word_value(words, i * 4 + 3) * a.w;
                second += mistral5_word_value(words, i * 4 + 16) * b.x;
                second += mistral5_word_value(words, i * 4 + 17) * b.y;
                second += mistral5_word_value(words, i * 4 + 18) * b.z;
                second += mistral5_word_value(words, i * 4 + 19) * b.w;
            }
            sum += first * scale.x + second * scale.y;
        }
    } else {
        const unsigned int* codes = (const unsigned int*)matrices[route];
        const unsigned char* scales = (const unsigned char*)codes + (long long)height * (width / 2);
        codes += (long long)row * (width / 8);
        scales += (long long)row * (width / 32);
        for (int word = lane; word < width / 8; word += 32) {
            const unsigned int code = codes[word];
            float part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float4 at = x[word * 2 + i];
                part += mistral5_e2m1((code >> (i * 16)) & 15u) * at.x;
                part += mistral5_e2m1((code >> (i * 16 + 4)) & 15u) * at.y;
                part += mistral5_e2m1((code >> (i * 16 + 8)) & 15u) * at.z;
                part += mistral5_e2m1((code >> (i * 16 + 12)) & 15u) * at.w;
            }
            sum += part * mistral5_e8m0(scales[word >> 2]);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0)
        output[(long long)(rows_out ? rows_out[route] : route) * height + row] =
            activate ? mistral5_relu2(sum, clamp) : sum;
}

// The same product as a GEMM, for experts many tokens chose: 64 weight rows by
// 64 routes to a block of 256 threads, one 32-lane MX block at a time. Grid
// (rows / 64, tiles); tile m covers `counts[m]` routes from `begins[m]`, all
// of them of the expert at `matrices[m]`.
extern "C" __global__
void mistral5_expert_tile(
    const unsigned long long* matrices, const int* begins, const int* counts,
    const int* rows_in, const int* rows_out, const float* input, float* output,
    int width, int height, int activate, float clamp, int type
) {
    __shared__ float weight_tile[32][64 + 4];
    __shared__ float input_tile[32][64 + 4];
    const int thread = threadIdx.x;
    const int tile = blockIdx.y;
    const int row_base = blockIdx.x * 64;
    const int begin = begins[tile], count = counts[tile];
    const int tx = thread & 15, ty = thread >> 4;
    const int load = thread >> 2, word = thread & 3;
    const unsigned char* matrix = (const unsigned char*)matrices[tile];
    const unsigned int* codes = (const unsigned int*)matrix;
    const unsigned char* scales = matrix + (long long)height * (width / 2);
    const int load_row = row_base + load;
    codes += (long long)load_row * (width / 8);
    scales += (long long)load_row * (width / 32);
    const float* x = load < count
        ? input + (long long)(rows_in ? rows_in[begin + load] : begin + load) * width : 0;
    float sums[4][4] = {};
    for (int group = 0; group < width / 32; ++group) {
        const bool live = load_row < height;
        if (type != MISTRAL5_TYPE_MXFP4) {
            // The four threads of a row each decode the whole group: this
            // kernel only runs where the tensor cores do not.
            int words[8] = {};
            const float2 scales_of = live
                ? mistral5_expert_group(matrix, type, width, height, load_row, group, words)
                : make_float2(0.0f, 0.0f);
            const float scale = word < 2 ? scales_of.x : scales_of.y;
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                weight_tile[word * 8 + i][load] = mistral5_word_value(words, word * 8 + i) * scale;
        } else {
            const unsigned int code = live ? codes[group * 4 + word] : 0u;
            const float scale = live ? mistral5_e8m0(scales[group]) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                weight_tile[word * 8 + i][load] = mistral5_e2m1((code >> (i * 4)) & 15u) * scale;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            input_tile[word * 8 + i][load] = x ? x[group * 32 + word * 8 + i] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    sums[i][j] = fmaf(input_tile[k][ty * 4 + i], weight_tile[k][tx * 4 + j], sums[i][j]);
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int route = begin + ty * 4 + i;
        if (ty * 4 + i >= count) continue;
        float* out = output + (long long)(rows_out ? rows_out[route] : route) * height +
                     row_base + tx * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            if (row_base + tx * 4 + j < height)
                out[j] = activate ? mistral5_relu2(sums[i][j], clamp) : sums[i][j];
    }
}

// What the routed experts add up to for each token: the part the host computed
// plus the device's own routes (`mask`) in rank order, then the RMS norm ahead
// of the projection back to the model width. One block per token.
extern "C" __global__
void mistral5_expert_combine(
    const float* partial, const float* host, const unsigned char* mask,
    const float* weights, const float* gain, float* output, int used, int latent,
    float epsilon
) {
    const long long row = blockIdx.x;
    float* out = output + row * latent;
    float square = 0.0f;
    for (int i = threadIdx.x; i < latent; i += blockDim.x) {
        float sum = host ? host[row * latent + i] : 0.0f;
        for (int k = 0; k < used; ++k)
            if (mask[row * used + k])
                sum += weights[row * used + k] * partial[(row * used + k) * latent + i];
        out[i] = sum;
        square += sum * sum;
    }
    const float scale = rsqrtf(mistral5_block_sum(square) / (float)latent + epsilon);
    for (int i = threadIdx.x; i < latent; i += blockDim.x) out[i] *= scale * gain[i];
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// --- The decode doorbell (DeviceForward::forward_bell) ------------------------

// Splits a decoded token's routes on the device. `table` is the layer's row of
// the residency table: where each expert lies in device memory, 0 when it does
// not. The matrices of those that do go to `ups` and `downs` (0 for the rest),
// `mask` says which they are. The routes, that mask and the latents go to
// mapped host memory, and `host_seq` is bumped last, so that a host polling it
// sees everything it covers. One block of 256 threads; `latent` is a multiple
// of four.
extern "C" __global__
void mistral5_bell_publish(
    const int* ids, const float* weights, const float* latents,
    const unsigned long long* table, unsigned long long* ups, unsigned long long* downs,
    unsigned char* mask, int* host_ids, float* host_weights, unsigned char* host_mask,
    float* host_latents, unsigned int* host_seq, unsigned int* seq,
    const unsigned long long down_offset, int used, int latent, int experts
) {
    for (int i = threadIdx.x; i < latent >> 2; i += blockDim.x)
        ((float4*)host_latents)[i] = ((const float4*)latents)[i];
    const int rank = threadIdx.x;
    const unsigned int target = rank == 0 ? *seq + 1 : 0;
    if (rank < used) {
        const int expert = ids[rank];
        const unsigned long long matrix = expert >= 0 && expert < experts ? table[expert] : 0;
        ups[rank] = matrix;
        downs[rank] = matrix ? matrix + down_offset : 0;
        mask[rank] = matrix != 0;
        host_ids[rank] = expert;
        host_weights[rank] = weights[rank];
        host_mask[rank] = matrix != 0;
    }
    __threadfence_system();
    __syncthreads();
    if (rank == 0) {
        *seq = target;
        *(volatile unsigned int*)host_seq = target;
        __threadfence_system();
    }
}

// The draft block's input: [rms(embedding) | rms(hidden)], each with its own
// gain. Grid (rows), block 256.
extern "C" __global__
void mistral5_draft_input(
    const float* embedding, const float* hidden, const float* embed_gain, const float* hidden_gain,
    float* output, int width, float epsilon
) {
    const long long row = blockIdx.x;
    const float* a = embedding + row * width;
    const float* b = hidden + row * width;
    float* out = output + row * 2 * width;
    float left = 0.0f, right = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        left += a[i] * a[i];
        right += b[i] * b[i];
    }
    left = rsqrtf(mistral5_block_sum(left) / (float)width + epsilon);
    __syncthreads();
    right = rsqrtf(mistral5_block_sum(right) / (float)width + epsilon);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        out[i] = a[i] * left * embed_gain[i];
        out[width + i] = b[i] * right * hidden_gain[i];
    }
}

// x += a + b, `b` may be null. Grid (width / 256), block 256.
extern "C" __global__
void mistral5_draft_add(float* x, const float* a, const float* b, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) x[i] += a[i] + (b ? b[i] : 0.0f);
}

// Waits until the host has answered the last ring, then copies its sums over,
// four values a thread: each turn of the loop is a round trip to host memory.
extern "C" __global__
void mistral5_bell_wait(
    const unsigned int* flag, const unsigned int* seq, const float* sums, float* out, int latent
) {
    if (threadIdx.x == 0) {
        const unsigned int target = *seq;
        while ((int)(*(volatile const unsigned int*)flag - target) < 0) {
        }
    }
    __syncthreads();
    __threadfence();
    for (int i = threadIdx.x; i < latent >> 2; i += blockDim.x) {
#if defined(__CUDA_ARCH__)
        ((float4*)out)[i] = __ldcv((const float4*)sums + i);
#else
        const volatile float* from = sums + (long long)i * 4;
        ((float4*)out)[i] = make_float4(from[0], from[1], from[2], from[3]);
#endif
    }
}

// Changes `count` entries of the residency table.
extern "C" __global__
void mistral5_bell_apply(
    unsigned long long* table, const int* keys, const unsigned long long* matrices, int count
) {
    for (int i = threadIdx.x; i < count; i += blockDim.x) table[keys[i]] = matrices[i];
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// --- Experts many tokens chose, on the tensor cores ------------------------------

#define MISTRAL5_MMQ_ROWS 128
// The int8 product of expert matrices with Q8 activation rows: 128 weight
// rows by SLOTS route slots to a block of 256 threads, one m16n8k32 MMA per MX
// block, in the layout and fragments of the corpus's routed MMQ.
//
// Tile m is slots [SLOTS m, SLOTS m + SLOTS), all of the expert at
// `matrices[m]` in the device's planar layout (codes, then a scale per 32).
// `slot_routes` holds a slot's route, or -1 for the padding that ends an
// expert's last tile. A slot reads activation row route / `used` when `used`
// > 0 (the chunk's tokens), its own number otherwise; it writes output row
// route when `scatter` is set, its own number otherwise, and padding writes
// nothing. Grid (height / 128, tiles). A wider tile reads each weight tile
// for more routes; every output sums in the same order at any width.
//
// With `q8` set the outputs go on as the down projection's input instead:
// clamped squared ReLU and Q8 blocks of 32 (int8 values, a half scale), as
// mistral5_activate_q8 makes them. A warp's 32 rows are one block of every
// slot it holds, spread over the eight lanes that share `slot`.
template <int SLOTS>
__device__ __forceinline__ void mistral5_expert_mmq_t(
    const unsigned long long* matrices, const int* slot_routes, const signed char* vectors,
    const __half* vector_scales, float* outputs, int width, int height, int used, int scatter,
    signed char* q8, __half* q8_scales, float clamp, int type,
    int4 (*w_units)[FLYWEIGHT_MMQ_ROW_UNITS], float2 (*w_scale)[FLYWEIGHT_MMQ_GROUPS],
    int4 (*a_units)[FLYWEIGHT_MMQ_ROW_UNITS], float (*a_scale)[FLYWEIGHT_MMQ_GROUPS], int* slot_row
) {
    constexpr int FRAGS = SLOTS / 16;   // 8-slot MMA columns per warp
    const int row_base = blockIdx.x * MISTRAL5_MMQ_ROWS;
    const int tile = blockIdx.y;
    if (row_base >= height) return;
    const int slot_base = tile * SLOTS;
    const unsigned char* matrix = (const unsigned char*)matrices[tile];
    const int groups = width / 32;
    const bool split = mistral5_split_scales(type);
    for (int t = threadIdx.x; t < SLOTS; t += blockDim.x) {
        const int route = slot_routes[slot_base + t];
        slot_row[t] = route < 0 ? -1 : (used > 0 ? route / used : slot_base + t);
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_row = (warp >> 1) * 32, warp_slot = (warp & 1) * (SLOTS / 2);
    const int quad = lane >> 2, slot = lane & 3;
    float acc[2][FRAGS][4];
    #pragma unroll
    for (int rf = 0; rf < 2; ++rf)
        #pragma unroll
        for (int tf = 0; tf < FRAGS; ++tf)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[rf][tf][i] = 0.0f;
    for (int base = 0; base < groups; base += FLYWEIGHT_MMQ_GROUPS) {
        __syncthreads();
        for (int i = threadIdx.x; i < MISTRAL5_MMQ_ROWS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {
            const int r = i / FLYWEIGHT_MMQ_GROUPS, g = i % FLYWEIGHT_MMQ_GROUPS;
            int* decoded = (int*)&w_units[r][g * 2];
            float2 d = make_float2(0.0f, 0.0f);
            if (row_base + r < height && base + g < groups) {
                d = mistral5_expert_group(matrix, type, width, height, row_base + r, base + g, decoded);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) decoded[k] = 0;
            }
            w_scale[r][g] = d;
        }
        for (int i = threadIdx.x; i < SLOTS * FLYWEIGHT_MMQ_GROUPS; i += blockDim.x) {
            const int t = i / FLYWEIGHT_MMQ_GROUPS, g = i % FLYWEIGHT_MMQ_GROUPS;
            const int row = slot_row[t];
            if (row >= 0 && base + g < groups) {
                const int4* source = (const int4*)(vectors + (long long)row * width + (base + g) * 32);
                a_units[t][g * 2] = source[0];
                a_units[t][g * 2 + 1] = source[1];
                a_scale[t][g] = __half2float(vector_scales[(long long)row * groups + base + g]);
            } else {
                a_units[t][g * 2] = make_int4(0, 0, 0, 0);
                a_units[t][g * 2 + 1] = make_int4(0, 0, 0, 0);
                a_scale[t][g] = 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < FLYWEIGHT_MMQ_GROUPS; ++g) {
            int a_low[FRAGS], a_high[FRAGS];
            float a_s0[FRAGS], a_s1[FRAGS];
            #pragma unroll
            for (int tf = 0; tf < FRAGS; ++tf) {
                const int tb = warp_slot + tf * 8;
                a_low[tf] = ((const int*)&a_units[tb + quad][g * 2])[slot];
                a_high[tf] = ((const int*)&a_units[tb + quad][g * 2 + 1])[slot];
                a_s0[tf] = a_scale[tb + slot * 2][g];
                a_s1[tf] = a_scale[tb + slot * 2 + 1][g];
            }
            #pragma unroll
            for (int rf = 0; rf < 2; ++rf) {
                const int rb = warp_row + rf * 16;
                int frag_low[2], frag_high[2];
                ldmatrix_x2_b16(frag_low, &w_units[rb + (lane & 15)][g * 2]);
                ldmatrix_x2_b16(frag_high, &w_units[rb + (lane & 15)][g * 2 + 1]);
                const float2 w0 = w_scale[rb + quad][g], w1 = w_scale[rb + quad + 8][g];
                #pragma unroll
                for (int tf = 0; tf < FRAGS; ++tf) {
                    int dot[4] = {0, 0, 0, 0};
                    // Halves under scales of their own take a product each.
                    mma_m16n8k32_s8(dot, frag_low, frag_high, a_low[tf], split ? 0 : a_high[tf]);
                    #pragma unroll
                    for (int item = 0; item < 4; ++item)
                        acc[rf][tf][item] += (float)dot[item] * (item < 2 ? w0.x : w1.x) *
                                             ((item & 1) ? a_s1[tf] : a_s0[tf]);
                    if (split) {
                        int rest[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(rest, frag_low, frag_high, 0, a_high[tf]);
                        #pragma unroll
                        for (int item = 0; item < 4; ++item)
                            acc[rf][tf][item] += (float)rest[item] * (item < 2 ? w0.y : w1.y) *
                                                 ((item & 1) ? a_s1[tf] : a_s0[tf]);
                    }
                }
            }
        }
    }
    if (q8) {
        // Rows past `height` would join a block: the host only asks for this
        // when height is a multiple of 32.
        const int group = (row_base + warp_row) >> 5;
        if (row_base + warp_row >= height) return;
        #pragma unroll
        for (int tf = 0; tf < FRAGS; ++tf)
            #pragma unroll
            for (int column = 0; column < 2; ++column) {
                float value[4];
                float maximum = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    value[k] = mistral5_relu2(acc[k >> 1][tf][(k & 1) * 2 + column], clamp);
                    maximum = fmaxf(maximum, value[k]);
                }
                #pragma unroll
                for (int offset = 4; offset < 32; offset <<= 1)
                    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
                const int t = slot_base + warp_slot + tf * 8 + slot * 2 + column;
                if (slot_routes[t] < 0) continue;
                const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
                signed char* out = q8 + (long long)t * height + row_base + warp_row + quad;
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    out[(k >> 1) * 16 + (k & 1) * 8] =
                        (signed char)max(-127, min(127, __float2int_rn(value[k] / scale)));
                if (quad == 0) q8_scales[(long long)t * (height / 32) + group] = __float2half(scale);
            }
        return;
    }
    #pragma unroll
    for (int rf = 0; rf < 2; ++rf)
        #pragma unroll
        for (int tf = 0; tf < FRAGS; ++tf)
            #pragma unroll
            for (int item = 0; item < 4; ++item) {
                const int r = row_base + warp_row + rf * 16 + (item < 2 ? quad : quad + 8);
                const int t = warp_slot + tf * 8 + slot * 2 + (item & 1);
                const int route = slot_routes[slot_base + t];
                if (r < height && route >= 0)
                    outputs[(long long)(scatter ? route : slot_base + t) * height + r] = acc[rf][tf][item];
            }
}

#define MISTRAL5_EXPERT_MMQ(NAME, SLOTS)                                                        \
extern "C" __global__ __launch_bounds__(256, 1)                                                 \
void NAME(                                                                                      \
    const unsigned long long* matrices, const int* slot_routes, const signed char* vectors,    \
    const __half* vector_scales, float* outputs, int width, int height, int used, int scatter,  \
    signed char* q8, __half* q8_scales, float clamp, int type                                  \
) {                                                                                             \
    __shared__ int4 w_units[MISTRAL5_MMQ_ROWS][FLYWEIGHT_MMQ_ROW_UNITS];                        \
    __shared__ float2 w_scale[MISTRAL5_MMQ_ROWS][FLYWEIGHT_MMQ_GROUPS];                         \
    __shared__ int4 a_units[SLOTS][FLYWEIGHT_MMQ_ROW_UNITS];                                    \
    __shared__ float a_scale[SLOTS][FLYWEIGHT_MMQ_GROUPS];                                      \
    __shared__ int slot_row[SLOTS];                                                             \
    mistral5_expert_mmq_t<SLOTS>(matrices, slot_routes, vectors, vector_scales, outputs, width, \
                                 height, used, scatter, q8, q8_scales, clamp, type, w_units,    \
                                 w_scale,                                                       \
                                 a_units, a_scale,                                              \
                                 slot_row);                                                     \
}
MISTRAL5_EXPERT_MMQ(mistral5_expert_mmq, 32)
MISTRAL5_EXPERT_MMQ(mistral5_expert_mmq64, 64)
MISTRAL5_EXPERT_MMQ(mistral5_expert_mmq128, 128)
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// --- Experts many tokens chose, on the block-scaled tensor cores -------------
// (mma.m16n8k32 kind::mxf8f6f4, sm_120a / sm_121a only: elsewhere these
// kernels do not exist and the int8 MMQ above runs.)
//
// The expert's MXFP4 blocks go in as they are stored and the activations as
// MXFP8 (E4M3 values, a power-of-two scale per 32: what the model was
// trained with), and the hardware applies both scales: no per-output scale
// work, which is what held the int8 kernel to a sixth of the tensor cores'
// rate. Same tables, grid and slot rules as mistral5_expert_mmq_t; the
// activations are E4M3 bytes [row][width] and UE8M0 scales [row][width / 32],
// and `mx` set makes the outputs the down projection's MXFP8 input (clamped
// squared ReLU) instead of floats. Width and height are multiples of 128.
//
// 256 threads: two warps over the slots and four over 128 weight rows, a warp
// SLOTS / 2 slots x 32 rows. K moves 128 values a stage through a three-stage
// cp.async ring.
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MISTRAL5_MX_STAGES 3
#define MISTRAL5_MX_A_PITCH 144
#define MISTRAL5_MX_B_PITCH 80

__device__ __forceinline__ void mistral5_mx_cp16(void* destination, const void* source) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"((unsigned)__cvta_generic_to_shared(destination)), "l"(source));
}
__device__ __forceinline__ void mistral5_mx_cp4(void* destination, const void* source) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :: "r"((unsigned)__cvta_generic_to_shared(destination)), "l"(source));
}

// Four E2M1 codes (a u16's nibbles, lowest first) in the byte containers
// kind::mxf8f6f4 reads them from: bits 5-2 of each byte.
__device__ __forceinline__ unsigned mistral5_e2m1_containers(unsigned codes) {
    const unsigned low = codes & 0x0F0Fu, high = (codes >> 4) & 0x0F0Fu;
    return __byte_perm(low, high, 0x5140) << 2;
}

__device__ __forceinline__ void mistral5_mx_mma(float* c, const unsigned* a, unsigned b0, unsigned b1,
                                               unsigned scale_a, unsigned scale_b) {
    const unsigned short zero = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
        ".f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(scale_a), "h"(zero), "h"(zero), "r"(scale_b), "h"(zero), "h"(zero));
}

// The MX scale of a block whose largest magnitude is `largest`: the smallest
// power of two that keeps every value within E4M3's 448, as its UE8M0 byte.
__device__ __forceinline__ int mistral5_mx_exponent(float largest) {
    if (!(largest > 0.0f)) return 0;
    const int e = (int)ceilf(log2f(largest / 448.0f));
    return max(-127, min(127, e));
}
__device__ __forceinline__ unsigned short mistral5_e4m3x2(float low, float high) {
    unsigned short out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(high), "f"(low));
    return out;
}

template <int SLOTS>
__device__ __forceinline__ void mistral5_expert_mx_t(
    const unsigned long long* matrices, const int* slot_routes, const unsigned char* vectors,
    const unsigned char* vector_scales, float* outputs, int width, int height, int used, int scatter,
    unsigned char* mx, unsigned char* mx_scales, float clamp, unsigned char* stages, int* slot_row
) {
    constexpr int MT = SLOTS / 32;
    constexpr int A_BYTES = SLOTS * MISTRAL5_MX_A_PITCH, A_SCALES = SLOTS * 4;
    constexpr int B_BYTES = MISTRAL5_MMQ_ROWS * MISTRAL5_MX_B_PITCH;
    constexpr int STAGE = A_BYTES + A_SCALES + B_BYTES + MISTRAL5_MMQ_ROWS * 4;
    const int row_base = blockIdx.x * MISTRAL5_MMQ_ROWS;
    const int tile = blockIdx.y;
    if (row_base >= height) return;
    const int slot_base = tile * SLOTS;
    const unsigned char* codes = (const unsigned char*)matrices[tile];
    const int groups = width / 32, code_stride = width / 2;
    const unsigned char* scales = codes + (long long)height * code_stride;
    for (int t = threadIdx.x; t < SLOTS; t += blockDim.x) {
        const int route = slot_routes[slot_base + t];
        slot_row[t] = route < 0 ? -1 : (used > 0 ? route / used : slot_base + t);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const int group = lane >> 2, tig = lane & 3;
    const int k_tiles = width / 128;
    auto load_stage = [&](int stage, int k_tile) {
        unsigned char* a = stages + stage * STAGE;
        unsigned char* a_scales = a + A_BYTES;
        unsigned char* b = a_scales + A_SCALES;
        unsigned char* b_scales = b + B_BYTES;
        for (int i = threadIdx.x; i < SLOTS * 8; i += blockDim.x) {
            const int t = i >> 3, piece = i & 7;
            const int row = slot_row[t];
            unsigned char* to = a + t * MISTRAL5_MX_A_PITCH + piece * 16;
            if (row >= 0) mistral5_mx_cp16(to, vectors + (long long)row * width + k_tile * 128 + piece * 16);
            else *(uint4*)to = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int t = threadIdx.x; t < SLOTS; t += blockDim.x) {
            const int row = slot_row[t];
            if (row >= 0) mistral5_mx_cp4(a_scales + t * 4, vector_scales + (long long)row * groups + k_tile * 4);
            else *(unsigned*)(a_scales + t * 4) = 0u;
        }
        for (int i = threadIdx.x; i < MISTRAL5_MMQ_ROWS * 4; i += blockDim.x) {
            const int r = i >> 2, piece = i & 3;
            mistral5_mx_cp16(b + r * MISTRAL5_MX_B_PITCH + piece * 16,
                             codes + (long long)(row_base + r) * code_stride + k_tile * 64 + piece * 16);
        }
        for (int r = threadIdx.x; r < MISTRAL5_MMQ_ROWS; r += blockDim.x)
            mistral5_mx_cp4(b_scales + r * 4, scales + (long long)(row_base + r) * groups + k_tile * 4);
    };
    float acc[MT][4][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][r][i] = 0.0f;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_column = (lane >> 4) << 4;
    const int scale_row = ((lane & 1) << 3) | (lane >> 2);
    #pragma unroll
    for (int s = 0; s < MISTRAL5_MX_STAGES - 1; ++s) {
        if (s < k_tiles) load_stage(s, s);
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(MISTRAL5_MX_STAGES - 2));
        __syncthreads();
        const int next = k_tile + MISTRAL5_MX_STAGES - 1;
        if (next < k_tiles) load_stage(next % MISTRAL5_MX_STAGES, next);
        asm volatile("cp.async.commit_group;\n" ::);
        const unsigned char* a = stages + (k_tile % MISTRAL5_MX_STAGES) * STAGE;
        const unsigned char* a_scales = a + A_BYTES;
        const unsigned char* b = a_scales + A_SCALES;
        const unsigned char* b_scales = b + B_BYTES;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            unsigned b0[4], b1[4], b_scale[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int n = warp_n * 32 + r * 8 + group;
                const unsigned char* block = b + n * MISTRAL5_MX_B_PITCH + step * 16;
                b0[r] = mistral5_e2m1_containers(*(const unsigned short*)(block + 2 * tig));
                b1[r] = mistral5_e2m1_containers(*(const unsigned short*)(block + 8 + 2 * tig));
                b_scale[r] = b_scales[n * 4 + step];
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int row = warp_m * (SLOTS / 2) + mt * 16;
                unsigned frag[4];
                const unsigned address = (unsigned)__cvta_generic_to_shared(
                    a + (row + a_row) * MISTRAL5_MX_A_PITCH + step * 32 + a_column);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3]) : "r"(address));
                const unsigned a_scale = a_scales[(row + scale_row) * 4 + step];
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    mistral5_mx_mma(acc[mt][r], frag, b0[r], b1[r], a_scale, b_scale[r]);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = warp_m * (SLOTS / 2) + mt * 16 + group + 8 * h;
            const int route = slot_routes[slot_base + t];
            if (mx) {
                // The warp's 32 rows are one MX block of this slot, spread
                // over the four lanes that share `group`.
                float value[8];
                float largest = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        value[r * 2 + c] = mistral5_relu2(acc[mt][r][2 * h + c], clamp);
                        largest = fmaxf(largest, value[r * 2 + c]);
                    }
                largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, 1));
                largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, 2));
                if (route < 0) continue;
                const int e = mistral5_mx_exponent(largest);
                const float inverse = exp2f((float)-e);
                unsigned char* out = mx + (long long)(slot_base + t) * height + row_base + warp_n * 32;
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    *(unsigned short*)(out + r * 8 + tig * 2) =
                        mistral5_e4m3x2(value[r * 2] * inverse, value[r * 2 + 1] * inverse);
                if (tig == 0)
                    mx_scales[(long long)(slot_base + t) * (height / 32) + (row_base + warp_n * 32) / 32] =
                        (unsigned char)(e + 127);
                continue;
            }
            if (route < 0) continue;
            float* out = outputs + (long long)(scatter ? route : slot_base + t) * height + row_base + warp_n * 32;
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                *(float2*)(out + r * 8 + tig * 2) = make_float2(acc[mt][r][2 * h], acc[mt][r][2 * h + 1]);
        }
}

#define MISTRAL5_EXPERT_MX(NAME, SLOTS)                                                         \
extern "C" __global__ __launch_bounds__(256, 1)                                                 \
void NAME(                                                                                      \
    const unsigned long long* matrices, const int* slot_routes, const unsigned char* vectors,  \
    const unsigned char* vector_scales, float* outputs, int width, int height, int used,       \
    int scatter, unsigned char* mx, unsigned char* mx_scales, float clamp                      \
) {                                                                                             \
    extern __shared__ __align__(16) unsigned char mistral5_mx_stages[];                         \
    __shared__ int slot_row[SLOTS];                                                             \
    mistral5_expert_mx_t<SLOTS>(matrices, slot_routes, vectors, vector_scales, outputs, width,  \
                                height, used, scatter, mx, mx_scales, clamp,                    \
                                mistral5_mx_stages, slot_row);                                  \
}
MISTRAL5_EXPERT_MX(mistral5_expert_mx, 32)
MISTRAL5_EXPERT_MX(mistral5_expert_mx64, 64)
MISTRAL5_EXPERT_MX(mistral5_expert_mx128, 128)

// Rows of floats as MXFP8 blocks of 32 (E4M3 bytes, a UE8M0 scale each): a
// warp a block. Grid (width / 256, rows), 256 threads.
extern "C" __global__ __launch_bounds__(256)
void mistral5_quantize_mx8_rows(const float* input, unsigned char* out, unsigned char* out_scales,
                                int width) {
    const int row = blockIdx.y;
    const int column = blockIdx.x * 256 + threadIdx.x;
    const bool live = column < width;
    const float value = live ? input[(long long)row * width + column] : 0.0f;
    float largest = fabsf(value);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
    const int e = mistral5_mx_exponent(largest);
    const float scaled = value * exp2f((float)-e);
    // Pairs: the even lane stores both bytes.
    const float neighbour = __shfl_down_sync(0xffffffffu, scaled, 1);
    if (live && (threadIdx.x & 1) == 0)
        *(unsigned short*)(out + (long long)row * width + column) = mistral5_e4m3x2(scaled, neighbour);
    if (live && (threadIdx.x & 31) == 0)
        out_scales[(long long)row * (width / 32) + column / 32] = (unsigned char)(e + 127);
}
#endif

// The clamped squared ReLU of each row, quantized to Q8 blocks for the down
// projection: int8 values and a half scale per 32. Grid (width / 256, rows).
extern "C" __global__
void mistral5_activate_q8(
    const float* input, signed char* output, __half* scales, int width, float clamp
) {
    const int lane = threadIdx.x & 31;
    const int block32 = blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
    const long long row = blockIdx.y;
    const int index = block32 * 32 + lane;
    const float value = index < width ? mistral5_relu2(input[row * width + index], clamp) : 0.0f;
    float maximum = value;   // never negative
    for (int offset = 16; offset > 0; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
    maximum = __shfl_sync(0xffffffffu, maximum, 0);
    const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
    if (index >= width) return;
    if (lane == 0) scales[row * (width / 32) + block32] = __float2half(scale);
    output[row * width + index] = (signed char)max(-127, min(127, __float2int_rn(value / scale)));
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// --- One token through a Q8_0 matrix --------------------------------------------

// output[r] = dot(row r, vector), the vector kept in float. A warp per row and
// four lanes to a 34-byte block, eight codes each: the block's scale is read
// once rather than once per code, and the warp's loads cover 272 bytes of the
// row in a single sweep. Codes come in 16-bit words because a block leaves
// them only 2-byte aligned. Grid rows / 8, 256 threads.
// Block b of a Q8_0 row: its scale and this lane's eight codes (part 0-3) as
// four 16-bit words. Split rows (Mistral 5's dense weights where q80_q8_gemm_split
// runs) hold the row's quants first, then its scales.
template <bool kSplit>
__device__ __forceinline__ float mistral5_q8_block(const unsigned char* data, int inputs, int b,
                                                   int part, unsigned int* c) {
    if (kSplit) {
        const uint2 codes = *(const uint2*)(data + b * 32 + part * 8);
        c[0] = codes.x & 0xffffu; c[1] = codes.x >> 16; c[2] = codes.y & 0xffffu; c[3] = codes.y >> 16;
        return __half2float(__ushort_as_half(*(const unsigned short*)(data + inputs + b * 2)));
    }
    const unsigned char* block = data + b * 34;
    const unsigned short* codes = (const unsigned short*)(block + 2 + part * 8);
    c[0] = codes[0]; c[1] = codes[1]; c[2] = codes[2]; c[3] = codes[3];
    return __half2float(__ushort_as_half(*(const unsigned short*)block));
}

template <bool kSplit>
__device__ __forceinline__ void mistral5_q8_matvec_body(
    const unsigned char* packed, const float* vector, float* output, int inputs, int outputs
) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
    if (row >= outputs) return;
    const int blocks = inputs >> 5, part = lane & 3;
    const unsigned char* data = packed + (long long)row * blocks * 34;
    float sum = 0.0f;
    for (int b = lane >> 2; b < blocks; b += 8) {
        unsigned int c[4];
        const float scale = mistral5_q8_block<kSplit>(data, inputs, b, part, c);
        const float4* x = (const float4*)(vector + b * 32 + part * 8);
        const float4 low = __ldg(x), high = __ldg(x + 1);
        const unsigned int c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3];
        float part_sum = (float)(signed char)(c0 & 255u) * low.x;
        part_sum = fmaf((float)(signed char)(c0 >> 8), low.y, part_sum);
        part_sum = fmaf((float)(signed char)(c1 & 255u), low.z, part_sum);
        part_sum = fmaf((float)(signed char)(c1 >> 8), low.w, part_sum);
        part_sum = fmaf((float)(signed char)(c2 & 255u), high.x, part_sum);
        part_sum = fmaf((float)(signed char)(c2 >> 8), high.y, part_sum);
        part_sum = fmaf((float)(signed char)(c3 & 255u), high.z, part_sum);
        part_sum = fmaf((float)(signed char)(c3 >> 8), high.w, part_sum);
        sum = fmaf(part_sum, scale, sum);
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0) output[row] = sum;
}
extern "C" __global__
void mistral5_q8_matvec(
    const unsigned char* packed, const float* vector, float* output, int inputs, int outputs
) {
    mistral5_q8_matvec_body<false>(packed, vector, output, inputs, outputs);
}
extern "C" __global__
void mistral5_q8_matvec_split(
    const unsigned char* packed, const float* vector, float* output, int inputs, int outputs
) {
    mistral5_q8_matvec_body<true>(packed, vector, output, inputs, outputs);
}

// mistral5_q8_matvec over up to 8 rows: each weight block is read once for
// all of them. A row's sum takes exactly the one-row kernel's steps, so a
// few rows (a draft's verification) give the logits one-token decode does.
template <bool kSplit>
__device__ __forceinline__ void mistral5_q8_matvec_rows_body(
    const unsigned char* packed, const float* vectors, float* output, int inputs, int outputs,
    int rows
) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
    if (row >= outputs) return;
    const int blocks = inputs >> 5, part = lane & 3;
    const unsigned char* data = packed + (long long)row * blocks * 34;
    float sum[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) sum[r] = 0.0f;
    for (int b = lane >> 2; b < blocks; b += 8) {
        unsigned int c[4];
        const float scale = mistral5_q8_block<kSplit>(data, inputs, b, part, c);
        const unsigned int c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3];
        const float w0 = (float)(signed char)(c0 & 255u), w1 = (float)(signed char)(c0 >> 8);
        const float w2 = (float)(signed char)(c1 & 255u), w3 = (float)(signed char)(c1 >> 8);
        const float w4 = (float)(signed char)(c2 & 255u), w5 = (float)(signed char)(c2 >> 8);
        const float w6 = (float)(signed char)(c3 & 255u), w7 = (float)(signed char)(c3 >> 8);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r >= rows) break;
            const float4* x = (const float4*)(vectors + (long long)r * inputs + b * 32 + part * 8);
            const float4 low = __ldg(x), high = __ldg(x + 1);
            float part_sum = w0 * low.x;
            part_sum = fmaf(w1, low.y, part_sum);
            part_sum = fmaf(w2, low.z, part_sum);
            part_sum = fmaf(w3, low.w, part_sum);
            part_sum = fmaf(w4, high.x, part_sum);
            part_sum = fmaf(w5, high.y, part_sum);
            part_sum = fmaf(w6, high.z, part_sum);
            part_sum = fmaf(w7, high.w, part_sum);
            sum[r] = fmaf(part_sum, scale, sum[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r >= rows) break;
        float s = sum[r];
        for (int offset = 16; offset > 0; offset >>= 1)
            s += __shfl_down_sync(0xffffffffu, s, offset);
        if (lane == 0) output[(long long)r * outputs + row] = s;
    }
}
extern "C" __global__ __launch_bounds__(256)
void mistral5_q8_matvec_rows(
    const unsigned char* packed, const float* vectors, float* output, int inputs, int outputs,
    int rows
) {
    mistral5_q8_matvec_rows_body<false>(packed, vectors, output, inputs, outputs, rows);
}
extern "C" __global__ __launch_bounds__(256)
void mistral5_q8_matvec_rows_split(
    const unsigned char* packed, const float* vectors, float* output, int inputs, int outputs,
    int rows
) {
    mistral5_q8_matvec_rows_body<true>(packed, vectors, output, inputs, outputs, rows);
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// ---- The vision tower (v2_mistral5_vision.inc) -------------------------------
// Pixtral's design. Two forms of each step: bf16 rows in the tensor-core
// GEMM's fragment slot order (diff_channel_slot, 16-column blocks), and plain
// f32 rows for the tiled GEMM that runs where there are no tensor cores (and
// on the CPU backend). `packed` picks the bf16 output, else `plain` is written.

__device__ __forceinline__ void mistral5_vision_store(unsigned short* packed, float* plain,
                                                     long long row_start, int column, float value) {
    if (packed) packed[row_start + (column & ~15) + diff_channel_slot(column & 15)] = diff_f32_to_bf16(value);
    else plain[row_start + column] = value;
}

// pixels [height][width][3] -> one row per patch, row-major over the patch
// grid; column (c * patch + y) * patch + x, as patch_conv's [out][c][y][x]
// flattens. Zero past 3 * patch^2, up to `stride` columns.
extern "C" __global__
void mistral5_vision_patches(const float* pixels, unsigned short* packed, float* plain,
                             const int height, const int width, const int patch, const int stride) {
    const int cols = width / patch, area = patch * patch;
    const long long total = (long long)(height / patch) * cols * stride;
    for (long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x; index < total;
         index += (long long)blockDim.x * gridDim.x) {
        const int k = (int)(index % stride);
        const long long p = index / stride;
        float value = 0.0f;
        if (k < 3 * area) {
            const int c = k / area, y = (k % area) / patch, x = k % patch;
            const int py = (int)(p / cols), px = (int)(p % cols);
            value = pixels[(((long long)py * patch + y) * width + px * patch + x) * 3 + c];
        }
        mistral5_vision_store(packed, plain, p * stride, k, value);
    }
}

// RMS norm of one row per block: x [rows][width] -> out, f32 or packed bf16.
extern "C" __global__
void mistral5_vision_norm(const float* x, const float* weight, unsigned short* packed, float* plain,
                          const int width, const float epsilon) {
    const long long start = (long long)blockIdx.x * width;
    float partial = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) partial += x[start + c] * x[start + c];
    partial = block_reduce_sum(partial);
    __shared__ float inverse;
    if (threadIdx.x == 0) inverse = rsqrtf(partial / (float)width + epsilon);
    __syncthreads();
    for (int c = threadIdx.x; c < width; c += blockDim.x)
        mistral5_vision_store(packed, plain, start, c, x[start + c] * inverse * weight[c]);
}

// Pixtral's 2D rope on a head's pair (2i, 2i + 1): the first 32 pairs turn
// with the patch's row, the rest with its column, at frequencies
// theta^(-2j/128) for j = 2i, and j = 2(i - 32) + 1 respectively.
__device__ __forceinline__ void mistral5_vision_rotate(float& a, float& b, int i, int row, int cols,
                                                      float theta) {
    const int j = i < 32 ? 2 * i : 2 * (i - 32) + 1;
    const int position = i < 32 ? row / cols : row % cols;
    const float angle = (float)position * powf(theta, -(float)(2 * j) / 128.0f);
    const float c = cosf(angle), s = sinf(angle);
    const float x = a * c - b * s, y = a * s + b * c;
    a = x; b = y;
}

// qkv [rows][3 * heads * 128] -> q, k, v as diff_flash_attention_bf16 reads
// them ([heads][rows][128] bf16), q and k rotated, q scaled by `q_scale`.
extern "C" __global__
void mistral5_vision_pack_qkv(const float* qkv, unsigned short* q, unsigned short* k, unsigned short* v,
                              const int rows, const int cols, const int heads, const float q_scale,
                              const float theta) {
    const long long per = (long long)heads * rows * 64;
    for (long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x; index < 3 * per;
         index += (long long)blockDim.x * gridDim.x) {
        const int section = (int)(index / per);
        const long long local = index % per;
        const int i = (int)(local % 64);
        const int row = (int)((local / 64) % rows), head = (int)(local / 64 / rows);
        const float* source = qkv + (long long)row * 3 * heads * 128 + section * heads * 128 + head * 128 + 2 * i;
        float a = source[0], b = source[1];
        if (section < 2) mistral5_vision_rotate(a, b, i, row, cols, theta);
        if (section == 0) { a *= q_scale; b *= q_scale; }
        unsigned short* out = (section == 0 ? q : section == 1 ? k : v) + ((long long)head * rows + row) * 128 + 2 * i;
        out[0] = diff_f32_to_bf16(a);
        out[1] = diff_f32_to_bf16(b);
    }
}

// The same rotation in place on f32 q and k, for diff_attention_rows.
extern "C" __global__
void mistral5_vision_rope(float* qkv, const int rows, const int cols, const int heads, const float theta) {
    const long long per = (long long)heads * rows * 64;
    for (long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x; index < 2 * per;
         index += (long long)blockDim.x * gridDim.x) {
        const int section = (int)(index / per);
        const long long local = index % per;
        const int i = (int)(local % 64);
        const int row = (int)((local / 64) % rows), head = (int)(local / 64 / rows);
        float* pair = qkv + (long long)row * 3 * heads * 128 + section * heads * 128 + head * 128 + 2 * i;
        mistral5_vision_rotate(pair[0], pair[1], i, row, cols, theta);
    }
}

// 2x2 patch merging as torch's unfold orders it: merged token t (row-major
// over the halved grid) is the row c * 4 + (y * 2 + x) for channel c of the
// patch at offset (y, x) in its window.
extern "C" __global__
void mistral5_vision_merge(const float* x, unsigned short* packed, float* plain, const int rows,
                           const int cols, const int width) {
    const int merged_cols = cols / 2, merged_width = 4 * width;
    const long long total = (long long)(rows / 2) * merged_cols * merged_width;
    for (long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x; index < total;
         index += (long long)blockDim.x * gridDim.x) {
        const int column = (int)(index % merged_width);
        const long long t = index / merged_width;
        const int c = column >> 2, offset = column & 3;
        const int py = (int)(t / merged_cols) * 2 + (offset >> 1), px = (int)(t % merged_cols) * 2 + (offset & 1);
        mistral5_vision_store(packed, plain, t * merged_width, column,
                              x[((long long)py * cols + px) * width + c]);
    }
}

// output[rows][out] (=, or += when `accumulate`) input[rows][in] x W^T, both
// bf16 in fragment slot order, W as [out][in]. diff_q8_bf16_gemm's tiling:
// 128 x 128 per 256-thread block, k in slabs of 64, the next slab fetched
// while this one multiplies. `input_size` must be a multiple of 64.
// Grid: (ceil(out / 128), ceil(rows / 128)).
extern "C" __global__ __launch_bounds__(256)
void mistral5_vision_gemm(const unsigned short* matrix, const unsigned short* input, float* output,
                          const int input_size, const int output_size, const int rows,
                          const int accumulate) {
    __shared__ uint4 a4[128][9];
    __shared__ uint4 b4[128][9];
    unsigned short (*a_tile)[72] = (unsigned short (*)[72])a4;
    unsigned short (*b_tile)[72] = (unsigned short (*)[72])b4;
    const int row_base = blockIdx.y * 128, col_base = blockIdx.x * 128;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int quad = lane >> 2, pair = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    float acc[2][8][4];
    for (int m = 0; m < 2; ++m) for (int n = 0; n < 8; ++n) for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;
    uint4 a_next[4], b_next[4];
    auto fetch = [&](int slab) {
        for (int i = 0; i < 4; ++i) {
            const int index = threadIdx.x + i * 256;
            const int r = index >> 3, c = (index & 7) * 8;
            const int row = row_base + r, n = col_base + r;
            a_next[i] = row < rows ? *(const uint4*)(input + (long long)row * input_size + slab * 64 + c)
                                   : make_uint4(0u, 0u, 0u, 0u);
            b_next[i] = n < output_size ? *(const uint4*)(matrix + (long long)n * input_size + slab * 64 + c)
                                        : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    const int slabs = input_size >> 6;
    fetch(0);
    for (int slab = 0; slab < slabs; ++slab) {
        for (int i = 0; i < 4; ++i) {
            const int index = threadIdx.x + i * 256;
            a4[index >> 3][index & 7] = a_next[i];
            b4[index >> 3][index & 7] = b_next[i];
        }
        __syncthreads();
        if (slab + 1 < slabs) fetch(slab + 1);
        for (int ks = 0; ks < 4; ++ks) {
            unsigned int a[2][4];
            for (int m = 0; m < 2; ++m) {
                const int r = wm * 32 + m * 16 + quad, k = ks * 16 + pair * 4;
                const uint2 low = *(const uint2*)&a_tile[r][k];
                const uint2 high = *(const uint2*)&a_tile[r + 8][k];
                a[m][0] = low.x;  a[m][2] = low.y;
                a[m][1] = high.x; a[m][3] = high.y;
            }
            for (int n = 0; n < 8; ++n) {
                const int c = wn * 64 + n * 8 + quad, k = ks * 16 + pair * 4;
                const uint2 bits = *(const uint2*)&b_tile[c][k];
                unsigned int b[2] = {bits.x, bits.y};
                for (int m = 0; m < 2; ++m) kv_mma_m16n8k16(acc[m][n], a[m], b, (const __nv_bfloat16*)0);
            }
        }
        __syncthreads();
    }
    for (int m = 0; m < 2; ++m)
        for (int n = 0; n < 8; ++n) {
            const int col = col_base + wn * 64 + n * 8 + pair * 2;
            if (col >= output_size) continue;
            const int row0 = row_base + wm * 32 + m * 16 + quad, row1 = row0 + 8;
            for (int half = 0; half < 2; ++half) {
                const int row = half ? row1 : row0;
                if (row >= rows) continue;
                float2* out = (float2*)(output + (long long)row * output_size + col);
                float2 value = make_float2(acc[m][n][2 * half], acc[m][n][2 * half + 1]);
                if (accumulate) { const float2 old = *out; value.x += old.x; value.y += old.y; }
                *out = value;
            }
        }
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// f32_matmul_tiled64 with its loads fixed: the router (3072 -> 512, fp32) ran
// at about 6 TFLOPS. That kernel reads both tiles one float at a time, from
// global memory and from shared, and waits on each k-tile's global reads
// between two syncs. Here the tiles move as float4s, a thread's four inputs
// and four weights come out of shared memory as two float4s, and the next
// k-tile (32 wide, half the syncs) is read into registers while this one is
// multiplied. The tiles stay
// 64 x 64: a 512-row chunk against 512 outputs is only 16 blocks at 128 x 128
// on a 46-SM part, which measured slower than the old kernel. Every output is
// still one fmaf chain over k in ascending order from zero, so results are
// bit-identical to f32_matmul_tiled64. Needs input_size % 32 == 0 and 16-byte
// aligned rows. Grid (ceil(outputs / 64), ceil(rows / 64)), block 256.
extern "C" __global__ __launch_bounds__(256)
void mistral5_f32_gemm(
    const float* matrix, const float* input, float* output,
    const int input_size, const int output_size, const int rows
) {
    // float4 storage for the alignment of the float4 reads.
    __shared__ float4 weights4[2 * 32 * (64 + 4) / 4];
    __shared__ float4 inputs4[2 * 32 * (64 + 4) / 4];
    float (*const weights_tile)[32][64 + 4] = reinterpret_cast<float (*)[32][64 + 4]>(weights4);
    float (*const inputs_tile)[32][64 + 4] = reinterpret_cast<float (*)[32][64 + 4]>(inputs4);
    const int thread = threadIdx.x;
    const int out_base = blockIdx.x * 64;
    const int token_base = blockIdx.y * 64;
    const int tx = thread & 15;   // outputs tx*4 .. tx*4+3
    const int ty = thread >> 4;   // tokens  ty*4 .. ty*4+3
    // Loader: row load_row of both tiles, four consecutive k at load_k and
    // at load_k + 16.
    const int load_row = thread >> 2;
    const int load_k = (thread & 3) * 4;
    const bool weight_live = out_base + load_row < output_size;
    const bool input_live = token_base + load_row < rows;
    const float* const weight_row =
        matrix + (long long)(weight_live ? out_base + load_row : 0) * input_size + load_k;
    const float* const input_row =
        input + (long long)(input_live ? token_base + load_row : 0) * input_size + load_k;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 next_w[2], next_a[2];
    const auto fetch = [&](const int k_base) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            next_w[h] = weight_live ? *reinterpret_cast<const float4*>(weight_row + k_base + h * 16) : zero;
            next_a[h] = input_live ? *reinterpret_cast<const float4*>(input_row + k_base + h * 16) : zero;
        }
    };
    const auto store = [&](const int b) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k = load_k + h * 16;
            weights_tile[b][k + 0][load_row] = next_w[h].x;
            weights_tile[b][k + 1][load_row] = next_w[h].y;
            weights_tile[b][k + 2][load_row] = next_w[h].z;
            weights_tile[b][k + 3][load_row] = next_w[h].w;
            inputs_tile[b][k + 0][load_row] = next_a[h].x;
            inputs_tile[b][k + 1][load_row] = next_a[h].y;
            inputs_tile[b][k + 2][load_row] = next_a[h].z;
            inputs_tile[b][k + 3][load_row] = next_a[h].w;
        }
    };
    float accumulator[4][4] = {};
    fetch(0);
    store(0);
    __syncthreads();
    const int tiles = input_size / 32;
    for (int t = 0; t < tiles; ++t) {
        const int b = t & 1;
        if (t + 1 < tiles) fetch((t + 1) * 32);
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float4 av = *reinterpret_cast<const float4*>(&inputs_tile[b][k][ty * 4]);
            const float4 wv = *reinterpret_cast<const float4*>(&weights_tile[b][k][tx * 4]);
            const float a[4] = {av.x, av.y, av.z, av.w};
            const float w[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    accumulator[i][j] = fmaf(a[i], w[j], accumulator[i][j]);
        }
        if (t + 1 < tiles) store(b ^ 1);
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int token = token_base + ty * 4 + i;
        if (token >= rows) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int out = out_base + tx * 4 + j;
            if (out < output_size)
                output[(long long)token * output_size + out] = accumulator[i][j];
        }
    }
}
)FLYWEIGHT_CUDA";

}  // namespace flyweight::v2
