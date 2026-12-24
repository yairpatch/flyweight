#pragma once

// Device kernels of the Dory 2.0 runtime. Compiled after the Qwen corpus and
// the Mistral 5 kernels, whose projections, convolutions, attention caches and
// helpers it also uses, and a second time as host C++ for the CPU backend. The
// math each one implements is in flyweight_v2_dory2.hpp.
//
// Conventions: tensors are [rows][features], `rows` being the tokens of the
// chunk. What a loop's condition contributes arrives as ready vectors: the
// runtime folds the norm weights and the scales into one.

namespace flyweight::v2 {

inline constexpr char dory2_cuda_source[] = R"FLYWEIGHT_CUDA(
// output = rms_norm(input) * weight + shift. One block per row; a null `shift`
// adds nothing.
extern "C" __global__
void dory2_norm(
    const float* input, const float* weight, const float* shift, float* output,
    int hidden, float epsilon
) {
    const long long row = blockIdx.x;
    const float* in = input + row * hidden;
    float* out = output + row * hidden;
    float square = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) square += in[i] * in[i];
    const float scale = rsqrtf(mistral5_block_sum(square) / (float)hidden + epsilon);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        out[i] = in[i] * scale * weight[i] + (shift ? shift[i] : 0.0f);
}

// values *= gain, per feature. Grid (width / block, rows).
extern "C" __global__
void dory2_scale(float* values, const float* gain, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) values[(long long)blockIdx.y * width + i] *= gain[i];
}

// values += update * gain; a null `gain` is one. Grid (width / block, rows).
extern "C" __global__
void dory2_add(float* values, const float* update, const float* gain, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const long long at = (long long)blockIdx.y * width + i;
    values[at] += gain ? update[at] * gain[i] : update[at];
}

// The start of a loop: `loop_input` = state + input, and what the recurrent
// layers read. The first loop starts the state from the input and reads the
// sum as it is; the others norm, scale and shift it and mix the input back in
// (a null `mix` does not). One block per row.
extern "C" __global__
void dory2_loop_enter(
    const float* input, float* state, const float* weight, const float* shift,
    const float* mix, float* loop_input, float* current, int first, int hidden, float epsilon
) {
    const long long row = blockIdx.x;
    const float* in = input + row * hidden;
    float* own = state + row * hidden;
    float* sum = loop_input + row * hidden;
    float* out = current + row * hidden;
    if (first) {
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            const float value = in[i];
            own[i] = value;
            sum[i] = value + value;
            out[i] = value + value;
        }
        return;
    }
    float square = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float value = own[i] + in[i];
        sum[i] = value;
        square += value * value;
    }
    const float scale = rsqrtf(mistral5_block_sum(square) / (float)hidden + epsilon);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        out[i] = sum[i] * scale * weight[i] + shift[i] + (mix ? in[i] * mix[i] : 0.0f);
}

// The end of a loop: the state moves towards what the recurrent layers left,
// by a rate `update` (a projection of the loop's input) gates per feature.
// `rate` is softplus(state_alpha) times the loop's exit gate. Grid
// (hidden / block, rows).
extern "C" __global__
void dory2_loop_exit(
    float* state, const float* current, const float* update, const float* bias,
    const float* rate, int hidden
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const long long at = (long long)blockIdx.y * hidden + i;
    const float old = state[at];
    state[at] = old + mistral5_sigmoid(update[at] + bias[i]) * rate[i] * (current[at] - old);
}

// --- The gated delta product -------------------------------------------------
//
// As mistral5_delta_chunk (see there for why it is shaped the way it is), for
// heads of up to 64 keys by 32 values, where value_heads / key_heads value
// heads read each key head. One block of 128 threads per value head: a warp
// owns 8 value columns, four threads to a column with every fourth key each.
//
// `raw` rows hold q | k | gate | beta | alpha; `mixed_qk` and `mixed_v` are the
// convolved q | k and v rows. Keys, values and betas are ordered by update,
// then head. `rates` holds the decay rate (negative) and the bias of every
// value head. `output` gets the gated reads; dory2_delta_finish norms them.
#define DORY2_KEYS 64
#define DORY2_STEPS (DORY2_KEYS / 4)
extern "C" __global__ __launch_bounds__(128)
void dory2_delta_chunk(
    const float* raw, const float* mixed_qk, const float* mixed_v, float* state,
    const float* rates, float* output, int rows, int stride, int key_heads, int value_heads,
    int key_dim, int value_dim, int updates
) {
    __shared__ float dory2_vectors[5 * DORY2_KEYS];   // the updates' keys, then the query
    __shared__ float dory2_squares[4][5];
    const int head = blockIdx.x, key_head = head / (value_heads / key_heads);
    const int thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
    const int column = warp * 8 + (lane >> 2), part = lane & 3;
    const bool active = column < value_dim;
    const int key_steps = key_dim / 4;
    const int query_size = key_heads * key_dim, key_size = query_size * updates;
    const int inner = value_heads * value_dim;
    const int query_at = key_head * key_dim, key_at = query_size + query_at;
    const int value_at = head * value_dim + column;
    const int gate_at = query_size + key_size + head * value_dim + column;
    const int beta_at = query_size + key_size + inner + head;
    const int decay_at = query_size + key_size + inner + value_heads * updates + head;
    const int vector_count = (updates + 1) * key_dim;
    const float query_scale = rsqrtf((float)key_dim);
    const float rate = rates[head * 2], bias = rates[head * 2 + 1];

    float* own_state = state + (long long)head * key_dim * value_dim;
    float cells[DORY2_STEPS], key[DORY2_STEPS];
    #pragma unroll
    for (int k = 0; k < DORY2_STEPS; ++k) {
        cells[k] = active && k < key_steps ? own_state[(k * 4 + part) * value_dim + column] : 0.0f;
        key[k] = 0.0f;
    }

    #define DORY2_COLUMN_SUM(value)                             \
        value += __shfl_xor_sync(0xffffffff, value, 1);         \
        value += __shfl_xor_sync(0xffffffff, value, 2);

    // A token's inputs, read while the token before it still updates the state.
    float ahead_vectors[3], ahead_targets[4], ahead_betas[4], ahead_gate = 0.0f, ahead_z = 0.0f;
    #define DORY2_READ_AHEAD(t)                                                             \
        {                                                                                   \
            const float* ahead_row = raw + (long long)(t) * stride;                         \
            const float* ahead_qk = mixed_qk + (long long)(t) * (query_size + key_size);    \
            const float* ahead_v = mixed_v + (long long)(t) * inner * updates;              \
            _Pragma("unroll")                                                               \
            for (int j = 0; j < 3; ++j) {                                                   \
                const int at = thread + j * 128;                                            \
                const int vector = at / key_dim, i = at - vector * key_dim;                 \
                ahead_vectors[j] = at < vector_count                                        \
                    ? ahead_qk[vector < updates ? key_at + vector * query_size + i          \
                                                : query_at + i] : 0.0f;                     \
            }                                                                               \
            _Pragma("unroll")                                                               \
            for (int u = 0; u < 4; ++u) {                                                   \
                ahead_targets[u] = active && u < updates                                    \
                    ? ahead_v[value_at + u * inner] : 0.0f;                                 \
                ahead_betas[u] = u < updates ? ahead_row[beta_at + u * value_heads] : 0.0f; \
            }                                                                               \
            ahead_gate = active ? ahead_row[gate_at] : 0.0f;                                \
            ahead_z = ahead_row[decay_at];                                                  \
        }
    if (rows > 0) DORY2_READ_AHEAD(0)

    for (int t = 0; t < rows; ++t) {
        float square[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int at = thread + j * 128;
            if (at < vector_count) {
                const int vector = at / key_dim, i = at - vector * key_dim;
                dory2_vectors[vector * DORY2_KEYS + i] = ahead_vectors[j];
                square[vector] += ahead_vectors[j] * ahead_vectors[j];
            }
        }
        for (int v = 0; v <= updates; ++v) {
            for (int offset = 16; offset > 0; offset >>= 1)
                square[v] += __shfl_down_sync(0xffffffff, square[v], offset);
            if (lane == 0) dory2_squares[warp][v] = square[v];
        }
        float targets[4], betas[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            targets[u] = ahead_targets[u];
            betas[u] = ahead_betas[u];
        }
        const float gate = ahead_gate;
        const float z = ahead_z + bias;
        if (t + 1 < rows) DORY2_READ_AHEAD(t + 1)
        const float decay = expf(rate * (z > 20.0f ? z : log1pf(expf(z))));
        __syncthreads();

        for (int v = 0; v <= updates; ++v) {
            square[v] = 1e-6f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) square[v] += dory2_squares[w][v];
        }
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < DORY2_STEPS; ++k) {
            if (k < key_steps) key[k] = dory2_vectors[k * 4 + part];
            cells[k] *= decay;
            sum += key[k] * cells[k];
        }
        DORY2_COLUMN_SUM(sum)
        for (int u = 0; u < updates; ++u) {
            const float inverse = rsqrtf(square[u]);
            const float gap = mistral5_sigmoid(betas[u]) * (targets[u] - sum * inverse) * inverse;
            const float* next = dory2_vectors + (u + 1) * DORY2_KEYS + part;
            sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < DORY2_STEPS; ++k) {
                cells[k] += key[k] * gap;
                if (k < key_steps) key[k] = next[k * 4];
                sum += key[k] * cells[k];
            }
            DORY2_COLUMN_SUM(sum)
        }
        if (active && part == 0)
            output[(long long)t * inner + value_at] =
                sum * rsqrtf(square[updates]) * query_scale * gate * mistral5_sigmoid(gate);
        __syncthreads();   // the vectors are read
    }
    #pragma unroll
    for (int k = 0; k < DORY2_STEPS; ++k)
        if (active && k < key_steps) own_state[(k * 4 + part) * value_dim + column] = cells[k];
    #undef DORY2_COLUMN_SUM
    #undef DORY2_READ_AHEAD
}

// The RMS norm over the value heads of a key head, in place. Grid (rows, key
// heads); `group` floats to a key head.
extern "C" __global__
void dory2_delta_finish(float* values, const float* gain, int key_heads, int group, float epsilon) {
    const int at = blockIdx.y * group;
    float* own = values + (long long)blockIdx.x * key_heads * group + at;
    float square = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) square += own[i] * own[i];
    const float scale = rsqrtf(mistral5_block_sum(square) / (float)group + epsilon);
    for (int i = threadIdx.x; i < group; i += blockDim.x) own[i] *= scale * gain[at + i];
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// --- Attention ---------------------------------------------------------------
//
// Causal, over every position, without a position encoding. `raw` rows
// start with the queries; `first` is how many positions the chunk's first row may attend to,
// itself included. The caches are Mistral 5's (mistral5_cache_store).
//
// Both kernels below are flash attention: a block takes the query rows of one
// key head against its positions 32 at a time, with the softmax online.
// grid.y splits the positions so that a few rows still fill the device. With
// one split a block writes its rows' outputs; with more it writes unnormalized
// sums, maxima and totals to `parts` for mistral5_attention_merge.

// Append a chunk's keys and values, which are projected into buffers of their
// own: `raw` rows are q | k and `raw_v` rows v. One block per row.
extern "C" __global__
void dory2_attention_append(
    const float* raw, const float* raw_v, unsigned char* keys, unsigned char* values, int key_stride,
    int value_stride, int key_type, int value_type, int stride, int query_size, int kv_size,
    int head_dim, int position
) {
    const long long row = blockIdx.x, slot = position + row;
    mistral5_cache_store(raw + row * stride + query_size, keys + slot * key_stride, kv_size,
                         key_type, head_dim, 0u);
    mistral5_cache_store(raw_v + row * kv_size, values + slot * value_stride, kv_size, value_type, head_dim, 1u);
}

// Any cache type, one query row to a block: up to 4 query heads to a key head
// and 128 dimensions. Grid (rows, splits x key heads), block 128.
#define DORY2_TILE 32
template <int KEY, int VALUE>
__device__ __forceinline__ void dory2_attention_t(
    const float* raw, const unsigned char* keys, const unsigned char* values, float* output,
    float* parts, int key_stride, int value_stride, int stride, int heads, int kv_heads,
    int head_dim, int first, int splits, float (*query_s)[128], float (*share_s)[DORY2_TILE],
    float* alpha_s
) {
    const int row = blockIdx.x, split = blockIdx.y % splits, kv = blockIdx.y / splits;
    const int thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
    const int per_kv = heads / kv_heads, head_base = kv * per_kv, offset = kv * head_dim;
    const int count = first + row;
    const int tiles = (count + DORY2_TILE - 1) / DORY2_TILE;
    const int tile_begin = (int)((long long)split * tiles / splits);
    const int tile_end = (int)((long long)(split + 1) * tiles / splits);
    const float* query = raw + (long long)row * stride + head_base * head_dim;
    #pragma unroll
    for (int h = 0; h < 4; ++h)
        query_s[h][thread] = h < per_kv && thread < head_dim ? query[h * head_dim + thread] : 0.0f;
    const float scale = rsqrtf((float)head_dim);
    // Warp h keeps head h's maximum and total; thread d every head's sum of
    // dimension d.
    float best = -1.0e30f, total = 0.0f, sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int tile = tile_begin; tile < tile_end; ++tile) {
        const int base = tile * DORY2_TILE;
        __syncthreads();   // the last tile's shares are read
        #pragma unroll
        for (int j = 0; j < DORY2_TILE / 4; ++j) {
            const int place = warp * (DORY2_TILE / 4) + j;
            float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (base + place < count) {
                const unsigned char* key = keys + (long long)(base + place) * key_stride;
                for (int d = lane; d < head_dim; d += 32) {
                    const float k = mistral5_cache_load_t<KEY>(key, offset + d);
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) dot[h] = fmaf(query_s[h][d], k, dot[h]);
                }
            }
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                for (int by = 16; by > 0; by >>= 1) dot[h] += __shfl_down_sync(0xffffffff, dot[h], by);
                if (lane == 0) share_s[h][place] = dot[h] * scale;
            }
        }
        __syncthreads();
        const bool seen = base + lane < count;
        const float score = seen ? share_s[warp][lane] : -1.0e30f;
        float most = score;
        for (int by = 16; by > 0; by >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffff, most, by));
        most = fmaxf(best, most);
        const float alpha = expf(best - most);
        best = most;
        const float share = seen ? expf(score - best) : 0.0f;
        float sum = share;
        for (int by = 16; by > 0; by >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, by);
        total = total * alpha + sum;
        __syncthreads();   // the scores are read
        share_s[warp][lane] = share;
        if (lane == 0) alpha_s[warp] = alpha;
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 4; ++h) sums[h] *= alpha_s[h];
        if (thread < head_dim) {
            #pragma unroll
            for (int k = 0; k < DORY2_TILE; ++k) {
                if (base + k < count) {
                    const float value = mistral5_cache_load_t<VALUE>(
                        values + (long long)(base + k) * value_stride, offset + thread);
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) sums[h] = fmaf(share_s[h][k], value, sums[h]);
                }
            }
        }
    }
    __syncthreads();
    if (lane == 0) alpha_s[warp] = splits == 1 && total > 0.0f ? 1.0f / total : 1.0f;
    const long long part = ((long long)row * splits + split) * heads + head_base;
    if (splits > 1 && lane == 0 && warp < per_kv) {
        float* own = parts + (part + warp) * (head_dim + 2) + head_dim;
        own[0] = best;
        own[1] = total;
    }
    __syncthreads();
    if (thread >= head_dim) return;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        if (h < per_kv) {
            float* to = splits == 1
                ? output + ((long long)row * heads + head_base + h) * head_dim + thread
                : parts + (part + h) * (head_dim + 2) + thread;
            *to = sums[h] * alpha_s[h];
        }
    }
}
extern "C" __global__ __launch_bounds__(128)
void dory2_attention(
    const float* raw, const unsigned char* keys, const unsigned char* values, float* output,
    float* parts, int key_stride, int value_stride, int key_type, int value_type, int stride,
    int heads, int kv_heads, int head_dim, int first, int splits
) {
    __shared__ float dory2_queries[4][128];
    __shared__ float dory2_shares[4][DORY2_TILE];
    __shared__ float dory2_alphas[4];
    #define DORY2_ATTENTION_CASE(K, V)                                                            \
        dory2_attention_t<K, V>(raw, keys, values, output, parts, key_stride, value_stride,       \
            stride, heads, kv_heads, head_dim, first, splits, dory2_queries, dory2_shares, dory2_alphas)
    #define DORY2_ATTENTION_VALUES(K)                       \
        switch (value_type) {                               \
        case 0: DORY2_ATTENTION_CASE(K, 0); return;         \
        case 2: DORY2_ATTENTION_CASE(K, 2); return;         \
        case 3: DORY2_ATTENTION_CASE(K, 3); return;         \
        case 4: DORY2_ATTENTION_CASE(K, 4); return;         \
        case 5: DORY2_ATTENTION_CASE(K, 5); return;         \
        default: DORY2_ATTENTION_CASE(K, 1); return;        \
        }
    switch (key_type) {
    case 0: DORY2_ATTENTION_VALUES(0)
    case 2: DORY2_ATTENTION_VALUES(2)
    case 3: DORY2_ATTENTION_VALUES(3)
    case 4: DORY2_ATTENTION_VALUES(4)
    case 5: DORY2_ATTENTION_VALUES(5)
    default: DORY2_ATTENTION_VALUES(1)
    }
    #undef DORY2_ATTENTION_VALUES
    #undef DORY2_ATTENTION_CASE
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// f16 or bf16 caches on the tensor cores. An MMA takes 16 query rows, so a
// block takes the heads of one key head from as many tokens as fit
// (16 / per_kv), each seeing its own positions: they share every key and value
// it reads. The layout is mistral5_attention_mma's. Grid (rows / that many,
// splits x key heads), block 128.
template <typename T, int HD>
__device__ __forceinline__ void dory2_attention_mma_t(
    const float* raw, const unsigned char* keys, const unsigned char* values, float* output,
    float* parts, int rows, int key_stride, int value_stride, int stride, int heads, int kv_heads,
    int first, int splits, T* q_s, T* k_s, T* v_s, T* p_s, float (*reduce_s)[16]
) {
    constexpr int TILES = HD / 32;                  // a warp's 8-wide output tiles
    const int split = blockIdx.y % splits, kv = blockIdx.y / splits;
    const int thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
    const int quad = lane >> 2, slot = lane & 3;
    const int per_kv = heads / kv_heads, head_base = kv * per_kv;
    const int tokens = 16 / per_kv, row_base = blockIdx.x * tokens;
    const int own = min(tokens, rows - row_base), live = own * per_kv;
    const int count = first + row_base + own - 1;   // what the last token sees
    const int tiles = (count + MISTRAL5_MMA_KEYS - 1) / MISTRAL5_MMA_KEYS;
    const int tile_begin = (int)((long long)split * tiles / splits);
    const int tile_end = (int)((long long)(split + 1) * tiles / splits);
    for (int i = thread; i < 16 * HD / 2; i += blockDim.x) {
        const int r = (2 * i) / HD, d = (2 * i) % HD;
        float a = 0.0f, b = 0.0f;
        if (r < live) {
            const float* query = raw + (long long)(row_base + r / per_kv) * stride +
                                 (head_base + r % per_kv) * HD + d;
            a = query[0];
            b = query[1];
        }
        *(unsigned int*)(q_s + r * MISTRAL5_MMA_PITCH + d) = kv_mma_pack<T>(a, b);
    }
    // This thread's two MMA rows: how many positions each one's token sees.
    int limit[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int m = quad + 8 * r;
        limit[r] = m < live ? first + row_base + m / per_kv : 0;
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
            const long long at = base + key;
            uint4 k8 = make_uint4(0, 0, 0, 0), v8 = make_uint4(0, 0, 0, 0);
            if (at < count) {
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
        bool seen[4];
        float most[2];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            seen[i] = base + warp * 8 + slot * 2 + (i & 1) < limit[i >> 1];
            s[i] = seen[i] ? s[i] * scale : -1.0e30f;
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
            const int m = quad + 8 * r;
            const float tile_most = fmaxf(fmaxf(reduce_s[0][m], reduce_s[1][m]),
                                          fmaxf(reduce_s[2][m], reduce_s[3][m]));
            const float next = fmaxf(best[r], tile_most);
            alpha[r] = expf(best[r] - next);
            best[r] = next;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = seen[i] ? expf(s[i] - best[i >> 1]) : 0.0f;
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
            const int m = quad + 8 * r;
            total[r] = total[r] * alpha[r] + reduce_s[0][m] + reduce_s[1][m] + reduce_s[2][m] + reduce_s[3][m];
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int m = quad + 8 * r;
        if (m >= live) continue;
        const long long row = row_base + m / per_kv;
        const int head = head_base + m % per_kv;
        const long long part = (row * splits + split) * heads + head;
        const float inverse = splits == 1 ? 1.0f / total[r] : 1.0f;
        #pragma unroll
        for (int j = 0; j < TILES; ++j) {
            const int d = warp * (HD / 4) + j * 8 + slot * 2;
            float* to = splits == 1 ? output + (row * heads + head) * HD + d
                                    : parts + part * (HD + 2) + d;
            to[0] = o[j][2 * r] * inverse;
            to[1] = o[j][2 * r + 1] * inverse;
        }
        if (splits > 1 && warp == 0 && slot == 0) {
            parts[part * (HD + 2) + HD] = best[r];
            parts[part * (HD + 2) + HD + 1] = total[r];
        }
    }
}
extern "C" __global__ __launch_bounds__(128)
void dory2_attention_mma(
    const float* raw, const unsigned char* keys, const unsigned char* values, float* output,
    float* parts, int rows, int key_stride, int value_stride, int type, int stride, int heads,
    int kv_heads, int head_dim, int first, int splits
) {
    __shared__ uint4 dory2_q[16 * MISTRAL5_MMA_PITCH / 8];
    __shared__ uint4 dory2_k[MISTRAL5_MMA_KEYS * MISTRAL5_MMA_PITCH / 8];
    __shared__ uint4 dory2_v[MISTRAL5_MMA_KEYS * MISTRAL5_MMA_PITCH / 8];
    __shared__ uint4 dory2_p[16 * MISTRAL5_MMA_P_PITCH / 8];
    __shared__ float dory2_reduce[4][16];
    #define DORY2_MMA_CASE(T, HD)                                                                  \
        dory2_attention_mma_t<T, HD>(raw, keys, values, output, parts, rows, key_stride,           \
            value_stride, stride, heads, kv_heads, first, splits, (T*)dory2_q, (T*)dory2_k,        \
            (T*)dory2_v, (T*)dory2_p, dory2_reduce)
    if (type == 2) {
        if (head_dim == 128) DORY2_MMA_CASE(__nv_bfloat16, 128);
        else DORY2_MMA_CASE(__nv_bfloat16, 64);
    } else {
        if (head_dim == 128) DORY2_MMA_CASE(__half, 128);
        else DORY2_MMA_CASE(__half, 64);
    }
    #undef DORY2_MMA_CASE
}
)FLYWEIGHT_CUDA";

}  // namespace flyweight::v2
