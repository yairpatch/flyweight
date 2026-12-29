#pragma once

namespace flyweight::v2 {
inline constexpr char qwen_native_cuda_source[] = R"FLYWEIGHT_CUDA(

extern "C" __global__
void qwen_q8_embedding(
    const unsigned char* packed, float* output,
    const int token, const int hidden
) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < hidden; index += blockDim.x * gridDim.x) {
        const int absolute = token * hidden + index;
        const int block = absolute >> 5;
        const int within = absolute & 31;
        const float scale = __half2float(*((const __half*)(packed + block * 34)));
        const signed char value = *((const signed char*)(packed + block * 34 + 2 + within));
        output[index] = scale * (float)value;
    }
}

extern "C" __global__
void qwen_q8_embedding_rows(
    const unsigned char* packed, const unsigned int* tokens, float* output,
    const int rows, const int hidden
) {
    const int row = blockIdx.y;
    if (row >= rows) return;
    const int token = (int)tokens[row];
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < hidden; index += blockDim.x * gridDim.x) {
        const int absolute = token * hidden + index;
        const int block = absolute >> 5;
        const int within = absolute & 31;
        const float scale = __half2float(*((const __half*)(packed + block * 34)));
        const signed char value = *((const signed char*)(packed + block * 34 + 2 + within));
        output[row * hidden + index] = scale * (float)value;
    }
}

// K-quant embedding tables. These share the super-block decoders defined in
// qwen_cuda_source, which is concatenated ahead of this translation unit, so a
// gather is just an indexed decode. Low-bit dense checkpoints commonly store
// token_embd as Q4_K or lower rather than Q8_0.
#define FLYWEIGHT_KQUANT_EMBEDDING(name, decode)                                  \
extern "C" __global__                                                           \
void name(                                                                      \
    const unsigned char* packed, float* output,                                 \
    const int token, const int hidden                                           \
) {                                                                             \
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;                     \
         index < hidden; index += blockDim.x * gridDim.x) {                     \
        output[index] = decode(packed, token * hidden + index);                 \
    }                                                                           \
}                                                                               \
extern "C" __global__                                                           \
void name##_rows(                                                               \
    const unsigned char* packed, const unsigned int* tokens, float* output,     \
    const int rows, const int hidden                                            \
) {                                                                             \
    const int row = blockIdx.y;                                                 \
    if (row >= rows) return;                                                    \
    const int token = (int)tokens[row];                                         \
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;                     \
         index < hidden; index += blockDim.x * gridDim.x) {                     \
        output[row * hidden + index] = decode(packed, token * hidden + index);  \
    }                                                                           \
}

FLYWEIGHT_KQUANT_EMBEDDING(qwen_q2k_embedding, q2k_value)
FLYWEIGHT_KQUANT_EMBEDDING(qwen_q3k_embedding, q3k_value)
FLYWEIGHT_KQUANT_EMBEDDING(qwen_q4k_embedding, q4k_value)
FLYWEIGHT_KQUANT_EMBEDDING(qwen_q5k_embedding, q5k_value)
FLYWEIGHT_KQUANT_EMBEDDING(qwen_q6k_embedding, q6k_value)
FLYWEIGHT_KQUANT_EMBEDDING(qwen_iq2xxs_embedding, iq2xxs_value)
FLYWEIGHT_KQUANT_EMBEDDING(qwen_iq3xxs_embedding, iq3xxs_value)
FLYWEIGHT_KQUANT_EMBEDDING(qwen_iq2s_embedding, iq2s_value)
FLYWEIGHT_KQUANT_EMBEDDING(qwen_iq3s_embedding, iq3s_value)
FLYWEIGHT_KQUANT_EMBEDDING(qwen_iq2xs_embedding, iq2xs_value)
FLYWEIGHT_KQUANT_EMBEDDING(qwen_iq4xs_embedding, iq4xs_value)
FLYWEIGHT_KQUANT_EMBEDDING(qwen_iq4nl_embedding, iq4nl_value)
FLYWEIGHT_KQUANT_EMBEDDING(qwen_iq1s_embedding, iq1s_value)
FLYWEIGHT_KQUANT_EMBEDDING(qwen_iq1m_embedding, iq1m_value)
// Nemotron H packed as Q4_K_M stores token_embd as Q5_0.
FLYWEIGHT_KQUANT_EMBEDDING(qwen_q50_embedding, ggml_q5_0_load)
// All-NVFP4 checkpoints store token_embd as type 40; the gather is the same
// indexed decode, with weight_scale_2 folded into the E4M3 block scales (see
// nvfp4_matmul_tiled).
FLYWEIGHT_KQUANT_EMBEDDING(qwen_nvfp4_embedding, nvfp4_value)

#undef FLYWEIGHT_KQUANT_EMBEDDING

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// bf16 embedding tables are stored as plain rows, not Q8_0 blocks. Reading them
// with qwen_q8_embedding reinterprets pairs of bf16 values as a block scale plus
// int8 codes, which yields ~100x-magnitude noise that swamps the whole residual
// stream, so the table type must pick the matching kernel.
extern "C" __global__
void qwen_bf16_embedding(
    const unsigned char* packed, float* output,
    const int token, const int hidden
) {
    const unsigned short* row =
        (const unsigned short*)packed + (long long)token * (long long)hidden;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < hidden; index += blockDim.x * gridDim.x) {
        output[index] = __uint_as_float(((unsigned int)row[index]) << 16);
    }
}

extern "C" __global__
void qwen_bf16_embedding_rows(
    const unsigned char* packed, const unsigned int* tokens, float* output,
    const int rows, const int hidden
) {
    const int row = blockIdx.y;
    if (row >= rows) return;
    const unsigned short* source =
        (const unsigned short*)packed + (long long)tokens[row] * (long long)hidden;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < hidden; index += blockDim.x * gridDim.x) {
        output[row * hidden + index] =
            __uint_as_float(((unsigned int)source[index]) << 16);
    }
}

extern "C" __global__
void qwen_f32_embedding(
    const unsigned char* packed, float* output,
    const int token, const int hidden
) {
    const float* row = (const float*)packed + (long long)token * (long long)hidden;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < hidden; index += blockDim.x * gridDim.x) {
        output[index] = row[index];
    }
}

extern "C" __global__
void qwen_f32_embedding_rows(
    const unsigned char* packed, const unsigned int* tokens, float* output,
    const int rows, const int hidden
) {
    const int row = blockIdx.y;
    if (row >= rows) return;
    const float* source =
        (const float*)packed + (long long)tokens[row] * (long long)hidden;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < hidden; index += blockDim.x * gridDim.x) {
        output[row * hidden + index] = source[index];
    }
}

extern "C" __global__
void qwen_f32_matvec(
    const float* matrix, const float* input, float* output,
    const int input_size, const int output_size
) {
    const int row = blockIdx.x;
    if (row >= output_size) return;
    float partial = 0.0f;
    for (int column = threadIdx.x; column < input_size; column += blockDim.x)
        partial += matrix[row * input_size + column] * input[column];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

extern "C" __global__
void qwen_f32_matvec_warp(
    const float* matrix, const float* input, float* output,
    const int input_size, const int output_size
) {
    // Warp per row, eight rows per block: no shared-memory reduction, and
    // float4 loads move 512 B per warp memory instruction instead of 128 B.
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= output_size) return;
    const float* row_matrix = matrix + (long long)row * (long long)input_size;
    float partial = 0.0f;
    if ((input_size & 3) == 0
        && (((unsigned long long)row_matrix) & 15ull) == 0ull
        && (((unsigned long long)input) & 15ull) == 0ull) {
        const int steps = input_size >> 2;
        for (int step = lane; step < steps; step += 32) {
            const float4 w = ((const float4*)row_matrix)[step];
            const float4 v = ((const float4*)input)[step];
            partial += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
        }
    } else {
        for (int column = lane; column < input_size; column += 32)
            partial += row_matrix[column] * input[column];
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0) output[row] = partial;
}

extern "C" __global__
void qwen_f32_matmul_rows(
    const float* matrix, const float* input, float* output,
    const int input_size, const int output_size, const int rows
) {
    const int output_row = blockIdx.x;
    const int token = blockIdx.y;
    if (output_row >= output_size || token >= rows) return;
    float partial = 0.0f;
    const float* vector = input + token * input_size;
    for (int column = threadIdx.x; column < input_size; column += blockDim.x)
        partial += matrix[output_row * input_size + column] * vector[column];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[token * output_size + output_row] = partial;
}

extern "C" __global__
void bf16_matmul_rows(
    const unsigned short* matrix, const float* input, float* output,
    const int input_size, const int output_size, const int rows
) {
    const int output_row = blockIdx.x;
    const int token = blockIdx.y;
    if (output_row >= output_size || token >= rows) return;
    float partial = 0.0f;
    const float* vector = input + token * input_size;
    const int weight_start = output_row * input_size;
    for (int column = threadIdx.x; column < input_size; column += blockDim.x) {
        const unsigned int bits = ((unsigned int)matrix[weight_start + column]) << 16;
        partial += __uint_as_float(bits) * vector[column];
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[token * output_size + output_row] = partial;
}

// The same product for a whole prefill chunk as a tiled GEMM: 64 outputs x
// 64 tokens per block, a 4x4 register tile per thread, 16-deep k-tiles in
// shared memory. bf16_matmul_rows above runs one block per (output, token)
// dot and so re-reads every weight row once per token; on qwen4exp, whose
// hyper-connection projections are bf16 (26 MB a layer), that one kernel was
// 15.6 s of a 6K-token prefill. Plain fp32 FMAs, so the only difference from
// it is summation order. 256 threads, grid ((outputs+63)/64, (rows+63)/64).
extern "C" __global__
void bf16_matmul_tiled64(
    const unsigned short* matrix, const float* input, float* output,
    const int input_size, const int output_size, const int rows
) {
    __shared__ float weights_tile[16][64 + 4];
    __shared__ float inputs_tile[16][64 + 4];
    const int thread = threadIdx.x;
    const int out_base = blockIdx.x * 64;
    const int token_base = blockIdx.y * 64;
    const int tx = thread & 15;   // outputs tx*4 .. tx*4+3
    const int ty = thread >> 4;   // tokens  ty*4 .. ty*4+3
    // Loader mapping: 64 rows x 16 k, four consecutive k per thread.
    const int load_row = thread >> 2;
    const int load_k = (thread & 3) * 4;
    float accumulator[4][4] = {};
    for (int k_base = 0; k_base < input_size; k_base += 16) {
        {
            const int out = out_base + load_row;
            const long long weight_start = (long long)out * input_size;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int k = k_base + load_k + step;
                float value = 0.0f;
                if (out < output_size && k < input_size)
                    value = __uint_as_float(((unsigned int)matrix[weight_start + k]) << 16);
                weights_tile[load_k + step][load_row] = value;
            }
            const int token = token_base + load_row;
            const long long input_start = (long long)token * input_size;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int k = k_base + load_k + step;
                inputs_tile[load_k + step][load_row] =
                    token < rows && k < input_size ? input[input_start + k] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = inputs_tile[k][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = weights_tile[k][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    accumulator[i][j] = fmaf(a[i], b[j], accumulator[i][j]);
        }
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

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// bf16_matmul_tiled64 for fp32 weights: qwen4exp's routers (ffn_gate_inp,
// 2560 x 512 a layer) are fp32, and qwen_f32_matmul_rows ran them as one
// block per (output, token) dot -- 14% of the GPU time of a streamed prefill.
// Same fp32 FMAs; only the summation order differs from it.
extern "C" __global__
void f32_matmul_tiled64(
    const float* matrix, const float* input, float* output,
    const int input_size, const int output_size, const int rows
) {
    __shared__ float weights_tile[16][64 + 4];
    __shared__ float inputs_tile[16][64 + 4];
    const int thread = threadIdx.x;
    const int out_base = blockIdx.x * 64;
    const int token_base = blockIdx.y * 64;
    const int tx = thread & 15;   // outputs tx*4 .. tx*4+3
    const int ty = thread >> 4;   // tokens  ty*4 .. ty*4+3
    // Loader mapping: 64 rows x 16 k, four consecutive k per thread.
    const int load_row = thread >> 2;
    const int load_k = (thread & 3) * 4;
    float accumulator[4][4] = {};
    for (int k_base = 0; k_base < input_size; k_base += 16) {
        {
            const int out = out_base + load_row;
            const long long weight_start = (long long)out * input_size;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int k = k_base + load_k + step;
                float value = 0.0f;
                if (out < output_size && k < input_size)
                    value = matrix[weight_start + k];
                weights_tile[load_k + step][load_row] = value;
            }
            const int token = token_base + load_row;
            const long long input_start = (long long)token * input_size;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int k = k_base + load_k + step;
                inputs_tile[load_k + step][load_row] =
                    token < rows && k < input_size ? input[input_start + k] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = inputs_tile[k][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = weights_tile[k][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    accumulator[i][j] = fmaf(a[i], b[j], accumulator[i][j]);
        }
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

// The same product for the two to eight tokens of a speculative verify pass,
// with one read of the matrix for all of them: qwen_f32_matmul_rows reads it
// again for every token (a router's 2 MB, 6 -> 16 us from 2 to 8 tokens on an
// RTX 5070 Ti Laptop; 5 -> 6.5 here). GPU only: the CPU backend keeps the
// kernel it mirrors. input_size % 4 == 0, both operands 16-byte aligned; one
// block per output, 128 threads.
#if defined(__CUDA_ARCH__)
extern "C" __global__
void f32_matmul_few(
    const float* matrix, const float* input, float* output,
    const int input_size, const int output_size, const int rows
) {
    const int out = blockIdx.x;
    if (out >= output_size) return;
    const float4* weights = (const float4*)(matrix + (long long)out * input_size);
    float partial[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) partial[r] = 0.0f;
    for (int step = threadIdx.x; step < input_size >> 2; step += blockDim.x) {
        const float4 w = weights[step];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r >= rows) continue;
            const float4 v = ((const float4*)(input + (long long)r * input_size))[step];
            partial[r] += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r >= rows) continue;
        const float value = block_reduce_sum(partial[r]);
        if (threadIdx.x == 0) output[(long long)r * output_size + out] = value;
    }
}
#endif

extern "C" __global__
void qwen_q8_matmul_rows(
    const unsigned char* packed, const float* input, float* output,
    const int input_size, const int output_size, const int rows
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int output_row = blockIdx.x * 8 + warp;
    const int token = blockIdx.y;
    if (output_row >= output_size || token >= rows) return;
    const float* vector = input + token * input_size;
    float partial = 0.0f;
    for (int column = lane; column < input_size; column += 32) {
        const int absolute = output_row * input_size + column;
        const int block = absolute >> 5;
        const int within = absolute & 31;
        const float scale = __half2float(*((const __half*)(packed + block * 34)));
        const signed char value = *((const signed char*)(packed + block * 34 + 2 + within));
        partial += (float)value * scale * vector[column];
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0) output[token * output_size + output_row] = partial;
}

extern "C" __global__
void qwen_q8_swiglu_rows(
    const unsigned char* gate_packed, const unsigned char* up_packed,
    const float* input, float* output,
    const int input_size, const int output_size, const int rows
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int output_row = blockIdx.x * 8 + warp;
    const int token = blockIdx.y;
    if (output_row >= output_size || token >= rows) return;
    const float* vector = input + token * input_size;
    float gate = 0.0f, up = 0.0f;
    for (int column = lane; column < input_size; column += 32) {
        const int absolute = output_row * input_size + column;
        const int block = absolute >> 5;
        const int within = absolute & 31;
        const float value = vector[column];
        const float gate_scale = __half2float(*((const __half*)(gate_packed + block * 34)));
        const float up_scale = __half2float(*((const __half*)(up_packed + block * 34)));
        const signed char gate_value = *((const signed char*)(gate_packed + block * 34 + 2 + within));
        const signed char up_value = *((const signed char*)(up_packed + block * 34 + 2 + within));
        gate += (float)gate_value * gate_scale * value;
        up += (float)up_value * up_scale * value;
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
        output[token * output_size + output_row] = gate * sigmoid * up;
    }
}

extern "C" __global__
void qwen_shared_scale_rows(
    const float* input, const float* gate, float* shared,
    const int rows, const int elements
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* vector = input + row * elements;
    float* output = shared + row * elements;
    float partial = 0.0f;
    // Eight reads in flight at a time: one after another, a 2048-wide row
    // waited out eight round trips here and eight more below.
    const int step = blockDim.x;
    for (int first = threadIdx.x; first < elements; first += 8 * step) {
        float left[8], right[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int index = first + k * step;
            left[k] = index < elements ? vector[index] : 0.0f;
            right[k] = index < elements ? gate[index] : 0.0f;
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            if (first + k * step < elements) partial += left[k] * right[k];
    }
    partial = block_reduce_sum(partial);
    __shared__ float scale;
    if (threadIdx.x == 0) scale = 1.0f / (1.0f + expf(-partial));
    __syncthreads();
    for (int first = threadIdx.x; first < elements; first += 8 * step) {
        float value[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            value[k] = first + k * step < elements ? output[first + k * step] : 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            if (first + k * step < elements) output[first + k * step] = value[k] * scale;
    }
}

extern "C" __global__
void qwen_shared_scale_rows_bf16(
    const float* input, const unsigned short* gate, float* shared,
    const int rows, const int elements
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* vector = input + row * elements;
    float* output = shared + row * elements;
    float partial = 0.0f;
    for (int index = threadIdx.x; index < elements; index += blockDim.x) {
        const unsigned int bits = ((unsigned int)gate[index]) << 16;
        partial += vector[index] * __uint_as_float(bits);
    }
    partial = block_reduce_sum(partial);
    __shared__ float scale;
    if (threadIdx.x == 0) scale = 1.0f / (1.0f + expf(-partial));
    __syncthreads();
    for (int index = threadIdx.x; index < elements; index += blockDim.x)
        output[index] *= scale;
}

extern "C" __global__
void qwen_q8_lm_head_argmax_rows(
    const unsigned char* packed, const float* vectors,
    unsigned long long* winners, const int input_size,
    const int output_size, const int rows
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int output_row = blockIdx.x * 8 + warp;
    const int token = blockIdx.y;
    if (output_row >= output_size || token >= rows) return;
    const float* vector = vectors + token * input_size;
    float partial = 0.0f;
    for (int column = lane; column < input_size; column += 32) {
        const int absolute = output_row * input_size + column;
        const int block = absolute >> 5;
        const int within = absolute & 31;
        const float scale = __half2float(*((const __half*)(packed + block * 34)));
        const signed char value = *((const signed char*)(packed + block * 34 + 2 + within));
        partial += (float)value * scale * vector[column];
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0) {
        const unsigned int bits = __float_as_uint(partial);
        const unsigned int ordered = bits ^ (((int)bits < 0) ? 0xffffffffu : 0x80000000u);
        const unsigned long long candidate =
            ((unsigned long long)ordered << 32) | (unsigned int)(0xffffffffu - output_row);
        atomicMax(winners + token, candidate);
    }
}


// bf16 output tables, as shipped by the NVFP4 Qwen3.6 checkpoints. Same warp
// layout as the Q8_0 variant above, only the weight decode differs.
extern "C" __global__
void qwen_bf16_lm_head_argmax_rows(
    const unsigned short* weights, const float* vectors,
    unsigned long long* winners, const int input_size,
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(    const int output_size, const int rows
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int output_row = blockIdx.x * 8 + warp;
    const int token = blockIdx.y;
    if (output_row >= output_size || token >= rows) return;
    const float* vector = vectors + (long long)token * (long long)input_size;
    const long long start = (long long)output_row * (long long)input_size;
    float partial = 0.0f;
    for (int column = lane; column < input_size; column += 32) {
        const unsigned int bits = ((unsigned int)weights[start + column]) << 16;
        partial += __uint_as_float(bits) * vector[column];
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0) {
        const unsigned int bits = __float_as_uint(partial);
        const unsigned int ordered = bits ^ (((int)bits < 0) ? 0xffffffffu : 0x80000000u);
        const unsigned long long candidate =
            ((unsigned long long)ordered << 32) | (unsigned int)(0xffffffffu - output_row);
        atomicMax(winners + token, candidate);
    }
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
extern "C" __global__
void qwen_delta_recurrent(
    const float* convolved, const float* gates,
    const float* beta_logits, const float* decay_logits,
    const float* decay_coefficients, const float* dt_bias,
    const float* norm_weights, float* state, float* output,
    const int key_heads, const int value_heads,
    const int head_dim, const float epsilon,
    // Output-gate activation: 0 = silu(z), the qwen3.5 lineage default
    // (output_gate_type unset falls back to hidden_act); 1 = sigmoid(z),
    // which qwen4exp sets explicitly.
    const int gate_sigmoid
) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    if (head >= value_heads) return;
    const int key_head = head % key_heads;
    const int total_key_dim = key_heads * head_dim;
    const int key_offset = key_head * head_dim;
    __shared__ float query_inverse_norm;
    __shared__ float key_inverse_norm;
    __shared__ float decay_scale;
    __shared__ float beta;
    __shared__ float core_values[256];
    if (lane == 0) {
        float query_square = 0.0f;
        float key_square = 0.0f;
        for (int index = 0; index < head_dim; ++index) {
            const float query = convolved[key_offset + index];
            const float key = convolved[total_key_dim + key_offset + index];
            query_square += query * query;
            key_square += key * key;
        }
        query_inverse_norm = rsqrtf(query_square + 1.0e-6f)
            * rsqrtf((float)head_dim);
        key_inverse_norm = rsqrtf(key_square + 1.0e-6f);
        beta = 1.0f / (1.0f + expf(-beta_logits[head]));
        const float softplus_input = decay_logits[head] + dt_bias[head];
        const float softplus = softplus_input > 20.0f
            ? softplus_input : log1pf(expf(softplus_input));
        decay_scale = expf(decay_coefficients[head] * softplus);
    }
    __syncthreads();
    float core = 0.0f;
    if (lane < head_dim) {
        float memory = 0.0f;
        for (int key_index = 0; key_index < head_dim; ++key_index) {
            const float key = convolved[total_key_dim + key_offset + key_index]
                * key_inverse_norm;
            const int state_index =
                (head * head_dim + key_index) * head_dim + lane;
            state[state_index] *= decay_scale;
            memory += state[state_index] * key;
        }
        const float value = convolved[total_key_dim * 2 + head * head_dim + lane];
        const float delta = (value - memory) * beta;
        for (int key_index = 0; key_index < head_dim; ++key_index) {
            const float key = convolved[total_key_dim + key_offset + key_index]
                * key_inverse_norm;
            const int state_index =
                (head * head_dim + key_index) * head_dim + lane;
            state[state_index] += key * delta;
            core += state[state_index]
                * convolved[key_offset + key_index] * query_inverse_norm;
        }
    }
    core_values[lane] = lane < head_dim ? core : 0.0f;
    __syncthreads();
    __shared__ float inverse_rms;
    if (lane == 0) {
        float square = 0.0f;
        for (int index = 0; index < head_dim; ++index)
            square += core_values[index] * core_values[index];
        inverse_rms = rsqrtf(square / (float)head_dim + epsilon);
    }
    __syncthreads();
    if (lane < head_dim) {
        const int output_index = head * head_dim + lane;
        const float gate = gates[output_index];
        const float logistic =
            1.0f / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))));
        output[output_index] = core * inverse_rms * norm_weights[lane]
            * (gate_sigmoid ? logistic : gate * logistic);
    }
}

// Sum partials[0..count) and hand the total to every thread. The whole block
// must reach this; entries between `count` and the enclosing power of two are
// zeroed here so the tree never reads uninitialised shared memory, and the
// closing pair of barriers lets the caller refill `partials` straight after.
__device__ __forceinline__ float delta_block_sum(float* partials, const int count) {
    int width = 1;
    while (width < count) width <<= 1;
    for (int index = (int)threadIdx.x + count; index < width; index += (int)blockDim.x)
        partials[index] = 0.0f;
    for (int stride = width >> 1; stride > 0; stride >>= 1) {
        __syncthreads();
        if ((int)threadIdx.x < stride)
            partials[threadIdx.x] += partials[threadIdx.x + stride];
    }
    __syncthreads();
    const float total = partials[0];
    __syncthreads();
    return total;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(extern "C" __global__
void qwen_delta_recurrent_split(
    const float* convolved, const float* gates,
    const float* beta_logits, const float* decay_logits,
    const float* decay_coefficients, const float* dt_bias,
    const float* norm_weights, float* state, float* output,
    const int key_heads, const int value_heads,
    const int head_dim, const float epsilon,
    const int gate_sigmoid  // see qwen_delta_recurrent
) {
    // Same recurrence as qwen_delta_recurrent, mapped differently. There, one
    // thread per output dim walked all head_dim keys on its own, half the block
    // sat out the loops entirely, and three reductions ran serially under
    // `if (lane == 0)`. Here the block is head_dim output dims by `slices` key
    // groups: the key loop is `slices` times shorter, every thread works, and
    // the reductions are block-wide. The state layout is unchanged, so
    // consecutive dims still read consecutive addresses.
    extern __shared__ float delta_shared[];
    const int head = blockIdx.x;
    if (head >= value_heads) return;
    const int slices = blockDim.x / head_dim;
    const int dim = threadIdx.x % head_dim;
    const int slice = threadIdx.x / head_dim;
    const int key_head = head % key_heads;
    const int total_key_dim = key_heads * head_dim;
    const int key_offset = key_head * head_dim;

    float* shared_query = delta_shared;
    float* shared_key = shared_query + head_dim;
    float* shared_delta = shared_key + head_dim;
    float* shared_core = shared_delta + head_dim;
    float* partials = shared_core + head_dim;

    __shared__ float query_inverse_norm;
    __shared__ float key_inverse_norm;
    __shared__ float decay_scale;
    __shared__ float beta;
    __shared__ float inverse_rms;

    // Query and key are read once into shared memory; the original reloaded
    // both from global on every one of the 2 * head_dim loop iterations.
    if (slice == 0) {
        shared_query[dim] = convolved[key_offset + dim];
        shared_key[dim] = convolved[total_key_dim + key_offset + dim];
    }
    __syncthreads();
    partials[threadIdx.x] = (int)threadIdx.x < head_dim
        ? shared_query[threadIdx.x] * shared_query[threadIdx.x] : 0.0f;
    const float query_square = delta_block_sum(partials, head_dim);
    partials[threadIdx.x] = (int)threadIdx.x < head_dim
        ? shared_key[threadIdx.x] * shared_key[threadIdx.x] : 0.0f;
    const float key_square = delta_block_sum(partials, head_dim);
    if (threadIdx.x == 0) {
        query_inverse_norm = rsqrtf(query_square + 1.0e-6f)
            * rsqrtf((float)head_dim);
        key_inverse_norm = rsqrtf(key_square + 1.0e-6f);
        beta = 1.0f / (1.0f + expf(-beta_logits[head]));
        const float softplus_input = decay_logits[head] + dt_bias[head];
        const float softplus = softplus_input > 20.0f
            ? softplus_input : log1pf(expf(softplus_input));
        decay_scale = expf(decay_coefficients[head] * softplus);
    }
    __syncthreads();
    if (slice == 0) shared_key[dim] *= key_inverse_norm;
    __syncthreads();

    // Decay the state and read the memory out of it, one key group per slice.
    // When a thread's share of keys fits in registers (32: head_dim 128 at
    // four slices, every released checkpoint), the decayed values stay there
    // for the update below instead of a store and a reload, which halves the
    // state traffic (3.1 MB read twice and written twice per layer before).
    // Same arithmetic either way, so the results are bit-identical.
    constexpr int kHeld = 32;
    const bool held_in_registers = (head_dim + slices - 1) / slices <= kHeld;
    float held[kHeld];
    float memory_partial = 0.0f;
    if (held_in_registers) {
        #pragma unroll
        for (int step = 0; step < kHeld; ++step) {
            const int key_index = slice + step * slices;
            if (key_index < head_dim) {
                const int state_index = (head * head_dim + key_index) * head_dim + dim;
                // Rounded on its own, as the stored value was: left to the
                // compiler, the product contracts into the update's fma.
                held[step] = __fmul_rn(state[state_index], decay_scale);
                memory_partial += held[step] * shared_key[key_index];
            }
        }
    } else {
        for (int key_index = slice; key_index < head_dim; key_index += slices) {
            const int state_index = (head * head_dim + key_index) * head_dim + dim;
            const float decayed = state[state_index] * decay_scale;
            state[state_index] = decayed;
            memory_partial += decayed * shared_key[key_index];
        }
    }
    partials[threadIdx.x] = memory_partial;
    __syncthreads();
    if (slice == 0) {
        float memory = memory_partial;
        for (int other = 1; other < slices; ++other)
            memory += partials[other * head_dim + dim];
        const float value = convolved[total_key_dim * 2 + head * head_dim + dim];
        shared_delta[dim] = (value - memory) * beta;
    }
    __syncthreads();
    const float delta = shared_delta[dim];

    // Write the outer product back into the state and read the core out of it.
    float core_partial = 0.0f;
    if (held_in_registers) {
        #pragma unroll
        for (int step = 0; step < kHeld; ++step) {
            const int key_index = slice + step * slices;
            if (key_index < head_dim) {
                const int state_index = (head * head_dim + key_index) * head_dim + dim;
                const float updated = held[step] + shared_key[key_index] * delta;
                state[state_index] = updated;
                core_partial += updated * shared_query[key_index] * query_inverse_norm;
            }
        }
    } else {
        for (int key_index = slice; key_index < head_dim; key_index += slices) {
            const int state_index = (head * head_dim + key_index) * head_dim + dim;
            const float updated = state[state_index] + shared_key[key_index] * delta;
            state[state_index] = updated;
            core_partial += updated * shared_query[key_index] * query_inverse_norm;
        }
    }
    __syncthreads();
    partials[threadIdx.x] = core_partial;
    __syncthreads();
    if (slice == 0) {
        float core = core_partial;
        for (int other = 1; other < slices; ++other)
            core += partials[other * head_dim + dim];
        shared_core[dim] = core;
    }
    __syncthreads();
    partials[threadIdx.x] = (int)threadIdx.x < head_dim
        ? shared_core[threadIdx.x] * shared_core[threadIdx.x] : 0.0f;
    const float square = delta_block_sum(partials, head_dim);
    if (threadIdx.x == 0)
        inverse_rms = rsqrtf(square / (float)head_dim + epsilon);
    __syncthreads();
    if (slice == 0) {
        const int output_index = head * head_dim + dim;
        const float gate = gates[output_index];
        const float logistic =
            1.0f / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))));
        output[output_index] = shared_core[dim] * inverse_rms * norm_weights[dim]
            * (gate_sigmoid ? logistic : gate * logistic);
    }
}

extern "C" __global__
void qwen_delta_recurrent_rows(
    const float* convolved, const float* gates,
    const float* beta_logits, const float* decay_logits,
    const float* decay_coefficients, const float* dt_bias,
    const float* norm_weights, float* state, float* output,
    const int rows, const int key_heads, const int value_heads,
    const int head_dim, const float epsilon,
    const int gate_sigmoid  // see qwen_delta_recurrent
) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    if (head >= value_heads) return;
    const int key_head = head % key_heads;
    const int total_key_dim = key_heads * head_dim;
    const int key_offset = key_head * head_dim;
    __shared__ float query_inverse_norm;
    __shared__ float key_inverse_norm;
    __shared__ float decay_scale;
    __shared__ float beta;
    __shared__ float core_values[256];
    __shared__ float inverse_rms;
    for (int token = 0; token < rows; ++token) {
        const float* row = convolved + token * (total_key_dim * 2 + value_heads * head_dim);
        if (lane == 0) {
            float query_square = 0.0f, key_square = 0.0f;
            for (int index = 0; index < head_dim; ++index) {
                const float query = row[key_offset + index];
                const float key = row[total_key_dim + key_offset + index];
                query_square += query * query;
                key_square += key * key;
            }
            query_inverse_norm = rsqrtf(query_square + 1.0e-6f)
                * rsqrtf((float)head_dim);
            key_inverse_norm = rsqrtf(key_square + 1.0e-6f);
            beta = 1.0f / (1.0f + expf(-beta_logits[token * value_heads + head]));
            const float softplus_input = decay_logits[token * value_heads + head] + dt_bias[head];
            const float softplus = softplus_input > 20.0f
                ? softplus_input : log1pf(expf(softplus_input));
            decay_scale = expf(decay_coefficients[head] * softplus);
        }
        __syncthreads();
        float core = 0.0f;
        if (lane < head_dim) {
            float memory = 0.0f;
            for (int key_index = 0; key_index < head_dim; ++key_index) {
                const float key = row[total_key_dim + key_offset + key_index]
                    * key_inverse_norm;
                const int state_index =
                    (head * head_dim + key_index) * head_dim + lane;
                state[state_index] *= decay_scale;
                memory += state[state_index] * key;
            }
            const float value = row[total_key_dim * 2 + head * head_dim + lane];
            const float delta = (value - memory) * beta;
            for (int key_index = 0; key_index < head_dim; ++key_index) {
                const float key = row[total_key_dim + key_offset + key_index]
                    * key_inverse_norm;
                const int state_index =
                    (head * head_dim + key_index) * head_dim + lane;
                state[state_index] += key * delta;
                core += state[state_index]
                    * row[key_offset + key_index] * query_inverse_norm;
            }
        }
        core_values[lane] = lane < head_dim ? core : 0.0f;
        __syncthreads();
        if (lane == 0) {
            float square = 0.0f;
            for (int index = 0; index < head_dim; ++index)
                square += core_values[index] * core_values[index];
            inverse_rms = rsqrtf(square / (float)head_dim + epsilon);
        }
        __syncthreads();
        if (lane < head_dim) {
            const int output_index = token * value_heads * head_dim + head * head_dim + lane;
            const float gate = gates[output_index];
            const float logistic =
                1.0f / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))));
            output[output_index] = core * inverse_rms * norm_weights[lane]
                * (gate_sigmoid ? logistic : gate * logistic);
        }
        __syncthreads();
    }
}

extern "C" __global__
void qwen_attention_query(
    const float* projected, const float* norm_weights,
    float* queries, float* gates, const int heads,
    const int head_dim, const int rotary_dim, const int position,
    const float theta, const float epsilon
) {
    const int head = blockIdx.x;
    if (head >= heads) return;
    const float* source = projected + head * 2 * head_dim;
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
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(        queries[head * head_dim + index] = value;
        gates[head * head_dim + index] = source[head_dim + index];
    }
}

extern "C" __global__
void qwen_attention_key(
    const float* projected, const float* norm_weights,
    float* keys, const int heads, const int head_dim,
    const int rotary_dim, const int position,
    const float theta, const float epsilon
) {
    const int head = blockIdx.x;
    if (head >= heads) return;
    const float* source = projected + head * head_dim;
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
        keys[head * head_dim + index] = value;
    }
}

extern "C" __global__
void qwen_attention_gate(
    const float* attended, const float* gates, float* output,
    const int elements
) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < elements; index += blockDim.x * gridDim.x)
        output[index] = attended[index]
            / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gates[index]))));
}

// YaRN interpolation ramp. Pairs below `low` extrapolate (plain RoPE, so the
// high-frequency channels keep their trained resolution), pairs above `high`
// interpolate by the full context-scaling factor, and the band between the two
// blends. `low`/`high` are the correction dimensions the host derives from
// beta_fast/beta_slow.
__device__ __forceinline__ float laguna_yarn_ramp(
    const float low, const float high, const int pair
) {
    const float y = ((float)pair - low) / fmaxf(0.001f, high - low);
    return 1.0f - fminf(1.0f, fmaxf(0.0f, y));
}

// One rotation angle, YaRN-corrected when ext_factor is non-zero. With
// ext_factor 0 and freq_scale 1 this reduces exactly to the plain RoPE angle
// the Qwen kernels use, so sliding-window layers stay bit-comparable.
__device__ __forceinline__ void laguna_rope_angle(
    const int pair, const int rotary_dim, const int position,
    const float theta, const float freq_scale, const float ext_factor,
    const float mscale, const float corr_low, const float corr_high,
    float* cos_out, float* sin_out
) {
    const float extrapolated = (float)position
        / powf(theta, 2.0f * (float)pair / (float)rotary_dim);
    float angle = freq_scale * extrapolated;
    if (ext_factor != 0.0f) {
        const float mix = laguna_yarn_ramp(corr_low, corr_high, pair) * ext_factor;
        angle = angle * (1.0f - mix) + extrapolated * mix;
    }
    *cos_out = cosf(angle) * mscale;
    *sin_out = sinf(angle) * mscale;
}

// Laguna Q/K projection tail: per-head RMS norm against learned weights, then
// RoPE over the leading `rotary_dim` channels. Channels past rotary_dim pass
// through unrotated, which is how the full-attention layers use 64 of their 128
// head channels. Q and K differ only in head count, so both use this kernel.
extern "C" __global__
void laguna_head_norm_rope(
    const float* projected, const float* norm_weights, float* output,
    const int heads, const int head_dim, const int rotary_dim,
    const int position, const float theta, const float epsilon,
    const float freq_scale, const float ext_factor, const float mscale,
    const float corr_low, const float corr_high
) {
    const int head = blockIdx.x;
    if (head >= heads) return;
    const float* source = projected + head * head_dim;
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
            const int partner = index < half ? index + half : index - half;
            const float other =
                source[partner] * inverse_rms * norm_weights[partner];
            float cos_angle, sin_angle;
            laguna_rope_angle(pair, rotary_dim, position, theta, freq_scale,
                              ext_factor, mscale, corr_low, corr_high,
                              &cos_angle, &sin_angle);
            value = index < half
                ? value * cos_angle - other * sin_angle
                : value * cos_angle + other * sin_angle;
        }
        output[head * head_dim + index] = value;
    }
}

// Laguna's attention output gate is one softplus-activated scalar per head,
// broadcast over that head's channels, applied before the output projection.
extern "C" __global__
void laguna_attention_gate(
    const float* attended, const float* gates, float* output,
    const int heads, const int head_dim
) {
    const int elements = heads * head_dim;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < elements; index += blockDim.x * gridDim.x) {
        const float gate = gates[index / head_dim];
        // softplus; the linear branch keeps expf from overflowing for large
        // gates, where log1p(exp(x)) is x to well within float precision.
        const float scale = gate > 20.0f ? gate : log1pf(expf(gate));
        output[index] = attended[index] * scale;
    }
}

// K2-Horizon elementwise softplus attention gate:
// g(x) = (1 / ln 2) * softplus(x * ln 2) = (1 / ln 2) * ln(1 + exp(x * ln 2))
extern "C" __global__
void k2_attention_gate(
    const float* attended, const float* gates, float* output,
    const int elements
) {
    constexpr float LN2 = 0.6931471805599453f;
    constexpr float ONE_OVER_LN2 = 1.4426950408889634f;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < elements; index += blockDim.x * gridDim.x) {
        const float x = gates[index];
        const float scaled_x = x * LN2;
        const float sp = scaled_x > 20.0f ? scaled_x : (scaled_x < -20.0f ? expf(scaled_x) : log1pf(expf(scaled_x)));
        output[index] = attended[index] * (sp * ONE_OVER_LN2);
    }
}

// K2-Horizon Q/K projection tail: plain half-split (NEOX / rotate_half) RoPE
// without per-head RMS normalization or learned norm weights.
// Channels past rotary_dim pass through unrotated.
extern "C" __global__
void k2_half_split_rope(
    const float* projected, float* output,
    const int heads, const int head_dim, const int rotary_dim,
    const int position, const float theta
) {
    const int head = blockIdx.x;
    if (head >= heads) return;
    const float* source = projected + head * head_dim;
    float* out = output + head * head_dim;
    const int half = rotary_dim / 2;
    for (int pair = threadIdx.x; pair < half; pair += blockDim.x) {
        const float v0 = source[pair];
        const float v1 = source[pair + half];
        const float angle = (float)position / powf(theta, 2.0f * (float)pair / (float)rotary_dim);
        const float cos_a = cosf(angle);
        const float sin_a = sinf(angle);
        out[pair] = v0 * cos_a - v1 * sin_a;
        out[pair + half] = v1 * cos_a + v0 * sin_a;
    }
    for (int i = rotary_dim + threadIdx.x; i < head_dim; i += blockDim.x) {
        out[i] = source[i];
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(// Muse Glimmer Q/K projection tail: per-head RMS norm against learned weights,
// then RoPE over the leading `rotary_dim` channels.
//
// Two things differ from the Laguna kernel above and neither is cosmetic.
// First, the rotation pairs *consecutive* channels (2i, 2i+1) rather than
// splitting the head in half -- llama.cpp calls this NORM rope, and the
// conversion script unpermutes the HF weights specifically to feed it. Running
// the half-split form here produces fluent-looking but wrong text.
// Second, `rotary_dim` of 0 skips the rotation entirely, which is how the
// full-attention layers run NoPE while the sliding-window layers rotate.
//
// The q_norm weights carry the model's `qk_scale_factor` broadcast across the
// head (the k_norm weights are ones), so the scale rides in for free here and
// the attention scale stays the plain 1/sqrt(head_dim).
extern "C" __global__
void muse_head_norm_rope(
    const float* projected, const float* norm_weights, float* output,
    const int heads, const int head_dim, const int rotary_dim,
    const int position, const float theta, const float epsilon
) {
    const int head = blockIdx.x;
    if (head >= heads) return;
    const float* source = projected + head * head_dim;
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
            const int pair = index >> 1;
            const int partner = index ^ 1;
            const float other =
                source[partner] * inverse_rms * norm_weights[partner];
            const float angle = (float)position
                / powf(theta, 2.0f * (float)pair / (float)rotary_dim);
            const float cos_angle = cosf(angle), sin_angle = sinf(angle);
            value = (index & 1)
                ? value * cos_angle + other * sin_angle
                : value * cos_angle - other * sin_angle;
        }
        output[head * head_dim + index] = value;
    }
}

// Muse Glimmer's output multiplier and tanh logit softcap, fused.
//
// Both are monotonic, so neither can move an argmax and the greedy decode path
// skips this entirely. It runs for sampling, where the compression genuinely
// changes the distribution that temperature and top-p see.
extern "C" __global__
void muse_logit_softcap(
    float* logits, const int vocabulary, const float scale, const float softcap
) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < vocabulary; index += blockDim.x * gridDim.x) {
        const float scaled = logits[index] * scale;
        logits[index] = softcap > 0.0f ? softcap * tanhf(scaled / softcap) : scaled;
    }
}

// Sigmoid-gated top-k routing with a score-correction bias (DeepSeek-V3 style,
// which Laguna shares). Selection ranks on score + bias, but the returned
// weights are the unbiased sigmoid scores: the bias steers load balancing only
// and must not reach the expert combination.
extern "C" __global__
void route_topk_sigmoid_bias(
    const float* logits,
    const float* bias,
    int* selected,
    float* routing_weights,
    const int experts,
    const int top_k,
    const int normalize,
    const float weight_scale
) {
    extern __shared__ float shared[];
    float* scores = shared;              // unbiased sigmoid probabilities
    float* ranking = shared + experts;   // selection scores, consumed in place
    for (int index = threadIdx.x; index < experts; index += blockDim.x) {
        const float probability = 1.0f / (1.0f + expf(-logits[index]));
        scores[index] = probability;
        ranking[index] = probability + (bias ? bias[index] : 0.0f);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int rank = 0; rank < top_k; ++rank) {
            int best_index = 0;
            float best_value = -3.402823466e+38F;
            for (int expert = 0; expert < experts; ++expert) {
                if (ranking[expert] > best_value) {
                    best_value = ranking[expert];
                    best_index = expert;
                }
            }
            selected[rank] = best_index;
            routing_weights[rank] = scores[best_index];
            total += scores[best_index];
            ranking[best_index] = -3.402823466e+38F;
        }
        const float inverse =
            normalize && total > 0.0f ? weight_scale / total : weight_scale;
        for (int rank = 0; rank < top_k; ++rank) routing_weights[rank] *= inverse;
    }
}

// Row-batched Laguna attention gate: one softplus scalar per (row, head),
// broadcast over that head's channels across the whole prefill chunk.
extern "C" __global__
void laguna_attention_gate_rows(
    const float* attended, const float* gates, float* output,
    const int rows, const int heads, const int head_dim
) {
    const long long elements = (long long)rows * heads * head_dim;
    for (long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < elements; index += (long long)blockDim.x * gridDim.x) {
        const float gate = gates[index / head_dim];
        const float scale = gate > 20.0f ? gate : log1pf(expf(gate));
        output[index] = attended[index] * scale;
    }
}

// Row-batched counterpart of route_topk_sigmoid_bias: one block routes one
// token, so a whole prefill chunk routes in a single launch.
extern "C" __global__
void route_topk_sigmoid_bias_rows(
    const float* logits,
    const float* bias,
    int* selected,
    float* routing_weights,
    const int rows,
    const int experts,
    const int top_k,
    const int normalize,
    const float weight_scale
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ float shared[];
    float* scores = shared;
    float* ranking = shared + experts;
    const float* row_logits = logits + (long long)row * experts;
    for (int index = threadIdx.x; index < experts; index += blockDim.x) {
        const float probability = 1.0f / (1.0f + expf(-row_logits[index]));
        scores[index] = probability;
        ranking[index] = probability + (bias ? bias[index] : 0.0f);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int* row_selected = selected + (long long)row * top_k;
        float* row_weights = routing_weights + (long long)row * top_k;
        float total = 0.0f;
        for (int rank = 0; rank < top_k; ++rank) {
            int best_index = 0;
            float best_value = -3.402823466e+38F;
            for (int expert = 0; expert < experts; ++expert) {
                if (ranking[expert] > best_value) {
                    best_value = ranking[expert];
                    best_index = expert;
                }
            }
            row_selected[rank] = best_index;
            row_weights[rank] = scores[best_index];
            total += scores[best_index];
            ranking[best_index] = -3.402823466e+38F;
        }
        const float inverse =
            normalize && total > 0.0f ? weight_scale / total : weight_scale;
        for (int rank = 0; rank < top_k; ++rank) row_weights[rank] *= inverse;
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// LFM2 gated short convolution, one token. `projected` is in_proj's output,
// [b | c | x] each `channels` wide; the block computes c * conv(b * x) with a
// depthwise causal kernel and no activation. The state holds the previous
// kernel_size-1 values of b * x per channel, oldest first, and the taps are
// [channel][kernel] with the oldest tap first -- ggml's {l_cache, hidden}
// layout, which is also the order ggml_ssm_conv and torch's Conv1d apply.
extern "C" __global__
void lfm2_conv_step(
    const float* projected, const float* weights, float* state,
    float* output, const int channels, const int kernel_size
) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const int history = kernel_size - 1;
    float* channel_state = state + (long long)channel * history;
    const float* taps = weights + (long long)channel * kernel_size;
    const float bx = projected[channel] * projected[2 * channels + channel];
    float value = taps[history] * bx;
    for (int index = 0; index < history; ++index)
        value += taps[index] * channel_state[index];
    for (int index = 0; index + 1 < history; ++index)
        channel_state[index] = channel_state[index + 1];
    if (history > 0) channel_state[history - 1] = bx;
    output[channel] = projected[channels + channel] * value;
}

// Row-batched lfm2_conv_step: one thread per channel walks the chunk's rows in
// order, so the state each row reads is the one the row before it left, and
// the chunk ends with exactly the state token-by-token decode would.
extern "C" __global__
void lfm2_conv_rows(
    const float* projected, const float* weights, float* state,
    float* output, const int rows, const int channels, const int kernel_size
) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const int history = kernel_size - 1;
    float* channel_state = state + (long long)channel * history;
    const float* taps = weights + (long long)channel * kernel_size;
    for (int row = 0; row < rows; ++row) {
        const float* source = projected + (long long)row * 3 * channels;
        const float bx = source[channel] * source[2 * channels + channel];
        float value = taps[history] * bx;
        for (int index = 0; index < history; ++index)
            value += taps[index] * channel_state[index];
        for (int index = 0; index + 1 < history; ++index)
            channel_state[index] = channel_state[index + 1];
        if (history > 0) channel_state[history - 1] = bx;
        output[(long long)row * channels + channel] = source[channels + channel] * value;
    }
}

// Nemotron H Mamba-2. `projected` is ssm_in's whole output with the segment
// order the conversion fixes (z | x | B | C | dt), so the conv part points
// `d_inner` channels in and covers x + B + C; the conv is llama.cpp's
// depthwise causal one with the tap block {channel, tap}, bias added after and
// silu on top, and the ring holds the previous kernel_size-1 raw values of
// that same segment per channel.
extern "C" __global__
void nemotron_ssm_conv_step(
    const float* projected, const float* weights, const float* bias,
    float* state, float* output, const int channels, const int kernel_size
) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const int history = kernel_size - 1;
    float* channel_state = state + (long long)channel * history;
    const float* taps = weights + (long long)channel * kernel_size;
    const float raw = projected[channel];
    float value = taps[history] * raw;
    for (int index = 0; index < history; ++index)
        value += taps[index] * channel_state[index];
    for (int index = 0; index + 1 < history; ++index)
        channel_state[index] = channel_state[index + 1];
    if (history > 0) channel_state[history - 1] = raw;
    if (bias) value += bias[channel];
    // silu over the whole x|B|C, spelt out rather than through a helper so the
    // host translation needs no device functions of its own.
    output[channel] = value / (1.0f + expf(-value));
}

// Row-batched twin of nemotron_ssm_conv_step: as in lfm2_conv_rows the thread
// per channel walks the chunk's rows in order, so the state the chunk ends
// with is the one decode would leave. `projected` is row-major, each row one
// full ssm_in output.
extern "C" __global__
void nemotron_ssm_conv_rows(
    const float* projected, const float* weights, const float* bias,
    float* state, float* output, const int rows, const int channels,
    const int kernel_size, const long long row_stride
) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const int history = kernel_size - 1;
    float* channel_state = state + (long long)channel * history;
    const float* taps = weights + (long long)channel * kernel_size;
    for (int row = 0; row < rows; ++row) {
        const float* source = projected + (long long)row * row_stride + channel;
        const float raw = *source;
        float value = taps[history] * raw;
        for (int index = 0; index < history; ++index)
            value += taps[index] * channel_state[index];
        for (int index = 0; index + 1 < history; ++index)
            channel_state[index] = channel_state[index + 1];
        if (history > 0) channel_state[history - 1] = raw;
        if (bias) value += bias[channel];
        output[(long long)row * channels + channel] =
            value / (1.0f + expf (-value));
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// The selective scan, one thread per (head, channel-within-head) row. The
// state cell for row (h, i1), state index i0 sits at
// ((h * head_dim + i1) * d_state + i0), the llama.cpp i1/nc layout; decay is
// exp(softplus(dt + dt_bias) * A[h]) applied to the whole row's cells and the
// driving term is x * softplus(dt) (B per head-group, heads repeated over
// groups as h / (n_heads / n_groups)). y gets the D skip and the silu(z) gate
// folded in here: llama.cpp applies them as separate elementwise ops straight
// after the scan, so collapsing them saves the pass without moving any math.
// dt is read raw from the projection tail; scale was folded into the whole
// ssm_in output before the conv, matching llama.cpp's scaled mul_mat.
extern "C" __global__
void nemotron_ssm_step(
    const float* xbc, const float* dt, const float* dt_bias, const float* a,
    const float* d, const float* z, float* state, float* output,
    const int n_heads, const int head_dim, const int d_state,
    const int n_groups
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int head = row / head_dim;
    if (head >= n_heads) return;
    const int i1 = row % head_dim;
    const int heads_per_group = n_heads / n_groups;
    const int group = head / heads_per_group;
    // dt arrives raw from the projection tail; the ssm_dt bias joins before
    // softplus, llama.cpp's `ggml_add(dt, ssm_dt_b)` inside build_mamba2_layer.
    const float dt_raw = dt[head] + (dt_bias ? dt_bias[head] : 0.0f);
    const float gated_dt = dt_raw > 20.0f
        ? dt_raw
        : log1pf(expf(dt_raw));
    const float decay = expf(gated_dt * a[head]);
    const float x_dt = xbc[row] * gated_dt;
    const float* channel_b = xbc + n_heads * head_dim + group * d_state;
    const float* channel_c = xbc + n_heads * head_dim + n_groups * d_state +
        group * d_state;
    float* cell = state + (long long)row * d_state;
    float value = 0.0f;
    for (int i0 = 0; i0 < d_state; ++i0) {
        const float next = cell[i0] * decay + channel_b[i0] * x_dt;
        value += next * channel_c[i0];
        cell[i0] = next;
    }
    value += xbc[row] * d[head];
    // silu(z) gate, spelt out so the host translation needs no device
    // functions of its own.
    const float gate = z[row];
    output[row] = value * gate / (1.0f + expf(-gate));
}

// Row-batched scan, same state layout: the thread per (head, channel-within-
// head) row walks the chunk's rows in order, so the chunk ends with exactly
// the state token-by-token decode would leave. Each row's x|B|C sits in
// row-major `xbc` (`d_inner + 2*n_group*d_state` channels, `xbc_stride` apart),
// already bias-added and silu'd; x is this thread's channel, so d_inner is
// just n_heads*head_dim. dt is each row's projection tail (dt_bias added
// here), z each row's projection head; the D skip and the silu(z) gate fold
// in before the strided per-row write, mirroring the decode kernel.
extern "C" __global__
void nemotron_ssm_scan_rows(
    const float* xbc, const long long xbc_stride,
    const float* dt, const long long dt_stride,
    const float* z, const long long z_stride,
    const float* dt_bias, const float* a, const float* d,
    float* state, float* output, const long long output_stride,
    const int rows, const int n_heads, const int head_dim,
    const int d_state, const int n_groups
) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    const int head = channel / head_dim;
    if (head >= n_heads) return;
    const int heads_per_group = n_heads / n_groups;
    const int group = head / heads_per_group;
    const float decay_a = a[head];
    const float d_value = d[head];
    const float bias = dt_bias ? dt_bias[head] : 0.0f;
    float* cell = state + (long long)channel * d_state;
    const long long level = (long long)(n_heads * head_dim)
        + (long long)(group * d_state);
    for (int row = 0; row < rows; ++row) {
        const float raw = dt[(long long)row * dt_stride + head] + bias;
        const float gated_dt = raw > 20.0f ? raw : log1pf(expf(raw));
        const float decay = expf(gated_dt * decay_a);
        const float x = xbc[(long long)row * xbc_stride + channel];
        const float x_dt = x * gated_dt;
        const float* channel_b = xbc + (long long)row * xbc_stride + level;
        const float* channel_c = xbc + (long long)row * xbc_stride + level +
            (long long)(n_groups * d_state);
        float value = 0.0f;
        for (int index = 0; index < d_state; ++index) {
            const float next = cell[index] * decay + channel_b[index] * x_dt;
            value += next * channel_c[index];
            cell[index] = next;
        }
        value += x * d_value;
        // silu(z) gate, spelt out rather than through a helper so the host
        // translation needs no device functions of its own.
        const float gate = z[(long long)row * z_stride + channel];
        output[(long long)row * output_stride + channel] =
            value * gate / (1.0f + expf(-gate));
    }
}

// The same scan with a warp per channel instead of a thread. The thread form
// ran 4096 threads in all (d_inner of Cascade/Bolt) and walked each channel's
// 128-value state through global memory on every row, which made it the
// largest kernel of a Nemotron prefill (1.9 s of a 6 s 2.6K-token prompt).
// Here lane l keeps state values l, l+32, ... in registers for the whole
// chunk, reads its slice of B and C coalesced, and the per-row output is a
// warp sum. Same arithmetic per state value; only the d_state sum is taken
// in a different order. d_state must be a multiple of 32, at most 256.
extern "C" __global__
void nemotron_ssm_scan_rows_warp(
    const float* xbc, const long long xbc_stride,
    const float* dt, const long long dt_stride,
    const float* z, const long long z_stride,
    const float* dt_bias, const float* a, const float* d,
    float* state, float* output, const long long output_stride,
    const int rows, const int n_heads, const int head_dim,
    const int d_state, const int n_groups
) {
    const int lane = threadIdx.x & 31;
    const int channel = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int head = channel / head_dim;
    if (head >= n_heads) return;
    const int heads_per_group = n_heads / n_groups;
    const int group = head / heads_per_group;
    const float decay_a = a[head];
    const float d_value = d[head];
    const float bias = dt_bias ? dt_bias[head] : 0.0f;
    const int per_lane = d_state >> 5;
    float* cell = state + (long long)channel * d_state;
    float held[8];
    for (int k = 0; k < 8; ++k)
        held[k] = k < per_lane ? cell[lane + 32 * k] : 0.0f;
    const long long level = (long long)(n_heads * head_dim)
        + (long long)(group * d_state);
    for (int row = 0; row < rows; ++row) {
        const float raw = dt[(long long)row * dt_stride + head] + bias;
        const float gated_dt = raw > 20.0f ? raw : log1pf(expf(raw));
        const float decay = expf(gated_dt * decay_a);
        const float x = xbc[(long long)row * xbc_stride + channel];
        const float x_dt = x * gated_dt;
        const float* channel_b = xbc + (long long)row * xbc_stride + level;
        const float* channel_c = channel_b + (long long)(n_groups * d_state);
        float value = 0.0f;
        for (int k = 0; k < 8; ++k) {
            if (k >= per_lane) break;
            const int index = lane + 32 * k;
            const float next = held[k] * decay + channel_b[index] * x_dt;
            value += next * channel_c[index];
            held[k] = next;
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffffu, value, offset);
        if (lane == 0) {
            value += x * d_value;
            const float gate = z[(long long)row * z_stride + channel];
            output[(long long)row * output_stride + channel] =
                value * gate / (1.0f + expf(-gate));
        }
    }
    for (int k = 0; k < 8; ++k)
        if (k < per_lane) cell[lane + 32 * k] = held[k];
}

// relu(x)^2, the MoE activation of every Nemotron H expert (there is no gate
// projection in a latent-MoE bridge).
extern "C" __global__
void nemotron_relu2_mul(
    const float* input, float* output, const int elements
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    const float value = input[index];
    output[index] = value > 0.0f ? value * value : 0.0f;
}

// Strided rows twin for prefill: relu(x)^2 written back row by row, so the
// routed-expert or shared-expert projection output does not have to be
// re-copied into a compact buffer first.
extern "C" __global__
void nemotron_relu2_rows(
    const float* input, const long long input_stride,
    float* output, const long long output_stride,
    const int rows, const int width
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= rows * width) return;
    const int row = index / width, column = index % width;
    const float value = input[(long long)row * input_stride + column];
    output[(long long)row * output_stride + column] =
        value > 0.0f ? value * value : 0.0f;
}

// The Mamba epilogue: grouped RMS norm over d_inner channels, one block per
// n_group chunk. Every chunk of d_inner/n_group channels gets its own RMS;
// the ssm_norm weight {d_inner/n_group, n_group} laid out ggml row-major
// indexes them as plain global channels, so weight[base + index] is exact.
extern "C" __global__
void nemotron_ssm_norm(
    const float* y, const float* weights, float* output,
    const int d_inner, const int n_groups, const float epsilon
) {
    const int chunk = d_inner / n_groups;
    const int base = blockIdx.x * chunk;
    float partial = 0.0f;
    for (int index = threadIdx.x; index < chunk; index += blockDim.x)
        partial += y[base + index] * y[base + index];
    // block_reduce_sum leaves the total in thread 0 only.
    __shared__ float inverse;
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) inverse = rsqrtf(partial / (float)chunk + epsilon);
    __syncthreads();
    for (int index = threadIdx.x; index < chunk; index += blockDim.x)
        output[base + index] = y[base + index] * inverse * weights[base + index];
}

// Row-batched twin: one block per (row, group), strided both sides.
extern "C" __global__
void nemotron_ssm_norm_rows(
    const float* y, const long long y_stride, const float* weights,
    float* output, const long long output_stride,
    const int rows, const int d_inner, const int n_groups,
    const float epsilon
) {
    const int row = blockIdx.y;
    if (row >= rows) return;
    const int chunk = d_inner / n_groups;
    const long long base = (long long)row * y_stride + (long long)blockIdx.x * chunk;
    float partial = 0.0f;
    for (int index = threadIdx.x; index < chunk; index += blockDim.x)
        partial += y[base + index] * y[base + index];
    __shared__ float inverse;
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) inverse = rsqrtf(partial / (float)chunk + epsilon);
    __syncthreads();
    const long long output_base =
        (long long)row * output_stride + (long long)blockIdx.x * chunk;
    for (int index = threadIdx.x; index < chunk; index += blockDim.x)
        output[output_base + index] = y[base + index] * inverse *
            weights[(long long)blockIdx.x * chunk + index];
}

extern "C" __global__
void qwen_shared_scale(
    const float* input, const float* gate,
    float* shared, const int elements
) {
    float partial = 0.0f;
    for (int index = threadIdx.x; index < elements; index += blockDim.x)
        partial += input[index] * gate[index];
    partial = block_reduce_sum(partial);
    __shared__ float scale;
    if (threadIdx.x == 0) scale = 1.0f / (1.0f + expf(-partial));
    __syncthreads();
    for (int index = threadIdx.x; index < elements; index += blockDim.x)
        shared[index] *= scale;
}

extern "C" __global__
void qwen_shared_scale_bf16(
    const float* input, const unsigned short* gate,
    float* shared, const int elements
) {
    float partial = 0.0f;
    for (int index = threadIdx.x; index < elements; index += blockDim.x) {
        const unsigned int bits = ((unsigned int)gate[index]) << 16;
        partial += input[index] * __uint_as_float(bits);
    }
    partial = block_reduce_sum(partial);
    __shared__ float scale;
    if (threadIdx.x == 0) scale = 1.0f / (1.0f + expf(-partial));
    __syncthreads();
    for (int index = threadIdx.x; index < elements; index += blockDim.x)
        shared[index] *= scale;
}

extern "C" __global__
void delta_conv_chunk(
    const float* mixed_qkv, const float* weights, float* state,
    float* output, const int tokens, const int channels,
    const int kernel_size
) {
    // Thread-per-channel variant of delta_conv_sequence for prefill chunks:
    // the window state stays in registers across the token loop instead of
    // one single-thread block per channel.
    //
    // gridDim.y splits the tokens into segments. A single one leaves 32
    // blocks for a 8192-channel layer, each thread walking every token of
    // the chunk one load at a time. A segment starts its window from the
    // inputs just before it -- this chunk's, or the saved state's for the
    // first kernel_size-1 tokens -- so every output sees the same window and
    // sums it in the same order as the single walk. Only segment 0 reads the
    // old state, so segment 0 is also the one that writes the new one.
    //
    // The arrays are right-aligned in eight slots and only ever indexed by
    // unrolled constants, so they stay in registers: indexed by kernel_size
    // they went to local memory, and that is where the run-to-run spread
    // came from (0.08 s or 0.63 s a 16K chunk, whole runs at one or the
    // other). Slot j holds tap j - (8 - kernel_size); the sum runs over the
    // live slots in ascending tap order, as before.
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels || kernel_size > 8) return;
    const int lead = 8 - kernel_size;
    float window[8], taps[8];
    float* channel_state = state + channel * kernel_size;
    const float* channel_weights = weights + channel * kernel_size;
    const int segment = (tokens + gridDim.y - 1) / gridDim.y;
    const int begin = blockIdx.y * segment;
    const int end = begin + segment < tokens ? begin + segment : tokens;
    // Tap i of the window before token `begin` is input begin - kernel_size
    // + i; inputs before the chunk are the state's (state[k + j] is input
    // j < 0).
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const int index = slot - lead;
        window[slot] = 0.0f;
        taps[slot] = 0.0f;
        if (index >= 0) {
            const int input = begin - kernel_size + index;
            window[slot] = input < 0
                ? channel_state[kernel_size + input]
                : mixed_qkv[(long long)input * channels + channel];
            taps[slot] = channel_weights[index];
        }
    }
    float saved[8];
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const int index = slot - lead;
        saved[slot] = 0.0f;
        if (blockIdx.y == 0 && index >= 0) {
            const int input = tokens - kernel_size + index;
            saved[slot] = input < 0
                ? channel_state[kernel_size + input]
                : mixed_qkv[(long long)input * channels + channel];
        }
    }
    for (int token = begin; token < end; ++token) {
#pragma unroll
        for (int slot = 0; slot + 1 < 8; ++slot)
            window[slot] = window[slot + 1];
        window[7] = mixed_qkv[(long long)token * channels + channel];
        float value = 0.0f;
#pragma unroll
        for (int slot = 0; slot < 8; ++slot)
            if (slot >= lead) value += window[slot] * taps[slot];
        output[(long long)token * channels + channel] = value / (1.0f + expf(-value));
    }
    if (blockIdx.y == 0)
#pragma unroll
        for (int slot = 0; slot < 8; ++slot)
            if (slot >= lead) channel_state[slot - lead] = saved[slot];
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
extern "C" __global__
void qwen_delta_scan_prologue(
    const float* convolved, const float* beta_logits, const float* decay_logits,
    const float* decay_coefficients, const float* dt_bias,
    float* norm_query, float* norm_key, float* beta_out, float* decay_out,
    const int rows, const int key_heads, const int value_heads
) {
    // Per-token work hoisted out of the scan below. In the scan these ran on
    // lane 0 of every block -- two rsqrtf, an expf, a log1pf and another expf --
    // while the other 127 threads sat at a barrier, once per token per value
    // head. Two thirds of that was redundant on top: the normalizers belong to
    // a KEY head, and every value head sharing it recomputed them, which is 2x
    // at 32 value heads over 16 key heads. Here each key head does it once, in
    // parallel over tokens, and the scan reads the answers.
    //
    // The expressions and the reduction order are copied exactly, and a float
    // survives a store and a load unchanged, so the scan's output is
    // bit-identical with or without this. Worth 436.8 -> 315.4 us per layer
    // chunk on the 27B, measured standalone.
    //
    // Grid (rows, key_heads), block 128.
    const int token = blockIdx.x;
    const int key_head = blockIdx.y;
    const int lane = threadIdx.x;
    const int total_key_dim = key_heads * 128;
    const int key_offset = key_head * 128;
    const float* row = convolved
        + (long long)token * (total_key_dim * 2 + value_heads * 128);
    const float query_raw = row[key_offset + lane];
    const float key_raw = row[total_key_dim + key_offset + lane];
    float query_partial = query_raw * query_raw;
    float key_partial = key_raw * key_raw;
    for (int offset = 16; offset > 0; offset >>= 1) {
        query_partial += __shfl_down_sync(0xffffffff, query_partial, offset);
        key_partial += __shfl_down_sync(0xffffffff, key_partial, offset);
    }
    __shared__ float query_sums[4], key_sums[4];
    __shared__ float query_inverse_norm, key_inverse_norm;
    if ((lane & 31) == 0) {
        query_sums[lane >> 5] = query_partial;
        key_sums[lane >> 5] = key_partial;
    }
    __syncthreads();
    if (lane == 0) {
        const float query_square = query_sums[0] + query_sums[1] + query_sums[2] + query_sums[3];
        const float key_square = key_sums[0] + key_sums[1] + key_sums[2] + key_sums[3];
        query_inverse_norm = rsqrtf(query_square + 1.0e-6f) * rsqrtf(128.0f);
        key_inverse_norm = rsqrtf(key_square + 1.0e-6f);
    }
    __syncthreads();
    const long long vector_index =
        (long long)token * total_key_dim + key_offset + lane;
    norm_query[vector_index] = query_raw * query_inverse_norm;
    norm_key[vector_index] = key_raw * key_inverse_norm;
    // The two gate scalars are per value head, so one block does all of them.
    if (key_head == 0)
        for (int head = lane; head < value_heads; head += 128) {
            const long long index = (long long)token * value_heads + head;
            beta_out[index] = 1.0f / (1.0f + expf(-beta_logits[index]));
            const float softplus_input = decay_logits[index] + dt_bias[head];
            const float softplus = softplus_input > 20.0f
                ? softplus_input : log1pf(expf(softplus_input));
            decay_out[index] = expf(decay_coefficients[head] * softplus);
        }
}

extern "C" __global__
void qwen_delta_recurrent_chunk(
    const float* convolved, const float* gates,
    const float* beta_logits, const float* decay_logits,
    const float* decay_coefficients, const float* dt_bias,
    const float* norm_weights, float* state, float* output,
    const int rows, const int key_heads, const int value_heads,
    const int head_dim, const float epsilon,
    const int gate_sigmoid  // see qwen_delta_recurrent
) {
    // DeltaNet recurrence over a whole prefill chunk with the per-head state
    // matrix held in registers: the sequential token loop stays on-chip
    // instead of two global read-modify-write passes over the state per
    // token. Requires head_dim == 128 (host falls back to the _rows kernel
    // otherwise). Launch: grid value_heads, block 128.
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    if (head >= value_heads || head_dim != 128) return;
    const int key_head = head % key_heads;
    const int total_key_dim = key_heads * 128;
    const int key_offset = key_head * 128;
    float local_state[128];
    #pragma unroll
    for (int key = 0; key < 128; ++key)
        local_state[key] = state[(head * 128 + key) * 128 + lane];
    __shared__ float shared_key[128], shared_query[128];
    __shared__ float query_sums[4], key_sums[4], core_sums[4];
    __shared__ float beta, decay_scale, query_inverse_norm, key_inverse_norm, inverse_rms;
    for (int token = 0; token < rows; ++token) {
        const float* row = convolved
            + (long long)token * (total_key_dim * 2 + value_heads * 128);
        const float query_raw = row[key_offset + lane];
        const float key_raw = row[total_key_dim + key_offset + lane];
        float query_partial = query_raw * query_raw;
        float key_partial = key_raw * key_raw;
        for (int offset = 16; offset > 0; offset >>= 1) {
            query_partial += __shfl_down_sync(0xffffffff, query_partial, offset);
            key_partial += __shfl_down_sync(0xffffffff, key_partial, offset);
        }
        if ((lane & 31) == 0) {
            query_sums[lane >> 5] = query_partial;
            key_sums[lane >> 5] = key_partial;
        }
        __syncthreads();
        if (lane == 0) {
            const float query_square = query_sums[0] + query_sums[1] + query_sums[2] + query_sums[3];
            const float key_square = key_sums[0] + key_sums[1] + key_sums[2] + key_sums[3];
            query_inverse_norm = rsqrtf(query_square + 1.0e-6f) * rsqrtf(128.0f);
            key_inverse_norm = rsqrtf(key_square + 1.0e-6f);
            beta = 1.0f / (1.0f + expf(-beta_logits[token * value_heads + head]));
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(            const float softplus_input = decay_logits[token * value_heads + head] + dt_bias[head];
            const float softplus = softplus_input > 20.0f
                ? softplus_input : log1pf(expf(softplus_input));
            decay_scale = expf(decay_coefficients[head] * softplus);
        }
        __syncthreads();
        shared_key[lane] = key_raw * key_inverse_norm;
        shared_query[lane] = query_raw * query_inverse_norm;
        __syncthreads();
        const float value = row[total_key_dim * 2 + head * 128 + lane];
        float memory = 0.0f;
        #pragma unroll
        for (int key = 0; key < 128; ++key) {
            local_state[key] *= decay_scale;
            memory += local_state[key] * shared_key[key];
        }
        const float delta = (value - memory) * beta;
        float core = 0.0f;
        #pragma unroll
        for (int key = 0; key < 128; ++key) {
            local_state[key] += shared_key[key] * delta;
            core += local_state[key] * shared_query[key];
        }
        float core_partial = core * core;
        for (int offset = 16; offset > 0; offset >>= 1)
            core_partial += __shfl_down_sync(0xffffffff, core_partial, offset);
        if ((lane & 31) == 0) core_sums[lane >> 5] = core_partial;
        __syncthreads();
        if (lane == 0) {
            const float square = core_sums[0] + core_sums[1] + core_sums[2] + core_sums[3];
            inverse_rms = rsqrtf(square / 128.0f + epsilon);
        }
        __syncthreads();
        const int output_index = token * value_heads * 128 + head * 128 + lane;
        const float gate = gates[output_index];
        const float logistic =
            1.0f / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))));
        output[output_index] = core * inverse_rms * norm_weights[lane]
            * (gate_sigmoid ? logistic : gate * logistic);
        __syncthreads();
    }
    #pragma unroll
    for (int key = 0; key < 128; ++key)
        state[(head * 128 + key) * 128 + lane] = local_state[key];
}

extern "C" __global__
void qwen_delta_recurrent_chunk_pre(
    const float* convolved, const float* gates,
    const float* beta_pre, const float* decay_pre,
    const float* norm_query, const float* norm_key,
    const float* norm_weights, float* state, float* output,
    const int rows, const int key_heads, const int value_heads,
    const int head_dim, const float epsilon,
    const int gate_sigmoid  // see qwen_delta_recurrent
) {
    // The twin of qwen_delta_recurrent_chunk that reads what
    // qwen_delta_scan_prologue computed instead of deriving it on lane 0 once
    // per token. Identical arithmetic in the same order, so identical output;
    // it just stops 127 threads waiting on one for five transcendentals and
    // two cross-lane reductions per token. Both kernels are kept: the host
    // takes this pair only where the workspace regions it borrows are sized.
    // The per-head state stays in registers exactly as in the original.
    // Requires head_dim == 128. Launch: grid value_heads, block 128.
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    if (head >= value_heads || head_dim != 128) return;
    const int key_head = head % key_heads;
    const int total_key_dim = key_heads * 128;
    const int key_offset = key_head * 128;
    float local_state[128];
    #pragma unroll
    for (int key = 0; key < 128; ++key)
        local_state[key] = state[(head * 128 + key) * 128 + lane];
    __shared__ float shared_key[128], shared_query[128];
    __shared__ float core_sums[4];
    __shared__ float inverse_rms;
    for (int token = 0; token < rows; ++token) {
        const float* row = convolved
            + (long long)token * (total_key_dim * 2 + value_heads * 128);
        const long long vector_index =
            (long long)token * total_key_dim + key_offset + lane;
        shared_key[lane] = norm_key[vector_index];
        shared_query[lane] = norm_query[vector_index];
        const long long scalar_index = (long long)token * value_heads + head;
        const float beta = beta_pre[scalar_index];
        const float decay_scale = decay_pre[scalar_index];
        __syncthreads();
        const float value = row[total_key_dim * 2 + head * 128 + lane];
        float memory = 0.0f;
        #pragma unroll
        for (int key = 0; key < 128; ++key) {
            local_state[key] *= decay_scale;
            memory += local_state[key] * shared_key[key];
        }
        const float delta = (value - memory) * beta;
        float core = 0.0f;
        #pragma unroll
        for (int key = 0; key < 128; ++key) {
            local_state[key] += shared_key[key] * delta;
            core += local_state[key] * shared_query[key];
        }
        float core_partial = core * core;
        for (int offset = 16; offset > 0; offset >>= 1)
            core_partial += __shfl_down_sync(0xffffffff, core_partial, offset);
        if ((lane & 31) == 0) core_sums[lane >> 5] = core_partial;
        __syncthreads();
        if (lane == 0) {
            const float square = core_sums[0] + core_sums[1] + core_sums[2] + core_sums[3];
            inverse_rms = rsqrtf(square / 128.0f + epsilon);
        }
        __syncthreads();
        const int output_index = token * value_heads * 128 + head * 128 + lane;
        const float gate = gates[output_index];
        const float logistic =
            1.0f / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))));
        output[output_index] = core * inverse_rms * norm_weights[lane]
            * (gate_sigmoid ? logistic : gate * logistic);
        __syncthreads();
    }
    #pragma unroll
    for (int key = 0; key < 128; ++key)
        state[(head * 128 + key) * 128 + lane] = local_state[key];
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
extern "C" __global__
void bailing_q4k_matvec(
    const unsigned char* packed,
    const float* vector,
    float* output,
    const int input_size,
    const int output_size
) {
    // Q4_K matvec that unpacks a sub-block's scales ONCE instead of per
    // element.
    //
    // q4k_matvec_transposed calls q4k_value per value, and that function
    // re-derives the block offsets and reloads both f16 scales every time --
    // roughly five loads and two half-to-float conversions to produce four
    // bits. Measured, the existing kernel runs these shapes at 58-131 GB/s on
    // a card that does ~670: instruction-bound, not bandwidth-bound.
    //
    // Here each warp owns one 32-element sub-block and lane i takes element i,
    // so the scale unpack is amortized 32x and the quant byte load is the only
    // per-element memory traffic. Same arrangement as qwen_q4k_dot_row on the
    // CPU side, for the same reason.
    //
    // Requires input_size % 32 == 0, which the quantizer already guarantees.
    const int row = blockIdx.x;
    if (row >= output_size) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const long long row_base = (long long)row * input_size;
    const int sub_blocks = input_size >> 5;
    float partial = 0.0f;
    for (int sb = warp; sb < sub_blocks; sb += warps) {
        const long long absolute = row_base + (long long)sb * 32;
        const unsigned char* base = packed + (absolute >> 8) * 144;
        const int within = (int)(absolute & 255);
        const __half* halves = (const __half*)base;
        const float d = __half2float(halves[0]);
        const float dmin = __half2float(halves[1]);
        const unsigned char* scales = base + 4;
        const int group = within >> 6;
        const int half_index = (within >> 5) & 1;
        const int index = group * 2 + half_index;
        int scale, minimum;
        if (index < 4) {
            scale = scales[index] & 63;
            minimum = scales[index + 4] & 63;
        } else {
            scale = (scales[index + 4] & 15) | ((scales[index - 4] >> 6) << 4);
            minimum = (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4);
        }
        const unsigned char byte = base[16 + group * 32 + lane];
        const int quant = half_index == 0 ? (byte & 15) : (byte >> 4);
        partial += (d * scale * (float)quant - dmin * (float)minimum)
                 * vector[sb * 32 + lane];
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[row] = partial;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Small BailingMoE3 helpers. Each is the device half of a host function in
// flyweight_v2_bailing.hpp and is checked against it the same way.

extern "C" __global__
void bailing_copy(float* destination, const float* source, const int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x)
        destination[i] = source[i];
}

extern "C" __global__
void bailing_partial_rope(
    float* rows, const int heads, const int head_dim, const int rope_dim,
    const int position, const float theta
) {
    // Adjacent-pair (NORM) rotation over the trailing rope_dim channels. See
    // partial_rope_norm for why this is adjacent pairs and not the half-split
    // form the reference appears to use.
    const int head = blockIdx.x;
    if (head >= heads) return;
    float* span = rows + (long long)head * head_dim + (head_dim - rope_dim);
    for (int pair = threadIdx.x; pair * 2 < rope_dim; pair += blockDim.x) {
        const float exponent = (float)(2 * pair) / (float)rope_dim;
        // Accurate variants, not the __-prefixed fast-math intrinsics: the CPU
        // shim that compiles this corpus as host C++ does not define those, and
        // rope angle error compounds over long contexts.
        const float frequency = powf(theta, -exponent);
        const float angle = (float)position * frequency;
        const float cosine = cosf(angle), sine = sinf(angle);
        const float even = span[pair * 2], odd = span[pair * 2 + 1];
        span[pair * 2] = even * cosine - odd * sine;
        span[pair * 2 + 1] = odd * cosine + even * sine;
    }
}

extern "C" __global__
void bailing_split_query(
    const float* query, float* nope, float* rope,
    const int heads, const int qk_nope, const int qk_rope
) {
    const int head = blockIdx.x;
    if (head >= heads) return;
    const int width = qk_nope + qk_rope;
    for (int i = threadIdx.x; i < qk_nope; i += blockDim.x)
        nope[(long long)head * qk_nope + i] = query[(long long)head * width + i];
    for (int i = threadIdx.x; i < qk_rope; i += blockDim.x)
        rope[(long long)head * qk_rope + i] = query[(long long)head * width + qk_nope + i];
}

extern "C" __global__
void bailing_head_gate(
    const float* logits, const int heads, const int value_dim, float* attention
) {
    const int head = blockIdx.x;
    if (head >= heads) return;
    const float gate = 1.0f / (1.0f + __expf(-logits[head]));
    for (int i = threadIdx.x; i < value_dim; i += blockDim.x)
        attention[(long long)head * value_dim + i] *= gate;
}

extern "C" __global__
void bailing_short_conv(
    float* values, const float* weights, float* window,
    const int channels, const int width
) {
    // Causal depthwise conv over one token plus SiLU, advancing the window.
    const int history = width - 1;
    for (int channel = blockIdx.x * blockDim.x + threadIdx.x; channel < channels;
         channel += blockDim.x * gridDim.x) {
        const float* taps = weights + (long long)channel * width;
        float* past = window + (long long)channel * history;
        const float input = values[channel];
        float total = 0.0f;
        for (int i = 0; i < history; ++i) total += past[i] * taps[i];
        total += input * taps[history];
        values[channel] = total / (1.0f + __expf(-total));
        for (int i = 0; i + 1 < history; ++i) past[i] = past[i + 1];
        if (history > 0) past[history - 1] = input;
    }
}

extern "C" __global__
void bailing_gated_head_norm(
    float* rows, const float* gain, const float* gate,
    const int heads, const int head_dim, const float epsilon
) {
    // RMS norm per head with a shared gain, times the sigmoid of the gate.
    // FusedRMSNormGated(activation='sigmoid'), not a norm followed by a gate.
    const int head = blockIdx.x;
    if (head >= heads) return;
    float* row = rows + (long long)head * head_dim;
    const float* head_gate = gate + (long long)head * head_dim;
    __shared__ float reduce[128];
    float partial = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
        partial += row[i] * row[i];
    reduce[threadIdx.x] = partial;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if ((int)threadIdx.x < stride) reduce[threadIdx.x] += reduce[threadIdx.x + stride];
        __syncthreads();
    }
    const float inverse = rsqrtf(reduce[0] / (float)head_dim + epsilon);
    __syncthreads();
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
        row[i] = row[i] * inverse * gain[i] / (1.0f + __expf(-head_gate[i]));
}

extern "C" __global__
void bailing_swiglu(
    const float* gate, const float* up, const int size, const float limit,
    float* output
) {
    const bool clamped = limit > 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
         i += blockDim.x * gridDim.x) {
        float g = gate[i], u = up[i];
        if (clamped) {
            g = fminf(fmaxf(g, -limit), limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        output[i] = (g / (1.0f + __expf(-g))) * u;
    }
}

// Complete row-batched Bailing prefill helpers. All layouts are row-major and
// remain device-resident across a prompt tile.
extern "C" __global__
void bailing_mla_prepare_rows(
    const float* compressed, const float* query, const float* latent_gain,
    float* latents, float* rope_keys, float* query_nope, float* query_rope,
    const int rows, const int base_position, const int heads,
    const int qk_nope, const int qk_rope, const int kv_lora,
    const float epsilon, const float theta
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int lane = threadIdx.x;
    const int compressed_width = kv_lora + qk_rope;
    const float* source = compressed + (long long)row * compressed_width;
    float* latent = latents + (long long)(base_position + row) * kv_lora;
    __shared__ float reduce[256];
    float partial = 0.0f;
    for (int i = lane; i < kv_lora; i += 256) partial += source[i] * source[i];
    reduce[lane] = partial;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (lane < stride) reduce[lane] += reduce[lane + stride];
        __syncthreads();
    }
    const float inverse = rsqrtf(reduce[0] / (float)kv_lora + epsilon);
    for (int i = lane; i < kv_lora; i += 256)
        latent[i] = source[i] * inverse * latent_gain[i];

    const int position = base_position + row;
    float* cached_rope = rope_keys + (long long)position * qk_rope;
    for (int pair = lane; pair * 2 < qk_rope; pair += 256) {
        const float exponent = (float)(2 * pair) / (float)qk_rope;
        const float angle = (float)position * powf(theta, -exponent);
        const float cosine = cosf(angle), sine = sinf(angle);
        const float even = source[kv_lora + pair * 2];
        const float odd = source[kv_lora + pair * 2 + 1];
        cached_rope[pair * 2] = even * cosine - odd * sine;
        cached_rope[pair * 2 + 1] = odd * cosine + even * sine;
    }
    const int qk = qk_nope + qk_rope;
    const float* query_row = query + (long long)row * heads * qk;
    float* nope_row = query_nope + (long long)row * heads * qk_nope;
    float* rope_row = query_rope + (long long)row * heads * qk_rope;
    for (int index = lane; index < heads * qk_nope; index += 256) {
        const int head = index / qk_nope, channel = index % qk_nope;
        nope_row[index] = query_row[head * qk + channel];
    }
    for (int index = lane; index < heads * (qk_rope / 2); index += 256) {
        const int head = index / (qk_rope / 2), pair = index % (qk_rope / 2);
        const float exponent = (float)(2 * pair) / (float)qk_rope;
        const float angle = (float)position * powf(theta, -exponent);
        const float cosine = cosf(angle), sine = sinf(angle);
        const float* span = query_row + head * qk + qk_nope;
        const float even = span[pair * 2], odd = span[pair * 2 + 1];
        float* target = rope_row + head * qk_rope;
        target[pair * 2] = even * cosine - odd * sine;
        target[pair * 2 + 1] = odd * cosine + even * sine;
    }
}

extern "C" __global__
void bailing_mla_project_rows(
    const float* query_nope, const float* kv_b, float* projected,
    const int rows, const int heads, const int qk_nope,
    const int v_head_dim, const int kv_lora
) {
    const int query_index = blockIdx.x;
    const int row = query_index / heads, head = query_index % heads;
    if (row >= rows) return;
    const float* weights = kv_b +
        (long long)head * (qk_nope + v_head_dim) * kv_lora;
    const float* query = query_nope +
        ((long long)row * heads + head) * qk_nope;
    float* target = projected + ((long long)row * heads + head) * kv_lora;
    for (int column = threadIdx.x; column < kv_lora; column += blockDim.x) {
        float total = 0.0f;
        for (int i = 0; i < qk_nope; ++i)
            total += query[i] * weights[(long long)i * kv_lora + column];
        target[column] = total;
    }
}

extern "C" __global__
void bailing_mla_scores_rows(
    const float* projected, const float* query_rope,
    const float* latents, const float* rope_keys, float* scores,
    const int rows, const int base_position, const int capacity,
    const int heads, const int qk_nope, const int qk_rope, const int kv_lora
) {
    const int query_index = blockIdx.x;
    const int row = query_index / heads, head = query_index % heads;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int position = blockIdx.y * 8 + warp;
    const int visible = base_position + row + 1;
    if (row >= rows || position >= visible) return;
    const float* p = projected + ((long long)row * heads + head) * kv_lora;
    const float* latent = latents + (long long)position * kv_lora;
    const float* qr = query_rope + ((long long)row * heads + head) * qk_rope;
    const float* kr = rope_keys + (long long)position * qk_rope;
    float total = 0.0f;
    for (int i = lane; i < kv_lora; i += 32) total += p[i] * latent[i];
    for (int i = lane; i < qk_rope; i += 32) total += qr[i] * kr[i];
    for (int offset = 16; offset; offset >>= 1)
        total += __shfl_down_sync(0xffffffff, total, offset);
    if (lane == 0)
        scores[(long long)query_index * capacity + position] =
            total * rsqrtf((float)(qk_nope + qk_rope));
}

// bailing_mla_scores_rows with the head dimension folded into the block: a
// warp owns one (row, position) pair, loads each latent and rope-key value
// once, and computes every head's dot from it, cutting the quadratic phase's
// cache traffic by the head count. Per-head order matches
// bailing_mla_scores_rows exactly, so the scores are bit-identical.
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// The prefill score phase written as the GEMM it is:
// [rows*heads, kv_lora+qk_rope] x [kv_lora+qk_rope, positions], with the
// causal mask applied at the store. A 64x64 output tile per 256-thread
// block, 4x4 accumulators per thread, so each shared-memory value feeds four
// FMAs -- the pairwise kernels above spend one shared or global load per FMA
// and are instruction-bound. Every latent value is read once per query tile
// instead of once per (row, head). Summation runs k-ascending (kv_lora then
// rope), which rounds differently from the warp-reduced original; the logits
// gate allows 1e-3.
extern "C" __global__
void bailing_mla_scores_rows_gemm(
    const float* projected, const float* query_rope,
    const float* latents, const float* rope_keys, float* scores,
    const int rows, const int base_position, const int capacity,
    const int heads, const int qk_nope, const int qk_rope, const int kv_lora
) {
    const int q0 = blockIdx.x * 64;
    const int p0 = blockIdx.y * 64;
    const int queries = rows * heads;
    if (q0 >= queries) return;
    // The deepest row in this query tile decides whether any of these
    // positions are visible at all; whole tiles above the causal diagonal
    // exit before touching memory.
    const int row_max = min(rows - 1, (q0 + 63) / heads);
    if (p0 >= base_position + row_max + 1) return;
    const int depth = kv_lora + qk_rope;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    __shared__ float a_tile[16][64];
    __shared__ float b_tile[16][64];
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < depth; k0 += 16) {
        __syncthreads();
        for (int n = threadIdx.x; n < 1024; n += 256) {
            const int k = n & 15, m = n >> 4;
            const int c = k0 + k;
            const int q = q0 + m;
            float value = 0.0f;
            if (q < queries && c < depth)
                value = c < kv_lora
                    ? projected[(long long)q * kv_lora + c]
                    : query_rope[(long long)q * qk_rope + (c - kv_lora)];
            a_tile[k][m] = value;
            const int p = p0 + m;
            float key = 0.0f;
            if (p < base_position + rows && c < depth)
                key = c < kv_lora
                    ? latents[(long long)p * kv_lora + c]
                    : rope_keys[(long long)p * qk_rope + (c - kv_lora)];
            b_tile[k][m] = key;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a_frag[4], b_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a_frag[i] = a_tile[k][ty + 16 * i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b_frag[j] = b_tile[k][tx + 16 * j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += a_frag[i] * b_frag[j];
        }
    }
    const float scale = rsqrtf((float)(qk_nope + qk_rope));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = q0 + ty + 16 * i;
        if (q >= queries) continue;
        const int visible = base_position + q / heads + 1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = p0 + tx + 16 * j;
            if (p < visible)
                scores[(long long)q * capacity + p] = acc[i][j] * scale;
        }
    }
}

// The value phase as the same GEMM shape: [rows*heads, positions] x
// [positions, kv_lora]. Masked score slots load as zero -- softmax never
// wrote them -- and the position dimension is the reduction, ascending, so a
// row's sum matches the serial kernel up to tile-boundary rounding.
extern "C" __global__
void bailing_mla_accumulate_rows_gemm(
    const float* scores, const float* latents, float* accumulated,
    const int rows, const int base_position, const int capacity,
    const int heads, const int kv_lora
) {
    const int q0 = blockIdx.x * 64;
    const int c0 = blockIdx.y * 64;
    const int queries = rows * heads;
    if (q0 >= queries || c0 >= kv_lora) return;
    const int row_max = min(rows - 1, (q0 + 63) / heads);
    const int visible_max = base_position + row_max + 1;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    __shared__ float a_tile[16][64];
    __shared__ float b_tile[16][64];
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < visible_max; k0 += 16) {
        __syncthreads();
        for (int n = threadIdx.x; n < 1024; n += 256) {
            const int k = n & 15, m = n >> 4;
            const int p = k0 + k;
            const int q = q0 + m;
            a_tile[k][m] =
                (q < queries && p < base_position + q / heads + 1)
                    ? scores[(long long)q * capacity + p] : 0.0f;
            const int c = c0 + m;
            b_tile[k][m] = (p < visible_max && c < kv_lora)
                ? latents[(long long)p * kv_lora + c] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a_frag[4], b_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a_frag[i] = a_tile[k][ty + 16 * i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b_frag[j] = b_tile[k][tx + 16 * j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += a_frag[i] * b_frag[j];
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = q0 + ty + 16 * i;
        if (q >= queries) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + tx + 16 * j;
            if (c < kv_lora)
                accumulated[(long long)q * kv_lora + c] = acc[i][j];
        }
    }
}

extern "C" __global__
void bailing_mla_softmax_rows(
    float* scores, const int rows, const int base_position,
    const int capacity, const int heads
) {
    const int query_index = blockIdx.x;
    const int row = query_index / heads;
    if (row >= rows) return;
    const int visible = base_position + row + 1, lane = threadIdx.x;
    float* values = scores + (long long)query_index * capacity;
    __shared__ float reduce[128];
    float local = -3.0e38f;
    for (int i = lane; i < visible; i += 128) local = fmaxf(local, values[i]);
    reduce[lane] = local;
    __syncthreads();
    for (int stride = 64; stride; stride >>= 1) {
        if (lane < stride) reduce[lane] = fmaxf(reduce[lane], reduce[lane + stride]);
        __syncthreads();
    }
    const float peak = reduce[0];
    local = 0.0f;
    for (int i = lane; i < visible; i += 128) {
        const float value = __expf(values[i] - peak);
        values[i] = value;
        local += value;
    }
    reduce[lane] = local;
    __syncthreads();
    for (int stride = 64; stride; stride >>= 1) {
        if (lane < stride) reduce[lane] += reduce[lane + stride];
        __syncthreads();
    }
    const float inverse = reduce[0] > 0.0f ? 1.0f / reduce[0] : 0.0f;
    for (int i = lane; i < visible; i += 128) values[i] *= inverse;
}

extern "C" __global__
void bailing_mla_accumulate_rows(
    const float* scores, const float* latents, float* accumulated,
    const int rows, const int base_position, const int capacity,
    const int heads, const int kv_lora
) {
    const int query_index = blockIdx.x;
    const int row = query_index / heads;
    const int column = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= rows || column >= kv_lora) return;
    const int visible = base_position + row + 1;
    const float* weights = scores + (long long)query_index * capacity;
    float total = 0.0f;
    for (int position = 0; position < visible; ++position)
        total += weights[position] * latents[(long long)position * kv_lora + column];
    accumulated[(long long)query_index * kv_lora + column] = total;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
extern "C" __global__
void bailing_mla_fused_rows(
    const float* projected, const float* query_rope,
    const float* latents, const float* rope_keys, float* accumulated,
    const int rows, const int base_position, const int heads,
    const int qk_nope, const int qk_rope, const int kv_lora
) {
    const int query_index = blockIdx.x;
    const int row = query_index / heads, head = query_index % heads;
    const int lane = threadIdx.x;
    const int warp = lane >> 5, warp_lane = lane & 31;
    if (row >= rows || kv_lora > blockDim.x || blockDim.x != 512) return;
    const int visible = base_position + row + 1;
    const float* query = projected +
        ((long long)row * heads + head) * kv_lora;
    const float* rope = query_rope +
        ((long long)row * heads + head) * qk_rope;
    float value = 0.0f;
    __shared__ float running_max;
    __shared__ float running_sum;
    __shared__ float old_factor;
    __shared__ float tile_weights[16];
    if (lane == 0) {
        running_max = -3.402823466e+38F;
        running_sum = 0.0f;
    }
    __syncthreads();
    const float scale = rsqrtf((float)(qk_nope + qk_rope));
    for (int position_base = 0; position_base < visible; position_base += 16) {
        const int position = position_base + warp;
        float partial = 0.0f;
        if (position < visible) {
            const float* latent = latents + (long long)position * kv_lora;
            for (int i = warp_lane; i < kv_lora; i += 32)
                partial += query[i] * latent[i];
            for (int i = warp_lane; i < qk_rope; i += 32)
                partial += rope[i] *
                    rope_keys[(long long)position * qk_rope + i];
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            partial += __shfl_down_sync(0xffffffffu, partial, offset);
        if (warp_lane == 0)
            tile_weights[warp] = position < visible
                ? partial * scale : -3.402823466e+38F;
        __syncthreads();
        if (lane == 0) {
            float peak = running_max;
            const int count = min(16, visible - position_base);
            for (int i = 0; i < count; ++i)
                peak = fmaxf(peak, tile_weights[i]);
            old_factor = running_sum > 0.0f
                ? __expf(running_max - peak) : 0.0f;
            float tile_sum = 0.0f;
            for (int i = 0; i < count; ++i) {
                tile_weights[i] = __expf(tile_weights[i] - peak);
                tile_sum += tile_weights[i];
            }
            running_sum = running_sum * old_factor + tile_sum;
            running_max = peak;
        }
        __syncthreads();
        if (lane < kv_lora) {
            float update = 0.0f;
            const int count = min(16, visible - position_base);
            for (int i = 0; i < count; ++i)
                update += tile_weights[i] * latents[
                    (long long)(position_base + i) * kv_lora + lane];
            value = value * old_factor + update;
        }
        __syncthreads();
    }
    if (lane < kv_lora)
        accumulated[(long long)query_index * kv_lora + lane] =
            running_sum > 0.0f ? value / running_sum : 0.0f;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(

extern "C" __global__
void bailing_mla_output_rows(
    const float* accumulated, const float* kv_b, const float* gates,
    float* output, const int rows, const int heads, const int qk_nope,
    const int v_head_dim, const int kv_lora
) {
    const int query_index = blockIdx.x;
    const int row = query_index / heads, head = query_index % heads;
    if (row >= rows) return;
    const float* values = accumulated + (long long)query_index * kv_lora;
    const float* weights = kv_b +
        ((long long)head * (qk_nope + v_head_dim) + qk_nope) * kv_lora;
    const float gate = 1.0f / (1.0f + __expf(-gates[(long long)row * heads + head]));
    for (int output_row = threadIdx.x; output_row < v_head_dim; output_row += blockDim.x) {
        const float* source = weights + (long long)output_row * kv_lora;
        float total = 0.0f;
        for (int i = 0; i < kv_lora; ++i) total += source[i] * values[i];
        output[((long long)row * heads + head) * v_head_dim + output_row] = total * gate;
    }
}

extern "C" __global__
void bailing_short_conv_rows(
    float* values, const float* weights, float* window,
    const int rows, const int channels, const int width
) {
    const int history = width - 1;
    for (int channel = blockIdx.x * blockDim.x + threadIdx.x; channel < channels;
         channel += blockDim.x * gridDim.x) {
        const float* taps = weights + (long long)channel * width;
        float* past = window + (long long)channel * history;
        for (int row = 0; row < rows; ++row) {
            const float input = values[(long long)row * channels + channel];
            float total = 0.0f;
            for (int i = 0; i < history; ++i) total += past[i] * taps[i];
            total += input * taps[history];
            values[(long long)row * channels + channel] =
                total / (1.0f + __expf(-total));
            for (int i = 0; i + 1 < history; ++i) past[i] = past[i + 1];
            if (history > 0) past[history - 1] = input;
        }
    }
}

extern "C" __global__
void bailing_gated_head_norm_rows(
    float* values, const float* gain, const float* gate,
    const int rows, const int heads, const int head_dim, const float epsilon
) {
    const int index = blockIdx.x;
    const int row_index = index / heads, head = index % heads;
    if (row_index >= rows) return;
    float* row = values + ((long long)row_index * heads + head) * head_dim;
    const float* row_gate = gate + ((long long)row_index * heads + head) * head_dim;
    __shared__ float reduce[128];
    float partial = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) partial += row[i] * row[i];
    reduce[threadIdx.x] = partial;
    __syncthreads();
    for (int stride = 64; stride; stride >>= 1) {
        if (threadIdx.x < stride) reduce[threadIdx.x] += reduce[threadIdx.x + stride];
        __syncthreads();
    }
    const float inverse = rsqrtf(reduce[0] / (float)head_dim + epsilon);
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
        row[i] = row[i] * inverse * gain[i] / (1.0f + __expf(-row_gate[i]));
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(extern "C" __global__
void bailing_route_rows(
    const float* logits, const float* bias, int* selected, float* weights,
    int* expert_counts, int* expert_routes, const int max_routes,
    const int rows, const int experts, const int top_k,
    const int groups, const int groups_used,
    const int normalize, const float weight_scale
) {
    const int row = blockIdx.x;
    if (row >= rows || experts > 256 || groups > 64 || top_k > 32) return;
    __shared__ float probability[256], ranking[256], group_score[64];
    __shared__ unsigned char allowed[256], group_kept[64];
    for (int expert = threadIdx.x; expert < experts; expert += blockDim.x) {
        const float p = 1.0f / (1.0f + expf(-logits[(long long)row * experts + expert]));
        probability[expert] = p;
        ranking[expert] = p + (bias ? bias[expert] : 0.0f);
        allowed[expert] = 1;
    }
    for (int group = threadIdx.x; group < groups; group += blockDim.x) group_kept[group] = 0;
    __syncthreads();
    if (threadIdx.x != 0) return;
    const bool limited = groups > 1 && groups_used > 0 && groups_used < groups &&
                         experts % groups == 0;
    if (limited) {
        const int span = experts / groups;
        for (int group = 0; group < groups; ++group) {
            float best = -3.402823466e+38F, second = -3.402823466e+38F;
            for (int offset = 0; offset < span; ++offset) {
                const float value = ranking[group * span + offset];
                if (value > best) { second = best; best = value; }
                else if (value > second) second = value;
            }
            group_score[group] = best + second;
        }
        for (int slot = 0; slot < groups_used; ++slot) {
            int best_group = -1; float best = -3.402823466e+38F;
            for (int group = 0; group < groups; ++group)
                if (!group_kept[group] && (best_group < 0 || group_score[group] > best)) {
                    best_group = group; best = group_score[group];
                }
            group_kept[best_group] = 1;
        }
        for (int expert = 0; expert < experts; ++expert)
            allowed[expert] = group_kept[expert / span];
    }
    int* row_selected = selected + (long long)row * top_k;
    float* row_weights = weights + (long long)row * top_k;
    float total = 0.0f;
    for (int rank = 0; rank < top_k; ++rank) {
        int best_expert = -1; float best = -3.402823466e+38F;
        for (int expert = 0; expert < experts; ++expert) {
            bool used = false;
            for (int prior = 0; prior < rank; ++prior) used |= row_selected[prior] == expert;
            if (!used && allowed[expert] && (best_expert < 0 || ranking[expert] > best)) {
                best_expert = expert; best = ranking[expert];
            }
        }
        row_selected[rank] = best_expert;
        row_weights[rank] = probability[best_expert];
        total += row_weights[rank];
    }
    const float factor = normalize && total > 0.0f ? weight_scale / total : weight_scale;
    for (int rank = 0; rank < top_k; ++rank) {
        row_weights[rank] *= factor;
        if (expert_counts && expert_routes) {
            const int expert = row_selected[rank];
            const int slot = atomicAdd(expert_counts + expert, 1);
            if (slot < max_routes)
                expert_routes[(long long)expert * max_routes + slot] =
                    row * top_k + rank;
        }
    }
}

extern "C" __global__
void bailing_q6_expert_swiglu_rows(
    const unsigned char* gate_base, const unsigned char* up_base,
    const int* selected, const float* input, float* activated,
    const unsigned long long expert_stride, const int rows, const int top_k,
    const int input_size, const int output_size, const float limit
) {
    const int output_row = blockIdx.x, route = blockIdx.y;
    if (output_row >= output_size || route >= rows * top_k) return;
    const int token = route / top_k, expert = selected[route];
    const unsigned char* gate = gate_base + (unsigned long long)expert * expert_stride;
    const unsigned char* up = up_base + (unsigned long long)expert * expert_stride;
    const float* vector = input + (long long)token * input_size;
    float g = 0.0f, u = 0.0f;
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        const float value = vector[i];
        const int absolute = output_row * input_size + i;
        g += q6k_value(gate, absolute) * value;
        u += q6k_value(up, absolute) * value;
    }
    // block_reduce_sum reuses one shared warp-sum arena.  Without a barrier,
    // a fast warp can begin the second reduction and overwrite that arena
    // while warp 0 is still finishing the first one.  The resulting rare
    // corrupt gate value was deterministic for layer 19 / expert 0 here.
    g = block_reduce_sum(g);
    __syncthreads();
    u = block_reduce_sum(u);
    if (threadIdx.x == 0) {
        // The routed SwiGLU clamp, matching bailing_swiglu: off at limit <= 0.
        if (limit > 0.0f) {
            g = fminf(fmaxf(g, -limit), limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        activated[(long long)route * output_size + output_row] =
            (g / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, g))))) * u;
    }
}

extern "C" __global__
void bailing_q6_expert_accumulate_rows(
    const unsigned char* down_base, const int* selected,
    const float* activated, const float* weights, float* output,
    const unsigned long long expert_stride, const int rows, const int top_k,
    const int input_size, const int output_size
) {
    const int output_row = blockIdx.x, token = blockIdx.y;
    if (output_row >= output_size || token >= rows) return;
    float partial = 0.0f;
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        float combined = 0.0f;
        for (int rank = 0; rank < top_k; ++rank) {
            const int route = token * top_k + rank;
            const unsigned char* down = down_base +
                (unsigned long long)selected[route] * expert_stride;
            combined += weights[route] * q6k_value(down, output_row * input_size + i)
                * activated[(long long)route * input_size + i];
        }
        partial += combined;
    }
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[(long long)token * output_size + output_row] = partial;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
extern "C" __global__
void bailing_q6_expert_swiglu_grouped_rows(
    const unsigned char* gate_base, const unsigned char* up_base,
    const int* expert_counts, const int* expert_routes,
    const float* input, float* activated,
    const unsigned long long expert_stride, const int max_routes,
    const int top_k, const int input_size, const int output_size,
    const float limit
) {
    const int output_row = blockIdx.x, expert = blockIdx.y;
    if (output_row >= output_size) return;
    const int count = expert_counts[expert];
    if (count <= 0) return;
    const unsigned char* gate = gate_base +
        (unsigned long long)expert * expert_stride;
    const unsigned char* up = up_base +
        (unsigned long long)expert * expert_stride;
    __shared__ float reduced_gate[16][8];
    __shared__ float reduced_up[16][8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int assignment_base = 0; assignment_base < count;
         assignment_base += 16) {
        float g[16] = {0.0f};
        float u[16] = {0.0f};
        for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
            const int absolute = output_row * input_size + i;
            const float gate_weight = q6k_value(gate, absolute);
            const float up_weight = q6k_value(up, absolute);
            #pragma unroll
            for (int tile = 0; tile < 16; ++tile) {
                const int assignment = assignment_base + tile;
                if (assignment < count) {
                    const int route = expert_routes[
                        (long long)expert * max_routes + assignment];
                    const int token = route / top_k;
                    const float value = input[(long long)token * input_size + i];
                    g[tile] += gate_weight * value;
                    u[tile] += up_weight * value;
                }
            }
        }
        #pragma unroll
        for (int tile = 0; tile < 16; ++tile) {
            for (int offset = 16; offset > 0; offset >>= 1) {
                g[tile] += __shfl_down_sync(0xffffffffu, g[tile], offset);
                u[tile] += __shfl_down_sync(0xffffffffu, u[tile], offset);
            }
            if (lane == 0) {
                reduced_gate[tile][warp] = g[tile];
                reduced_up[tile][warp] = u[tile];
            }
        }
        __syncthreads();
        if (threadIdx.x < 16) {
            const int tile = threadIdx.x;
            const int assignment = assignment_base + tile;
            if (assignment < count) {
                float gate_sum = 0.0f, up_sum = 0.0f;
                #pragma unroll
                for (int source_warp = 0; source_warp < 8; ++source_warp) {
                    gate_sum += reduced_gate[tile][source_warp];
                    up_sum += reduced_up[tile][source_warp];
                }
                const int route = expert_routes[
                    (long long)expert * max_routes + assignment];
                if (limit > 0.0f) {
                    gate_sum = fminf(fmaxf(gate_sum, -limit), limit);
                    up_sum = fminf(fmaxf(up_sum, -limit), limit);
                }
                activated[(long long)route * output_size + output_row] =
                    (gate_sum / (1.0f + expf(-fminf(80.0f,
                        fmaxf(-80.0f, gate_sum))))) * up_sum;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__
void bailing_q6_expert_accumulate_grouped_rows(
    const unsigned char* down_base,
    const int* expert_counts, const int* expert_routes,
    const float* activated, const float* weights, float* output,
    const unsigned long long expert_stride, const int max_routes,
    const int top_k, const int input_size, const int output_size
) {
    const int output_row = blockIdx.x, expert = blockIdx.y;
    if (output_row >= output_size) return;
    const int count = expert_counts[expert];
    if (count <= 0) return;
    const unsigned char* down = down_base +
        (unsigned long long)expert * expert_stride;
    __shared__ float reduced[16][8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int assignment_base = 0; assignment_base < count;
         assignment_base += 16) {
        float partial[16] = {0.0f};
        for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
            const float weight = q6k_value(
                down, output_row * input_size + i);
            #pragma unroll
            for (int tile = 0; tile < 16; ++tile) {
                const int assignment = assignment_base + tile;
                if (assignment < count) {
                    const int route = expert_routes[
                        (long long)expert * max_routes + assignment];
                    partial[tile] += weight *
                        activated[(long long)route * input_size + i];
                }
            }
        }
        #pragma unroll
        for (int tile = 0; tile < 16; ++tile) {
            for (int offset = 16; offset > 0; offset >>= 1)
                partial[tile] += __shfl_down_sync(
                    0xffffffffu, partial[tile], offset);
            if (lane == 0) reduced[tile][warp] = partial[tile];
        }
        __syncthreads();
        if (threadIdx.x < 16) {
            const int tile = threadIdx.x;
            const int assignment = assignment_base + tile;
            if (assignment < count) {
                float total = 0.0f;
                #pragma unroll
                for (int source_warp = 0; source_warp < 8; ++source_warp)
                    total += reduced[tile][source_warp];
                const int route = expert_routes[
                    (long long)expert * max_routes + assignment];
                const int token = route / top_k;
                atomicAdd(output + (long long)token * output_size + output_row,
                          weights[route] * total);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__
void bailing_quantize_q8_rows(
    const float* input, signed char* output, __half* scales,
    const int rows, const int elements
) {
    const int row = blockIdx.y, group = blockIdx.x;
    const int lane = threadIdx.x;
    const int index = group * 32 + lane;
    if (row >= rows || index >= elements) return;
    const long long absolute = (long long)row * elements + index;
    const float value = input[absolute];
    float maximum = fabsf(value);
    for (int offset = 16; offset > 0; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
    maximum = __shfl_sync(0xffffffffu, maximum, 0);
    const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
    if (lane == 0) scales[(long long)row * (elements / 32) + group] =
        __float2half(scale);
    const int quantized = max(-127, min(127, __float2int_rn(value / scale)));
    output[absolute] = (signed char)quantized;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
__device__ __forceinline__ int bailing_mmq_load_i32(const void* pointer) {
    int value;
    memcpy(&value, pointer, 4);
    return value;
}

__device__ __forceinline__ float bailing_mmq_q6_q8_dot(
    const int* weights, const int* activations, const signed char* scales,
    const float weight_scale, const float* activation_scales
) {
    float total = 0.0f;
    #pragma unroll
    for (int group = 0; group < 2; ++group) {
        int first = 0, second = 0;
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int index = group * 4 + part;
            first = __dp4a(weights[2 * index], activations[2 * index], first);
            first = __dp4a(weights[2 * index + 1], activations[2 * index + 1], first);
            second = __dp4a(weights[2 * index + 4], activations[2 * index + 4], second);
            second = __dp4a(weights[2 * index + 5], activations[2 * index + 5], second);
        }
        total += activation_scales[group] *
            ((float)scales[2 * group] * first +
             (float)scales[2 * group + 1] * second);
    }
    return weight_scale * total;
}

extern "C" __global__
void bailing_q6_q8_mmq_rows(
    const unsigned char* packed, const signed char* vectors,
    const __half* vector_scales, float* output,
    const int input_size, const int output_size, const int rows
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int output_base = blockIdx.x * 32;
    const int token_base = blockIdx.y * 4;
    if (output_base >= output_size || token_base >= rows) return;

    __shared__ int weight_values[32 * 65];
    __shared__ float weight_d[32];
    __shared__ int weight_scales[32 * 4 + 4];
    __shared__ int activation_values[4 * 32];
    __shared__ float activation_d[4 * 4];

    const int blocks_per_row = input_size / 256;
    float total = 0.0f;
    for (int block = 0; block < blocks_per_row; ++block) {
        #pragma unroll
        for (int row_group = 0; row_group < 32; row_group += 4) {
            int row = row_group + warp;
            const int available = output_size - output_base - 1;
            row = min(row, available);
            const unsigned char* source = packed +
                ((long long)(output_base + row) * blocks_per_row + block) * 210;
            const int low = bailing_mmq_load_i32(source + lane * 4);
            const int low_first = low & 0x0f0f0f0f;
            const int low_second = (low >> 4) & 0x0f0f0f0f;
            const int high_index = 8 * (lane / 16) + lane % 8;
            const int high = bailing_mmq_load_i32(source + 128 + high_index * 4);
            const int shift = 2 * ((lane % 16) / 8);
            const int high_first = ((high >> shift) << 4) & 0x30303030;
            const int high_second = (high >> shift) & 0x30303030;
            const int first_index = 2 * lane - (2 * lane) % 32 + lane % 16;
            weight_values[row * 65 + first_index] =
                __vsub4(low_first | high_first, 0x20202020);
            weight_values[row * 65 + first_index + 16] =
                __vsub4(low_second | high_second, 0x20202020);
        }

        const int scale_row = (warp * 32 + lane) & 31;
        const int scale_source_row = min(
            scale_row, output_size - output_base - 1);
        const unsigned char* scale_source = packed +
            ((long long)(output_base + scale_source_row) * blocks_per_row + block) * 210;
        weight_d[scale_row] = __half2float(
            *((const __half*)(scale_source + 208)));

        const int packed_scale_row = (warp * 8 + lane / 4) & 31;
        const int packed_scale_source_row = min(
            packed_scale_row, output_size - output_base - 1);
        const unsigned char* packed_scale_source = packed +
            ((long long)(output_base + packed_scale_source_row) * blocks_per_row + block) * 210;
        weight_scales[packed_scale_row * 4 + packed_scale_row / 8 + lane % 4] =
            bailing_mmq_load_i32(packed_scale_source + 192 + (lane % 4) * 4);

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int activation_block = block * 8 + half * 4 + lane / 8;
            const int token = min(token_base + warp, rows - 1);
            const signed char* values = vectors +
                (long long)token * input_size + activation_block * 32;
            activation_values[warp * 32 + lane] =
                bailing_mmq_load_i32(values + (lane % 8) * 4);

            const int scale_token = (lane / 4) & 3;
            const int scale_block = block * 8 + half * 4 + lane % 4;
            const int source_token = min(token_base + scale_token, rows - 1);
            activation_d[scale_token * 4 + lane % 4] = __half2float(
                vector_scales[(long long)source_token * (input_size / 32) +
                              scale_block]);
            __syncthreads();

            const int output_row = lane;
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                const signed char* scales = (const signed char*)(weight_scales +
                    output_row * 4 + output_row / 8 + half * 2 + part);
                const int weight_index =
                    output_row * 65 + half * 32 + part * 16;
                const int activation_index = warp * 32 + part * 16;
                total += bailing_mmq_q6_q8_dot(
                    weight_values + weight_index,
                    activation_values + activation_index,
                    scales, weight_d[output_row],
                    activation_d + warp * 4 + part * 2);
            }
            __syncthreads();
        }
    }

    const int output_row = output_base + lane;
    const int token = token_base + warp;
    if (output_row < output_size && token < rows)
        output[(long long)token * output_size + output_row] = total;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
__device__ __forceinline__ float bailing_q6_q8_mmq_tile(
    const unsigned char* packed, const signed char* vectors,
    const __half* vector_scales, const int* vector_rows,
    const int input_size, const int output_size, const int output_base,
    int* weight_values, float* weight_d, int* weight_scales,
    int* activation_values, float* activation_d
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int blocks_per_row = input_size / 256;
    float total = 0.0f;
    for (int block = 0; block < blocks_per_row; ++block) {
        #pragma unroll
        for (int row_group = 0; row_group < 32; row_group += 4) {
            int row = min(row_group + warp, output_size - output_base - 1);
            const unsigned char* source = packed +
                ((long long)(output_base + row) * blocks_per_row + block) * 210;
            const int low = bailing_mmq_load_i32(source + lane * 4);
            const int low_first = low & 0x0f0f0f0f;
            const int low_second = (low >> 4) & 0x0f0f0f0f;
            const int high_index = 8 * (lane / 16) + lane % 8;
            const int high = bailing_mmq_load_i32(source + 128 + high_index * 4);
            const int shift = 2 * ((lane % 16) / 8);
            const int high_first = ((high >> shift) << 4) & 0x30303030;
            const int high_second = (high >> shift) & 0x30303030;
            const int first_index = 2 * lane - (2 * lane) % 32 + lane % 16;
            weight_values[row * 65 + first_index] =
                __vsub4(low_first | high_first, 0x20202020);
            weight_values[row * 65 + first_index + 16] =
                __vsub4(low_second | high_second, 0x20202020);
        }

        const int scale_row = lane;
        const int source_row = min(scale_row, output_size - output_base - 1);
        const unsigned char* source = packed +
            ((long long)(output_base + source_row) * blocks_per_row + block) * 210;
        weight_d[scale_row] = __half2float(*((const __half*)(source + 208)));

        const int packed_scale_row = (warp * 8 + lane / 4) & 31;
        const int packed_source_row = min(
            packed_scale_row, output_size - output_base - 1);
        const unsigned char* packed_source = packed +
            ((long long)(output_base + packed_source_row) * blocks_per_row + block) * 210;
        weight_scales[packed_scale_row * 4 + packed_scale_row / 8 + lane % 4] =
            bailing_mmq_load_i32(packed_source + 192 + (lane % 4) * 4);

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int activation_block = block * 8 + half * 4 + lane / 8;
            const signed char* values = vectors +
                (long long)vector_rows[warp] * input_size + activation_block * 32;
            activation_values[warp * 32 + lane] =
                bailing_mmq_load_i32(values + (lane % 8) * 4);
            const int scale_row_index = (lane / 4) & 3;
            const int scale_block = block * 8 + half * 4 + lane % 4;
            activation_d[scale_row_index * 4 + lane % 4] = __half2float(
                vector_scales[(long long)vector_rows[scale_row_index] *
                              (input_size / 32) + scale_block]);
            __syncthreads();
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                const signed char* scales = (const signed char*)(weight_scales +
                    lane * 4 + lane / 8 + half * 2 + part);
                total += bailing_mmq_q6_q8_dot(
                    weight_values + lane * 65 + half * 32 + part * 16,
                    activation_values + warp * 32 + part * 16,
                    scales, weight_d[lane],
                    activation_d + warp * 4 + part * 2);
            }
            __syncthreads();
        }
    }
    return total;
}

extern "C" __global__
void bailing_q6_q8_expert_swiglu_mmq_rows(
    const unsigned char* gate_base, const unsigned char* up_base,
    const int* expert_counts, const int* expert_routes,
    const signed char* input, const __half* input_scales, float* activated,
    const unsigned long long expert_stride, const int max_routes,
    const int top_k, const int input_size, const int output_size,
    const float limit
) {
    const int expert = blockIdx.y;
    const int output_base = blockIdx.x * 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (output_base >= output_size || expert_counts[expert] <= 0) return;
    __shared__ int routes[4], vector_rows[4], valid[4];
    __shared__ int weight_values[32 * 65];
    __shared__ float weight_d[32];
    __shared__ int weight_scales[32 * 4 + 4];
    __shared__ int activation_values[4 * 32];
    __shared__ float activation_d[4 * 4];
    const int count = expert_counts[expert];
    const unsigned char* gate = gate_base +
        (unsigned long long)expert * expert_stride;
    const unsigned char* up = up_base +
        (unsigned long long)expert * expert_stride;
    for (int base = 0; base < count; base += 4) {
        if (threadIdx.x < 4) {
            const int assignment = base + threadIdx.x;
            valid[threadIdx.x] = assignment < count;
            routes[threadIdx.x] = expert_routes[
                (long long)expert * max_routes + min(assignment, count - 1)];
            vector_rows[threadIdx.x] = routes[threadIdx.x] / top_k;
        }
        __syncthreads();
        const float gate_total = bailing_q6_q8_mmq_tile(
            gate, input, input_scales, vector_rows, input_size, output_size,
            output_base, weight_values, weight_d, weight_scales,
            activation_values, activation_d);
        const float up_total = bailing_q6_q8_mmq_tile(
            up, input, input_scales, vector_rows, input_size, output_size,
            output_base, weight_values, weight_d, weight_scales,
            activation_values, activation_d);
        const int output_row = output_base + lane;
        if (valid[warp] && output_row < output_size) {
            float g = gate_total, u = up_total;
            if (limit > 0.0f) {
                g = fminf(fmaxf(g, -limit), limit);
                u = fminf(fmaxf(u, -limit), limit);
            }
            activated[(long long)routes[warp] * output_size + output_row] =
                (g / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, g))))) * u;
        }
        __syncthreads();
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
extern "C" __global__
void bailing_q6_f32_expert_accumulate_mmq_rows(
    const unsigned char* down_base,
    const int* expert_counts, const int* expert_routes,
    const float* activated, const float* weights, float* output,
    const unsigned long long expert_stride, const int max_routes,
    const int top_k, const int input_size, const int output_size
) {
    const int expert = blockIdx.y;
    const int output_base = blockIdx.x * 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (output_base >= output_size || expert_counts[expert] <= 0) return;
    __shared__ int routes[4], valid[4];
    __shared__ int weight_values[32 * 65];
    __shared__ float weight_d[32];
    __shared__ int weight_scales[32 * 4 + 4];
    const int count = expert_counts[expert];
    const int blocks_per_row = input_size / 256;
    const unsigned char* down = down_base +
        (unsigned long long)expert * expert_stride;
    for (int route_base = 0; route_base < count; route_base += 4) {
        if (threadIdx.x < 4) {
            const int assignment = route_base + threadIdx.x;
            valid[threadIdx.x] = assignment < count;
            routes[threadIdx.x] = expert_routes[
                (long long)expert * max_routes + min(assignment, count - 1)];
        }
        __syncthreads();
        float total = 0.0f;
        for (int block = 0; block < blocks_per_row; ++block) {
            #pragma unroll
            for (int row_group = 0; row_group < 32; row_group += 4) {
                int row = min(row_group + warp, output_size - output_base - 1);
                const unsigned char* source = down +
                    ((long long)(output_base + row) * blocks_per_row + block) * 210;
                const int low = bailing_mmq_load_i32(source + lane * 4);
                const int low_first = low & 0x0f0f0f0f;
                const int low_second = (low >> 4) & 0x0f0f0f0f;
                const int high_index = 8 * (lane / 16) + lane % 8;
                const int high = bailing_mmq_load_i32(
                    source + 128 + high_index * 4);
                const int shift = 2 * ((lane % 16) / 8);
                const int high_first = ((high >> shift) << 4) & 0x30303030;
                const int high_second = (high >> shift) & 0x30303030;
                const int first_index =
                    2 * lane - (2 * lane) % 32 + lane % 16;
                weight_values[row * 65 + first_index] =
                    __vsub4(low_first | high_first, 0x20202020);
                weight_values[row * 65 + first_index + 16] =
                    __vsub4(low_second | high_second, 0x20202020);
            }
            const int source_row = min(lane, output_size - output_base - 1);
            const unsigned char* source = down +
                ((long long)(output_base + source_row) * blocks_per_row + block) * 210;
            weight_d[lane] = __half2float(*((const __half*)(source + 208)));
            const int packed_scale_row = (warp * 8 + lane / 4) & 31;
            const int packed_source_row = min(
                packed_scale_row, output_size - output_base - 1);
            const unsigned char* packed_source = down +
                ((long long)(output_base + packed_source_row) * blocks_per_row + block) * 210;
            weight_scales[packed_scale_row * 4 +
                          packed_scale_row / 8 + lane % 4] =
                bailing_mmq_load_i32(
                    packed_source + 192 + (lane % 4) * 4);
            __syncthreads();

            const float* values = activated +
                (long long)routes[warp] * input_size + block * 256;
            const signed char* scales = (const signed char*)(weight_scales +
                lane * 4 + lane / 8);
            float block_total = 0.0f;
            #pragma unroll
            for (int packed_index = 0; packed_index < 64; ++packed_index) {
                const int packed_weight =
                    weight_values[lane * 65 + packed_index];
                float partial = 0.0f;
                #pragma unroll
                for (int byte = 0; byte < 4; ++byte) {
                    const signed char weight = (signed char)
                        ((unsigned int)packed_weight >> (byte * 8));
                    partial += (float)weight *
                        values[packed_index * 4 + byte];
                }
                block_total += (float)scales[packed_index / 4] * partial;
            }
            total += weight_d[lane] * block_total;
            __syncthreads();
        }
        const int output_row = output_base + lane;
        if (valid[warp] && output_row < output_size) {
            const int route = routes[warp];
            const int token = route / top_k;
            atomicAdd(output + (long long)token * output_size + output_row,
                      weights[route] * total);
        }
        __syncthreads();
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
extern "C" __global__
void bailing_q6_grouped_swiglu_warp(
    const unsigned long long* gate_ptrs,
    const unsigned long long* up_ptrs,
    const float* vector, float* activated,
    const int input_size, const int output_size, const int experts
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    const int expert = blockIdx.y;
    if (row >= output_size || expert >= experts) return;
    const unsigned char* gate =
        (const unsigned char*)gate_ptrs[expert];
    const unsigned char* up =
        (const unsigned char*)up_ptrs[expert];
    float gate_total = q6k_row_dot_warp(
        gate, vector, row, input_size, lane);
    float up_total = q6k_row_dot_warp(
        up, vector, row, input_size, lane);
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_total += __shfl_down_sync(0xffffffffu, gate_total, offset);
        up_total += __shfl_down_sync(0xffffffffu, up_total, offset);
    }
    if (lane == 0) {
        const float clamped = fminf(80.0f, fmaxf(-80.0f, gate_total));
        activated[(long long)expert * output_size + row] =
            (gate_total / (1.0f + expf(-clamped))) * up_total;
    }
}

extern "C" __global__
void bailing_q6_grouped_accumulate_warp(
    const unsigned long long* down_ptrs,
    const float* activated, float* output, const float* weights,
    const int input_size, const int output_size, const int experts
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= output_size) return;
    float total = 0.0f;
    for (int expert = 0; expert < experts; ++expert) {
        const unsigned char* down =
            (const unsigned char*)down_ptrs[expert];
        const float* vector = activated + (long long)expert * input_size;
        float partial = q6k_row_dot_warp(
            down, vector, row, input_size, lane);
        for (int offset = 16; offset > 0; offset >>= 1)
            partial += __shfl_down_sync(0xffffffffu, partial, offset);
        if (lane == 0) total += weights[expert] * partial;
    }
    if (lane == 0) output[row] += total;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
__device__ __forceinline__ void bailing_q6_dp4a_group(
    const unsigned char* row_data, const int group,
    int packed_weights[2][8], float* scale, int* scale_first, int* scale_second
) {
    const int block = group >> 3, sub_block = group & 7;
    const int half = sub_block >> 2, lane_group = sub_block & 3;
    const unsigned char* base = row_data + block * 210;
    const unsigned char* lows =
        base + half * 64 + ((lane_group & 1) ? 32 : 0);
    const unsigned char* highs = base + 128 + half * 32;
    const int shift = (lane_group >> 1) * 4;
    const int bit_shift = lane_group * 2;
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int quad = part * 4 + step;
            unsigned int word, high_word;
            memcpy(&word, lows + quad * 4, 4);
            memcpy(&high_word, highs + quad * 4, 4);
            const unsigned int weights = ((word >> shift) & 0x0f0f0f0fu)
                | (((high_word >> bit_shift) & 0x03030303u) << 4);
            packed_weights[part][step] =
                __vsub4((int)weights, 0x20202020);
        }
    }
    *scale = __half2float(*((const __half*)(base + 208)));
    const signed char* scales = (const signed char*)(base + 192);
    const int scale_base = half * 8 + lane_group * 2;
    *scale_first = scales[scale_base];
    *scale_second = scales[scale_base + 1];
}

extern "C" __global__
void bailing_q6_q8_expert_swiglu_grouped_rows(
    const unsigned char* gate_base, const unsigned char* up_base,
    const int* expert_counts, const int* expert_routes,
    const signed char* input, const __half* input_scales, float* activated,
    const unsigned long long expert_stride, const int max_routes,
    const int top_k, const int input_size, const int output_size,
    const float limit
) {
    const int output_row = blockIdx.x, expert = blockIdx.y;
    if (output_row >= output_size) return;
    const int count = expert_counts[expert];
    if (count <= 0) return;
    const int groups = input_size / 32;
    const unsigned char* gate = gate_base +
        (unsigned long long)expert * expert_stride;
    const unsigned char* up = up_base +
        (unsigned long long)expert * expert_stride;
    const unsigned char* gate_row = gate +
        (long long)output_row * (input_size / 256) * 210;
    const unsigned char* up_row = up +
        (long long)output_row * (input_size / 256) * 210;
    __shared__ float reduced_gate[16][8], reduced_up[16][8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int assignment_base = 0; assignment_base < count;
         assignment_base += 16) {
        float gate_partial[16] = {0.0f};
        float up_partial[16] = {0.0f};
        for (int group = threadIdx.x; group < groups; group += blockDim.x) {
            int gate_weights[2][8], up_weights[2][8];
            float gate_scale, up_scale;
            int gate_first, gate_second, up_first, up_second;
            bailing_q6_dp4a_group(gate_row, group, gate_weights,
                &gate_scale, &gate_first, &gate_second);
            bailing_q6_dp4a_group(up_row, group, up_weights,
                &up_scale, &up_first, &up_second);
            #pragma unroll
            for (int tile = 0; tile < 16; ++tile) {
                const int assignment = assignment_base + tile;
                if (assignment < count) {
                    const int route = expert_routes[
                        (long long)expert * max_routes + assignment];
                    const int token = route / top_k;
                    const signed char* values = input +
                        (long long)token * input_size + group * 32;
                    int gate_dot[2] = {0, 0}, up_dot[2] = {0, 0};
                    #pragma unroll
                    for (int part = 0; part < 2; ++part) {
                        #pragma unroll
                        for (int step = 0; step < 4; ++step) {
                            int activation;
                            memcpy(&activation, values + (part * 4 + step) * 4, 4);
                            gate_dot[part] = __dp4a(
                                gate_weights[part][step], activation, gate_dot[part]);
                            up_dot[part] = __dp4a(
                                up_weights[part][step], activation, up_dot[part]);
                        }
                    }
                    const float activation_scale = __half2float(
                        input_scales[(long long)token * groups + group]);
                    gate_partial[tile] += activation_scale * gate_scale *
                        ((float)gate_first * gate_dot[0] +
                         (float)gate_second * gate_dot[1]);
                    up_partial[tile] += activation_scale * up_scale *
                        ((float)up_first * up_dot[0] +
                         (float)up_second * up_dot[1]);
                }
            }
        }
        #pragma unroll
        for (int tile = 0; tile < 16; ++tile) {
            for (int offset = 16; offset > 0; offset >>= 1) {
                gate_partial[tile] += __shfl_down_sync(
                    0xffffffffu, gate_partial[tile], offset);
                up_partial[tile] += __shfl_down_sync(
                    0xffffffffu, up_partial[tile], offset);
            }
            if (lane == 0) {
                reduced_gate[tile][warp] = gate_partial[tile];
                reduced_up[tile][warp] = up_partial[tile];
            }
        }
        __syncthreads();
        if (threadIdx.x < 16) {
            const int tile = threadIdx.x;
            const int assignment = assignment_base + tile;
            if (assignment < count) {
                float gate_sum = 0.0f, up_sum = 0.0f;
                for (int source_warp = 0; source_warp < 8; ++source_warp) {
                    gate_sum += reduced_gate[tile][source_warp];
                    up_sum += reduced_up[tile][source_warp];
                }
                const int route = expert_routes[
                    (long long)expert * max_routes + assignment];
                if (limit > 0.0f) {
                    gate_sum = fminf(fmaxf(gate_sum, -limit), limit);
                    up_sum = fminf(fmaxf(up_sum, -limit), limit);
                }
                activated[(long long)route * output_size + output_row] =
                    (gate_sum / (1.0f + expf(-fminf(80.0f,
                        fmaxf(-80.0f, gate_sum))))) * up_sum;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__
void bailing_q6_matmul_rows_16(
    const unsigned char* packed, const float* vectors, float* output,
    const int input_size, const int output_size, const int rows
) {
    const int output_row = blockIdx.x;
    const int token_base = blockIdx.y * 16;
    if (output_row >= output_size || token_base >= rows) return;
    float partial[16] = {0.0f};
    for (int input = threadIdx.x; input < input_size; input += blockDim.x) {
        const float weight = q6k_value(
            packed, output_row * input_size + input);
        #pragma unroll
        for (int tile = 0; tile < 16; ++tile) {
            const int token = token_base + tile;
            if (token < rows)
                partial[tile] += weight *
                    vectors[(long long)token * input_size + input];
        }
    }
    #pragma unroll
    for (int tile = 0; tile < 16; ++tile) {
        partial[tile] = block_reduce_sum(partial[tile]);
        __syncthreads();
        if (threadIdx.x == 0 && token_base + tile < rows)
            output[(long long)(token_base + tile) * output_size + output_row] =
                partial[tile];
    }
}

extern "C" __global__
void bailing_q6_q8_matmul_rows(
    const unsigned char* packed, const signed char* vectors,
    const __half* vector_scales, float* output,
    const int input_size, const int output_size, const int rows
) {
    const int output_row = blockIdx.x;
    const int token_base = blockIdx.y * 4;
    if (output_row >= output_size || token_base >= rows) return;
    const int blocks_per_row = input_size >> 8;
    const int groups_per_row = blocks_per_row << 3;
    const unsigned char* row_data =
        packed + (long long)output_row * blocks_per_row * 210;
    float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int group = threadIdx.x; group < groups_per_row; group += blockDim.x) {
        const int block = group >> 3, sub_block = group & 7;
        const int half = sub_block >> 2, lane_group = sub_block & 3;
        const unsigned char* base = row_data + block * 210;
        const unsigned char* lows =
            base + half * 64 + ((lane_group & 1) ? 32 : 0);
        const unsigned char* highs = base + 128 + half * 32;
        const int shift = (lane_group >> 1) * 4;
        const int bit_shift = lane_group * 2;
        int dot[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
        for (int part = 0; part < 2; ++part) {
            for (int step = 0; step < 4; ++step) {
                const int quad = part * 4 + step;
                unsigned int word, high_word;
                memcpy(&word, lows + quad * 4, 4);
                memcpy(&high_word, highs + quad * 4, 4);
                const unsigned int weights = ((word >> shift) & 0x0f0f0f0fu)
                    | (((high_word >> bit_shift) & 0x03030303u) << 4);
                const int biased = __vsub4((int)weights, 0x20202020);
                for (int tile = 0; tile < 4; ++tile) {
                    const int token = token_base + tile;
                    if (token < rows) {
                        const signed char* activation = vectors +
                            (long long)token * input_size + group * 32;
                        int values;
                        memcpy(&values, activation + quad * 4, 4);
                        dot[tile][part] = __dp4a(
                            biased, values, dot[tile][part]);
                    }
                }
            }
        }
        const float d = __half2float(*((const __half*)(base + 208)));
        const signed char* weight_scales = (const signed char*)(base + 192);
        const int scale_base = half * 8 + lane_group * 2;
        for (int tile = 0; tile < 4; ++tile) {
            const int token = token_base + tile;
            if (token < rows) {
                const float activation_scale = __half2float(
                    vector_scales[(long long)token * (input_size / 32) + group]);
                partial[tile] += activation_scale * d *
                    ((float)weight_scales[scale_base] * (float)dot[tile][0] +
                     (float)weight_scales[scale_base + 1] * (float)dot[tile][1]);
            }
        }
    }
    for (int tile = 0; tile < 4; ++tile) {
        partial[tile] = block_reduce_sum(partial[tile]);
        __syncthreads();
        if (threadIdx.x == 0 && token_base + tile < rows)
            output[(long long)(token_base + tile) * output_size + output_row] =
                partial[tile];
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
extern "C" __global__
void bailing_mla_attention(
    const float* query_nope, const float* query_rope,
    const float* kv_b, const float* latents, const float* rope_keys,
    float* scores, float* output,
    const int positions, const int heads, const int qk_nope,
    const int qk_rope, const int v_head_dim, const int kv_lora
) {
    // Absorbed MLA attention for one token: one block per head.
    //
    // "Absorbed" means kv_b is folded into the query and the output rather than
    // used to decompress the cache, so attention runs against the raw 512-wide
    // latent. That is the whole reason the KV cache is 8.9x smaller here; see
    // mla_attention_absorbed in flyweight_v2_bailing.hpp for the identity.
    //
    // `scores` is caller-supplied scratch of at least `heads * positions`,
    // because positions is unbounded and the softmax needs somewhere to live.
    // Requires kv_lora <= 512. Launch: grid heads, block 128.
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    if (head >= heads || kv_lora > 512) return;

    __shared__ float projected[512];
    __shared__ float accumulated[512];
    __shared__ float reduce[128];
    __shared__ float shared_max, shared_sum;

    const float* head_weights = kv_b + (long long)head * (qk_nope + v_head_dim) * kv_lora;
    const float* qn = query_nope + (long long)head * qk_nope;
    const float* qr = query_rope + (long long)head * qk_rope;
    float* head_scores = scores + (long long)head * positions;
    const float scale = rsqrtf((float)(qk_nope + qk_rope));

    // 1. Pull the query through kv_b's key half once, instead of pushing every
    //    cached latent through it. O(1) per token rather than O(context).
    for (int i = lane; i < kv_lora; i += 128) {
        float total = 0.0f;
        for (int row = 0; row < qk_nope; ++row)
            total += qn[row] * head_weights[(long long)row * kv_lora + i];
        projected[i] = total;
    }
    __syncthreads();

    // 2. Scores against the latent, plus the shared rope half.
    for (int position = lane; position < positions; position += 128) {
        const float* latent = latents + (long long)position * kv_lora;
        float total = 0.0f;
        for (int i = 0; i < kv_lora; ++i) total += projected[i] * latent[i];
        const float* rope = rope_keys + (long long)position * qk_rope;
        for (int i = 0; i < qk_rope; ++i) total += qr[i] * rope[i];
        head_scores[position] = total * scale;
    }
    __syncthreads();

    // 3. Softmax, max-shifted. Two block reductions over a strided range.
    float local_max = -3.0e38f;
    for (int position = lane; position < positions; position += 128)
        local_max = fmaxf(local_max, head_scores[position]);
    reduce[lane] = local_max;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (lane < stride) reduce[lane] = fmaxf(reduce[lane], reduce[lane + stride]);
        __syncthreads();
    }
    if (lane == 0) shared_max = reduce[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int position = lane; position < positions; position += 128) {
        const float value = __expf(head_scores[position] - shared_max);
        head_scores[position] = value;
        local_sum += value;
    }
    reduce[lane] = local_sum;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (lane < stride) reduce[lane] += reduce[lane + stride];
        __syncthreads();
    }
    if (lane == 0) shared_sum = reduce[0] > 0.0f ? 1.0f / reduce[0] : 0.0f;
    __syncthreads();
    for (int position = lane; position < positions; position += 128)
        head_scores[position] *= shared_sum;
    __syncthreads();

    // 4. Mix in latent space, then decompress once through kv_b's value half.
    for (int i = lane; i < kv_lora; i += 128) {
        float total = 0.0f;
        for (int position = 0; position < positions; ++position)
            total += head_scores[position] * latents[(long long)position * kv_lora + i];
        accumulated[i] = total;
    }
    __syncthreads();

    for (int row = lane; row < v_head_dim; row += 128) {
        const float* source = head_weights + (long long)(qk_nope + row) * kv_lora;
        float total = 0.0f;
        for (int i = 0; i < kv_lora; ++i) total += source[i] * accumulated[i];
        output[(long long)head * v_head_dim + row] = total;
    }
}

// Parallel absorbed-MLA decode.  The original kernel above is intentionally
// retained as the compact correctness fallback.  Splitting the operation lets
// the score phase scale across context tiles instead of assigning an entire
// history scan to one block per head.
extern "C" __global__
void bailing_mla_project(
    const float* query_nope, const float* kv_b, float* projected,
    const int heads, const int qk_nope, const int v_head_dim,
    const int kv_lora
) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    if (head >= heads) return;
    const float* weights = kv_b +
        (long long)head * (qk_nope + v_head_dim) * kv_lora;
    const float* query = query_nope + (long long)head * qk_nope;
    for (int column = lane; column < kv_lora; column += blockDim.x) {
        float total = 0.0f;
        for (int row = 0; row < qk_nope; ++row)
            total += query[row] * weights[(long long)row * kv_lora + column];
        projected[(long long)head * kv_lora + column] = total;
    }
}

extern "C" __global__
void bailing_mla_scores(
    const float* projected, const float* query_rope,
    const float* latents, const float* rope_keys, float* scores,
    const int positions, const int heads, const int qk_nope,
    const int qk_rope, const int kv_lora
) {
    const int head = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int position = blockIdx.y * 8 + warp;
    if (head >= heads || position >= positions) return;
    const float* p = projected + (long long)head * kv_lora;
    const float* latent = latents + (long long)position * kv_lora;
    const float* query = query_rope + (long long)head * qk_rope;
    const float* rope = rope_keys + (long long)position * qk_rope;
    float total = 0.0f;
    for (int i = lane; i < kv_lora; i += 32) total += p[i] * latent[i];
    for (int i = lane; i < qk_rope; i += 32) total += query[i] * rope[i];
    for (int offset = 16; offset > 0; offset >>= 1)
        total += __shfl_down_sync(0xffffffff, total, offset);
    if (lane == 0)
        scores[(long long)head * positions + position] =
            total * rsqrtf((float)(qk_nope + qk_rope));
}

// Two heads attend to the same compressed MLA cache. A warp computes both
// head/position dots together so every latent and rope-key value is loaded
// once instead of twice. Unlike shared-memory head tiling, this retains one
// independent position per warp and has thousands of blocks at long context.
extern "C" __global__
void bailing_mla_scores_pair(
    const float* projected, const float* query_rope,
    const float* latents, const float* rope_keys, float* scores,
    const int positions, const int heads, const int qk_nope,
    const int qk_rope, const int kv_lora
) {
    const int first_head = blockIdx.x * 2;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int position = blockIdx.y * 8 + warp;
    if (first_head >= heads || position >= positions) return;
    const bool has_second = first_head + 1 < heads;
    const float* first_p = projected + (long long)first_head * kv_lora;
    const float* second_p = first_p + kv_lora;
    const float* first_query = query_rope + (long long)first_head * qk_rope;
    const float* second_query = first_query + qk_rope;
    const float* latent = latents + (long long)position * kv_lora;
    const float* rope = rope_keys + (long long)position * qk_rope;
    float first_total = 0.0f, second_total = 0.0f;
    for (int i = lane; i < kv_lora; i += 32) {
        const float cache = latent[i];
        first_total += first_p[i] * cache;
        if (has_second) second_total += second_p[i] * cache;
    }
    for (int i = lane; i < qk_rope; i += 32) {
        const float cache = rope[i];
        first_total += first_query[i] * cache;
        if (has_second) second_total += second_query[i] * cache;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        first_total += __shfl_down_sync(0xffffffff, first_total, offset);
        second_total += __shfl_down_sync(0xffffffff, second_total, offset);
    }
    if (lane == 0) {
        const float scale = rsqrtf((float)(qk_nope + qk_rope));
        scores[(long long)first_head * positions + position] =
            first_total * scale;
        if (has_second)
            scores[(long long)(first_head + 1) * positions + position] =
                second_total * scale;
    }
}

extern "C" __global__
void bailing_mla_softmax(float* scores, const int positions, const int heads) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    if (head >= heads) return;
    float* values = scores + (long long)head * positions;
    __shared__ float reduce[128];
    float local = -3.0e38f;
    for (int i = lane; i < positions; i += 128) local = fmaxf(local, values[i]);
    reduce[lane] = local;
    __syncthreads();
    for (int stride = 64; stride; stride >>= 1) {
        if (lane < stride) reduce[lane] = fmaxf(reduce[lane], reduce[lane + stride]);
        __syncthreads();
    }
    const float maximum = reduce[0];
    local = 0.0f;
    for (int i = lane; i < positions; i += 128) {
        const float value = __expf(values[i] - maximum);
        values[i] = value;
        local += value;
    }
    reduce[lane] = local;
    __syncthreads();
    for (int stride = 64; stride; stride >>= 1) {
        if (lane < stride) reduce[lane] += reduce[lane + stride];
        __syncthreads();
    }
    const float inverse = reduce[0] > 0.0f ? 1.0f / reduce[0] : 0.0f;
    for (int i = lane; i < positions; i += 128) values[i] *= inverse;
}

extern "C" __global__
void bailing_mla_accumulate(
    const float* scores, const float* latents, float* accumulated,
    const int positions, const int heads, const int kv_lora
) {
    const int head = blockIdx.x;
    const int column = blockIdx.y * blockDim.x + threadIdx.x;
    if (head >= heads || column >= kv_lora) return;
    const float* weights = scores + (long long)head * positions;
    float total = 0.0f;
    for (int position = 0; position < positions; ++position)
        total += weights[position] * latents[(long long)position * kv_lora + column];
    accumulated[(long long)head * kv_lora + column] = total;
}

// Split the long value reduction across independent blocks. The baseline has
// only heads * ceil(kv_lora / 128) blocks, and every thread carries one serial
// dependency chain across the entire context. At long context that exposes
// latency instead of bandwidth. Partial sums provide enough blocks to occupy
// the GPU; the tiny follow-up reduction combines them.
extern "C" __global__
void bailing_mla_accumulate_split(
    const float* scores, const float* latents, float* partials,
    const int positions, const int heads, const int kv_lora, const int splits
) {
    const int head = blockIdx.x / splits;
    const int split = blockIdx.x - head * splits;
    const int column = blockIdx.y * blockDim.x + threadIdx.x;
    if (head >= heads || column >= kv_lora) return;
    const int begin = (positions * split) / splits;
    const int end = (positions * (split + 1)) / splits;
    const float* weights = scores + (long long)head * positions;
    float total = 0.0f;
    for (int position = begin; position < end; ++position)
        total += weights[position] *
            latents[(long long)position * kv_lora + column];
    partials[((long long)split * heads + head) * kv_lora + column] = total;
}

extern "C" __global__
void bailing_mla_accumulate_reduce(
    const float* partials, float* accumulated,
    const int heads, const int kv_lora, const int splits
) {
    const int head = blockIdx.x;
    const int column = blockIdx.y * blockDim.x + threadIdx.x;
    if (head >= heads || column >= kv_lora) return;
    float total = partials[(long long)head * kv_lora + column];
    for (int split = 1; split < splits; ++split)
        total += partials[
            ((long long)split * heads + head) * kv_lora + column];
    accumulated[(long long)head * kv_lora + column] = total;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Position-parallel decode scores. The latent cache is shared across heads --
// that is what MLA compression means -- yet bailing_mla_scores re-reads it
// once per head (a heads-wide grid.x). Here a warp owns one position, loads
// each latent and rope-key value once, and feeds it to every head's dot
// product, so cache traffic no longer scales with head count. The per-head
// accumulation order is identical to bailing_mla_scores (lane-strided sum,
// then the same warp shuffle reduction), so the scores are bit-identical.
extern "C" __global__
void bailing_mla_scores_fused(
    const float* projected, const float* query_rope,
    const float* latents, const float* rope_keys, float* scores,
    const int positions, const int heads, const int qk_nope,
    const int qk_rope, const int kv_lora
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int position = blockIdx.x * (blockDim.x >> 5) + warp;
    if (position >= positions) return;
    const float* latent = latents + (long long)position * kv_lora;
    const float* rope = rope_keys + (long long)position * qk_rope;
    const float scale = rsqrtf((float)(qk_nope + qk_rope));
    for (int base = 0; base < heads; base += 16) {
        float totals[16];
        #pragma unroll
        for (int h = 0; h < 16; ++h) totals[h] = 0.0f;
        for (int i = lane; i < kv_lora; i += 32) {
            const float cache = latent[i];
            #pragma unroll
            for (int h = 0; h < 16; ++h)
                if (base + h < heads)
                    totals[h] +=
                        projected[(long long)(base + h) * kv_lora + i] * cache;
        }
        for (int i = lane; i < qk_rope; i += 32) {
            const float cache = rope[i];
            #pragma unroll
            for (int h = 0; h < 16; ++h)
                if (base + h < heads)
                    totals[h] +=
                        query_rope[(long long)(base + h) * qk_rope + i] * cache;
        }
        #pragma unroll
        for (int h = 0; h < 16; ++h) {
            if (base + h >= heads) continue;
            float total = totals[h];
            for (int offset = 16; offset > 0; offset >>= 1)
                total += __shfl_down_sync(0xffffffff, total, offset);
            if (lane == 0)
                scores[(long long)(base + h) * positions + position] =
                    total * scale;
        }
    }
}

// bailing_mla_project with the column loop unrolled onto a 2D grid. The
// original runs 16 blocks for an 8.4 MB f32 kv_b walk and is latency-bound;
// this one is the same serial row sum per column (bit-identical), just with
// four times the threads in flight.
extern "C" __global__
void bailing_mla_project_fused(
    const float* query_nope, const float* kv_b, float* projected,
    const int heads, const int qk_nope, const int v_head_dim,
    const int kv_lora
) {
    const int head = blockIdx.x;
    const int column = blockIdx.y * blockDim.x + threadIdx.x;
    if (head >= heads || column >= kv_lora) return;
    const float* weights = kv_b +
        (long long)head * (qk_nope + v_head_dim) * kv_lora;
    const float* query = query_nope + (long long)head * qk_nope;
    float total = 0.0f;
    for (int row = 0; row < qk_nope; ++row)
        total += query[row] * weights[(long long)row * kv_lora + column];
    projected[(long long)head * kv_lora + column] = total;
}

// bailing_mla_output re-shaped from thread-per-row (each thread streaming its
// own 2 KB weight row, latency-bound at 16 blocks) to warp-per-row with
// coalesced lane-strided loads and a shuffle reduction. The reduction tree
// rounds differently from the serial sum; the logits gate allows 1e-3.
extern "C" __global__
void bailing_mla_output_fused(
    const float* accumulated, const float* kv_b, float* output,
    const int heads, const int qk_nope, const int v_head_dim,
    const int kv_lora
) {
    const int head = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y * (blockDim.x >> 5) + warp;
    if (head >= heads || row >= v_head_dim) return;
    const float* values = accumulated + (long long)head * kv_lora;
    const float* source = kv_b +
        ((long long)head * (qk_nope + v_head_dim) + qk_nope + row) * kv_lora;
    float total = 0.0f;
    for (int i = lane; i < kv_lora; i += 32) total += source[i] * values[i];
    for (int offset = 16; offset > 0; offset >>= 1)
        total += __shfl_down_sync(0xffffffff, total, offset);
    if (lane == 0) output[(long long)head * v_head_dim + row] = total;
}

// The same shared-read restructuring for the value phase. Each block owns a
// contiguous position range and a column chunk; every latent value in that
// tile is loaded once and scattered into all heads' accumulators, where
// bailing_mla_accumulate re-walked the whole cache per head. Partials use the
// bailing_mla_accumulate_split layout so its reduce kernel finishes the job;
// within a split the position order matches the serial kernel, so splits == 1
// is bit-identical and splits > 1 differs only by the split-boundary rounding
// the _split kernel already introduced.
extern "C" __global__
void bailing_mla_accumulate_fused(
    const float* scores, const float* latents, float* partials,
    const int positions, const int heads, const int kv_lora, const int splits
) {
    const int split = blockIdx.x;
    const int column = blockIdx.y * blockDim.x + threadIdx.x;
    if (split >= splits || column >= kv_lora) return;
    const int begin = (int)(((long long)positions * split) / splits);
    const int end = (int)(((long long)positions * (split + 1)) / splits);
    for (int base = 0; base < heads; base += 16) {
        float totals[16];
        #pragma unroll
        for (int h = 0; h < 16; ++h) totals[h] = 0.0f;
        for (int position = begin; position < end; ++position) {
            const float cache = latents[(long long)position * kv_lora + column];
            #pragma unroll
            for (int h = 0; h < 16; ++h)
                if (base + h < heads)
                    totals[h] +=
                        scores[(long long)(base + h) * positions + position] *
                        cache;
        }
        #pragma unroll
        for (int h = 0; h < 16; ++h)
            if (base + h < heads)
                partials[((long long)split * heads + base + h) * kv_lora +
                         column] = totals[h];
    }
}

extern "C" __global__
void bailing_mla_output(
    const float* accumulated, const float* kv_b, float* output,
    const int heads, const int qk_nope, const int v_head_dim,
    const int kv_lora
) {
    const int head = blockIdx.x;
    const int row = threadIdx.x;
    if (head >= heads) return;
    const float* values = accumulated + (long long)head * kv_lora;
    const float* weights = kv_b +
        ((long long)head * (qk_nope + v_head_dim) + qk_nope) * kv_lora;
    for (int output_row = row; output_row < v_head_dim; output_row += blockDim.x) {
        float total = 0.0f;
        const float* source = weights + (long long)output_row * kv_lora;
        for (int i = 0; i < kv_lora; ++i) total += source[i] * values[i];
        output[(long long)head * v_head_dim + output_row] = total;
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
extern "C" __global__
void bailing_kda_recurrent_chunk(
    const float* queries, const float* keys, const float* values,
    const float* gate_raw, const float* beta_logits,
    const float* a_log, const float* dt_bias,
    float* state, float* output,
    const int rows, const int heads, const int head_dim, const float epsilon
) {
    // Kimi Delta Attention over a chunk, one block per head, state held in
    // registers across the token loop. Structurally this is
    // qwen_delta_recurrent_chunk with one change, which is the whole difference
    // between DeltaNet and KDA:
    //
    //     DeltaNet   local_state[key] *= decay_scale    (one scalar per head)
    //     KDA        local_state[key] *= shared_decay[key]  (one per channel)
    //
    // The decay is therefore a vector, computed by thread `lane` for key=lane
    // and shared, because a thread owns one VALUE column and touches every KEY
    // row. The gate formula itself is identical to DeltaNet's
    // expf(coefficient * softplus(x + bias)) with a negative coefficient; only
    // its argument and bias are per channel here rather than per head.
    //
    // Requires head_dim == 128. Launch: grid heads, block 128.
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    if (head >= heads || head_dim != 128) return;
    float local_state[128];
    #pragma unroll
    for (int key = 0; key < 128; ++key)
        local_state[key] = state[(head * 128 + key) * 128 + lane];
    __shared__ float shared_key[128], shared_query[128], shared_decay[128];
    __shared__ float query_sums[4], key_sums[4];
    __shared__ float beta, query_inverse_norm, key_inverse_norm;
    const float coefficient = -expf(a_log[head]);
    for (int token = 0; token < rows; ++token) {
        const long long base = ((long long)token * heads + head) * 128;
        const float query_raw = queries[base + lane];
        const float key_raw = keys[base + lane];
        float query_partial = query_raw * query_raw;
        float key_partial = key_raw * key_raw;
        for (int offset = 16; offset > 0; offset >>= 1) {
            query_partial += __shfl_down_sync(0xffffffff, query_partial, offset);
            key_partial += __shfl_down_sync(0xffffffff, key_partial, offset);
        }
        if ((lane & 31) == 0) {
            query_sums[lane >> 5] = query_partial;
            key_sums[lane >> 5] = key_partial;
        }
        __syncthreads();
        if (lane == 0) {
            const float query_square =
                query_sums[0] + query_sums[1] + query_sums[2] + query_sums[3];
            const float key_square =
                key_sums[0] + key_sums[1] + key_sums[2] + key_sums[3];
            // The query carries the 1/sqrt(head_dim) attention scale.
            query_inverse_norm = rsqrtf(query_square + epsilon) * rsqrtf(128.0f);
            key_inverse_norm = rsqrtf(key_square + epsilon);
            beta = 1.0f / (1.0f + expf(-beta_logits[token * heads + head]));
        }
        __syncthreads();
        shared_query[lane] = query_raw * query_inverse_norm;
        shared_key[lane] = key_raw * key_inverse_norm;
        {
            const float raw = gate_raw[base + lane] + dt_bias[head * 128 + lane];
            // Guarded softplus: above 20 the identity is exact in float and
            // expf would overflow.
            const float softplus = raw > 20.0f ? raw : log1pf(expf(raw));
            shared_decay[lane] = expf(coefficient * softplus);
        }
        __syncthreads();
        const float value = values[base + lane];
        float memory = 0.0f;
        #pragma unroll
        for (int key = 0; key < 128; ++key) {
            local_state[key] *= shared_decay[key];
            memory += local_state[key] * shared_key[key];
        }
        const float delta = (value - memory) * beta;
        float core = 0.0f;
        #pragma unroll
        for (int key = 0; key < 128; ++key) {
            local_state[key] += shared_key[key] * delta;
            core += local_state[key] * shared_query[key];
        }
        output[base + lane] = core;
        __syncthreads();
    }
    #pragma unroll
    for (int key = 0; key < 128; ++key)
        state[(head * 128 + key) * 128 + lane] = local_state[key];
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
extern "C" __global__
void q8_matmul_tiled(
    const unsigned char* packed, const float* input, float* output,
    const int input_size, const int output_size, const int rows
) {
    // Shared-tile Q8 GEMM for the chunked prefill path: a 32-row x 32-token
    // block dequantizes each weight tile once into shared memory and shares
    // the activation tile across all rows, so weight and activation bytes
    // are each reused 32x (vs once per token in the warp-per-row kernel).
    // Requires input_size % 32 == 0 (always true for Q8_0 matrices).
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
                const long long block = absolute >> 5;
                const int within = (int)(absolute & 31);
                const float scale = __half2float(*((const __half*)(packed + block * 34)));
                weight_tile[local][k] =
                    (float)(*((const signed char*)(packed + block * 34 + 2 + within))) * scale;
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
            output[(long long)token * output_size + row] = acc[r];
    }
}

template<typename KT, typename VT>
__device__ void kv_prefill_impl(
    const float* queries, const KT* keys, const VT* values,
    float* output, const int heads, const int kv_heads,
    const int head_dim, const int base_position, const int rows,
    const int capacity, const float scale, const int attention_window
) {
    // Chunked-prefill attention: each warp owns 4 consecutive query rows for
    // one head and streams the KV cache ONCE for all of them with an online
    // softmax, instead of one full-cache pass per token. No shared memory or
    // block syncs; warps are fully independent. Requires head_dim % 32 == 0
    // and head_dim <= 256 (host falls back to the per-token path otherwise).
    const int head = blockIdx.x;
    if (head >= heads) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int tile = (blockIdx.y * warps + warp) * 4;
    if (tile >= rows) return;
    const int group = heads / kv_heads;
    const int kv_head = head / group;
    const int dims = head_dim / 32;
    const int count = min(4, rows - tile);
    float q[4][8], acc[4][8], m[4], l[4];
    for (int i = 0; i < 4; ++i) {
        m[i] = -3.402823466e+38F;
        l[i] = 0.0f;
        for (int d = 0; d < 8; ++d) {
            acc[i][d] = 0.0f;
            q[i][d] = (i < count && d < dims)
                ? queries[(tile + i) * heads * head_dim
                          + head * head_dim + lane + 32 * d]
                : 0.0f;
        }
    }
    const int last = base_position + tile + count - 1;
    for (int position = 0; position <= last; ++position) {
        float k[8], v[8];
        const KT* key_row = keys + ((long long)kv_head * capacity + position) * head_dim;
        const VT* value_row = values + ((long long)kv_head * capacity + position) * head_dim;
        for (int d = 0; d < 8; ++d) {
            k[d] = d < dims ? kv_ld(key_row, lane + 32 * d) : 0.0f;
            v[d] = d < dims ? kv_ld(value_row, lane + 32 * d) : 0.0f;
        }
        for (int i = 0; i < count; ++i) {
            if (position > base_position + tile + i) continue;
            if (attention_window > 0 &&
                position < base_position + tile + i - attention_window + 1) continue;
            float partial = 0.0f;
            for (int d = 0; d < 8; ++d) partial += q[i][d] * k[d];
            for (int offset = 16; offset > 0; offset >>= 1)
                partial += __shfl_xor_sync(0xffffffff, partial, offset);
            const float score = partial * scale;
            const float peak = fmaxf(m[i], score);
            const float rescale = expf(m[i] - peak);
            const float weight = expf(score - peak);
            l[i] = l[i] * rescale + weight;
            for (int d = 0; d < 8; ++d)
                acc[i][d] = acc[i][d] * rescale + weight * v[d];
            m[i] = peak;
        }
    }
    for (int i = 0; i < count; ++i) {
        const float inverse = 1.0f / l[i];
        for (int d = 0; d < dims; ++d)
            output[(tile + i) * heads * head_dim + head * head_dim + lane + 32 * d]
                = acc[i][d] * inverse;
    }
}
#define KV_PREFILL(name, KT, VT) \
extern "C" __global__ void name( \
    const float* queries, const KT* keys, const VT* values, \
    float* output, const int heads, const int kv_heads, \
    const int head_dim, const int base_position, const int rows, \
    const int capacity, const float scale, const int attention_window \
) { kv_prefill_impl<KT, VT>(queries, keys, values, output, heads, kv_heads, head_dim, base_position, rows, capacity, scale, attention_window); }
// Fused prefill only for matched K/V precision; the host uses the per-token
// score/value path when cache_type_k != cache_type_v.
KV_PREFILL(kv_attention_prefill, float, float)
KV_PREFILL(kv_attention_prefill_f16, __half, __half)
KV_PREFILL(kv_attention_prefill_bf16, __nv_bfloat16, __nv_bfloat16)
#undef KV_PREFILL

// q8_0 fused prefill (diagonal K==V==q8_0). Same online-softmax as the templated
// path but K/V rows are (head_dim/32)-block byte rows read via kv_ld_q8.
extern "C" __global__ void kv_attention_prefill_q8(
    const float* queries, const unsigned char* keys, const unsigned char* values,
    float* output, const int heads, const int kv_heads,
    const int head_dim, const int base_position, const int rows,
    const int capacity, const float scale
) {
    const int head = blockIdx.x;
    if (head >= heads) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int tile = (blockIdx.y * warps + warp) * 4;
    if (tile >= rows) return;
    const int group = heads / kv_heads;
    const int kv_head = head / group;
    const int dims = head_dim / 32;
    const int count = min(4, rows - tile);
    float q[4][8], acc[4][8], m[4], l[4];
    for (int i = 0; i < 4; ++i) {
        m[i] = -3.402823466e+38F; l[i] = 0.0f;
        for (int d = 0; d < 8; ++d) {
            acc[i][d] = 0.0f;
            q[i][d] = (i < count && d < dims)
                ? queries[(tile + i) * heads * head_dim + head * head_dim + lane + 32 * d]
                : 0.0f;
        }
    }
    const int last = base_position + tile + count - 1;
    for (int position = 0; position <= last; ++position) {
        float k[8], v[8];
        const unsigned char* key_row = keys + ((long long)kv_head * capacity + position) * dims * 34;
        const unsigned char* value_row = values + ((long long)kv_head * capacity + position) * dims * 34;
        for (int d = 0; d < 8; ++d) {
            k[d] = d < dims ? kv_ld_q8(key_row, lane + 32 * d) : 0.0f;
            v[d] = d < dims ? kv_ld_q8(value_row, lane + 32 * d) : 0.0f;
        }
        for (int i = 0; i < count; ++i) {
            if (position > base_position + tile + i) continue;
            float partial = 0.0f;
            for (int d = 0; d < 8; ++d) partial += q[i][d] * k[d];
            for (int offset = 16; offset > 0; offset >>= 1)
                partial += __shfl_xor_sync(0xffffffff, partial, offset);
            const float score = partial * scale;
            const float peak = fmaxf(m[i], score);
            const float rescale = expf(m[i] - peak);
            const float weight = expf(score - peak);
            l[i] = l[i] * rescale + weight;
            for (int d = 0; d < 8; ++d) acc[i][d] = acc[i][d] * rescale + weight * v[d];
            m[i] = peak;
        }
    }
    for (int i = 0; i < count; ++i) {
        const float inverse = 1.0f / l[i];
        for (int d = 0; d < dims; ++d)
            output[(tile + i) * heads * head_dim + head * head_dim + lane + 32 * d]
                = acc[i][d] * inverse;
    }
}

extern "C" __global__
void qwen_argmax(const float* values, unsigned int* output, const int elements) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int best = 0;
    float maximum = values[0];
    for (int index = 1; index < elements; ++index) {
        if (values[index] > maximum) { maximum = values[index]; best = index; }
    }
    *output = (unsigned int)best;
}


// Chunked WY-representation gated DeltaNet, used for prefill row batches.
// native/tools/deltanet_chunked.cu holds the same source for use with the
// CuPy harness in native/tools/kernel_harness.py; keep the two in step.
//
// The sequential kernels (qwen_delta_recurrent{,_split,_rows,_chunk}) walk one
// token at a time with the state matrix live in registers, so a prefill chunk
// of L tokens costs L serial steps across only `value_heads` blocks.  The
// chunked form rewrites the same recurrence
//
//     S_i = d_i (I - b_i k_i k_i^T) S_{i-1} + b_i k_i v_i^T
//
// so that everything inside a chunk of 64 tokens is matrix work and only the
// chunk-to-chunk state hand-off stays serial, cutting the critical path to
// L/64 steps and widening the grid to chunks x heads.
//
// Derivation.  Let g_i = log d_i and G_i the inclusive cumulative sum of g
// within the chunk (G anchored at 0 before the chunk's first token).  Writing
// S_i = exp(G_i) * Shat_i turns the recurrence into
//
//     Shat_i = Shat_{i-1} + k_i w_i^T,   w_i = exp(-G_i) beta_i v_i
//                                             - Shat_{i-1}^T (beta_i k_i)
//
// and substituting w_i = exp(-G_i) omega_i keeps every factor bounded by 1:
//
//     omega_i + sum_{j<i} A_ij omega_j = beta_i v_i - exp(G_i) (beta_i k_i)^T S_start
//     A_ij = exp(G_i - G_j) * beta_i * (k_i . k_j)      for j < i
//
// With T = (I + A)^-1 (unit lower triangular), Wm = T * diag(exp(G) beta) K and
// U = T * diag(beta) V, both computable without the state:
//
//     Omega   = U - Wm * S_start
//     S_end   = exp(G_last) * S_start + Ktilde^T * Omega,  Ktilde_j = exp(G_last - G_j) k_j
//     core_i  = S_start^T (exp(G_i) q_i) + sum_{j<=i} P_ij * omega_j
//     P_ij    = exp(G_i - G_j) * (q_i . k_j)            for j <= i
//
// q and k are the L2-normalized projections; q additionally carries the
// 1/sqrt(head_dim) scale, exactly as the sequential kernels apply it.
//
// Fixed to head_dim == 128 and chunk == 64; the host keeps the sequential
// kernels for decode and for any other geometry.  Shared memory per block is
// held at or below 32 KB because the driver never opts in past the 48 KB
// default.

#define DELTA_CHUNK 64
#define DELTA_DIM 128
#define DELTA_SLAB 32

// Pass 1: per-token scalars (log-decay cumsum, beta, normalization) and the two
// 64x64 score matrices.  Grid (chunks, value_heads), block 256.
extern "C" __global__
void qwen_delta_wy_scores(
    const float* convolved, const float* beta_logits, const float* decay_logits,
    const float* decay_coefficients, const float* dt_bias,
    float* attn, float* pmat, float* g_cumsum, float* beta_out,
    float* qinv_out, float* kinv_out,
    const int rows, const int key_heads, const int value_heads
) {
    const int chunk = blockIdx.x;
    const int head = blockIdx.y;
    const int base = chunk * DELTA_CHUNK;
    const int valid = rows - base < DELTA_CHUNK ? rows - base : DELTA_CHUNK;
    if (valid <= 0) return;
    const int key_head = head % key_heads;
    const int total_key = key_heads * DELTA_DIM;
    const int key_off = key_head * DELTA_DIM;
    const long long stride = (long long)(total_key * 2 + value_heads * DELTA_DIM);
    const int tid = threadIdx.x;

    // Slabs are stored dimension-major so a thread's four tile rows are
    // contiguous in shared memory; the +1 pad keeps the strided reads off a
    // single bank.
    __shared__ float qs[DELTA_SLAB][DELTA_CHUNK + 1];
    __shared__ float ks[DELTA_SLAB][DELTA_CHUNK + 1];
    __shared__ float gcum[DELTA_CHUNK];
    __shared__ float betas[DELTA_CHUNK];
    __shared__ float qinv[DELTA_CHUNK];
    __shared__ float kinv[DELTA_CHUNK];

    // One warp per token: L2 norms, beta, and the per-token log decay.
    for (int t = tid >> 5; t < DELTA_CHUNK; t += 8) {
        const int lane = tid & 31;
        if (t >= valid) {
            if (lane == 0) { gcum[t] = 0.0f; betas[t] = 0.0f; qinv[t] = 0.0f; kinv[t] = 0.0f; }
            continue;
        }
        const float* row = convolved + (long long)(base + t) * stride;
        float key_square = 0.0f, query_square = 0.0f;
        for (int d = lane; d < DELTA_DIM; d += 32) {
            const float k = row[total_key + key_off + d];
            const float q = row[key_off + d];
            key_square += k * k;
            query_square += q * q;
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            key_square += __shfl_down_sync(0xffffffff, key_square, offset);
            query_square += __shfl_down_sync(0xffffffff, query_square, offset);
        }
        if (lane == 0) {
            qinv[t] = rsqrtf(query_square + 1.0e-6f) * rsqrtf((float)DELTA_DIM);
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(            kinv[t] = rsqrtf(key_square + 1.0e-6f);
            const long long scalar = (long long)(base + t) * value_heads + head;
            betas[t] = 1.0f / (1.0f + expf(-beta_logits[scalar]));
            const float softplus_input = decay_logits[scalar] + dt_bias[head];
            const float softplus = softplus_input > 20.0f
                ? softplus_input : log1pf(expf(softplus_input));
            gcum[t] = decay_coefficients[head] * softplus;
        }
    }
    __syncthreads();
    // Inclusive prefix sum of the log decays. 64 serial adds on one thread is
    // cheaper than the barriers a parallel scan of this length would cost.
    if (tid == 0) {
        float running = 0.0f;
        for (int t = 0; t < valid; ++t) { running += gcum[t]; gcum[t] = running; }
    }
    __syncthreads();
    if (tid < valid) {
        const long long scalar = (long long)(base + tid) * value_heads + head;
        g_cumsum[scalar] = gcum[tid];
        beta_out[scalar] = betas[tid];
        // Published so the solve and the state pass do not each repeat a full
        // pass over the projections just to recover these two scalars.
        qinv_out[scalar] = qinv[tid];
        kinv_out[scalar] = kinv[tid];
    }

    // P = Qn Kn^T and A = Kn Kn^T, both 64x64 over a 128-deep reduction, as one
    // blocked GEMM: 256 threads in a 16x16 arrangement, each holding a 4x4 tile
    // of both outputs. Twelve shared loads feed 32 FMAs per step, where the
    // dot-product-per-thread form managed one load per FMA.
    const int tx = tid & 15, ty = tid >> 4;
    const int i0 = ty * 4, j0 = tx * 4;
    float pacc[4][4] = {}, aacc[4][4] = {};
    for (int slab = 0; slab < DELTA_DIM; slab += DELTA_SLAB) {
        for (int index = tid; index < DELTA_SLAB * DELTA_CHUNK; index += blockDim.x) {
            const int t = index / DELTA_SLAB, d = index % DELTA_SLAB;
            float q = 0.0f, k = 0.0f;
            if (t < valid) {
                const float* row = convolved + (long long)(base + t) * stride;
                // Fold the normalizers in on the way to shared memory.
                q = row[key_off + slab + d] * qinv[t];
                k = row[total_key + key_off + slab + d] * kinv[t];
            }
            qs[d][t] = q;
            ks[d][t] = k;
        }
        __syncthreads();
        for (int d = 0; d < DELTA_SLAB; ++d) {
            float column[4], query_row[4], key_row[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) column[c] = ks[d][j0 + c];
            #pragma unroll
            for (int r = 0; r < 4; ++r) { query_row[r] = qs[d][i0 + r]; key_row[r] = ks[d][i0 + r]; }
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    pacc[r][c] += query_row[r] * column[c];
                    aacc[r][c] += key_row[r] * column[c];
                }
        }
        __syncthreads();
    }

    const long long mat = ((long long)chunk * value_heads + head)
        * (DELTA_CHUNK * DELTA_CHUNK);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = i0 + r;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int j = j0 + c;
            // Tail rows and columns of a partial chunk are zeroed here so the
            // solve and the state pass can run the full 64 without branching.
            const float decay = expf(gcum[i] - gcum[j]);
            const bool live = i < valid && j < valid;
            pmat[mat + i * DELTA_CHUNK + j] =
                (live && j <= i) ? pacc[r][c] * decay : 0.0f;
            attn[mat + i * DELTA_CHUNK + j] =
                (live && j < i) ? aacc[r][c] * betas[i] * decay : 0.0f;
        }
    }
}

// Pass 2: invert (I + A) and apply it to the two right-hand sides, producing
// Wm (64 x 128, against the state) and U (64 x 128, the state-free part of
// Omega).  Grid (chunks, value_heads), block 256.
//
// The substitution gives each of the first 64 threads one column of
// T = (I + A)^-1 (columns are independent) and unrolls it whole, so the column
// lives in registers and the block needs no barrier per row. A block barrier
// per row (128 of them) made the earlier one-row-at-a-time form about half of
// this kernel. Each column runs the same sequence as that form did -- sum
// starts at the identity entry, then sum -= A[i][m] * T[m][j] for every m < i,
// zero terms included -- so T is bit-identical. Rows past `valid` keep A's
// entries, which the old form also left unsubstituted.
//
// The apply walks four passes (two sides x two 64-column halves). Each thread
// holds a 4 x 4 output tile; m ascends from 0 and stops at the tile's last row
// (T is lower triangular), the order the old per-element loop summed in. A
// pass's global reads are issued into registers before the previous pass
// computes, and the first pass's reads are in flight across the substitution.
#define DELTA_SOLVE_PAD (DELTA_CHUNK + 1)
// The bound holds the kernel to 128 registers: at 130 an SM fits one block,
// not two.
extern "C" __global__ __launch_bounds__(256, 2)
void qwen_delta_wy_solve(
    const float* convolved, const float* attn, const float* g_cumsum,
    const float* beta_in, const float* kinv_in, float* w_rows, float* u_rows,
    const int rows, const int key_heads, const int value_heads
) {
    const int chunk = blockIdx.x;
    const int head = blockIdx.y;
    const int base = chunk * DELTA_CHUNK;
    const int valid = rows - base < DELTA_CHUNK ? rows - base : DELTA_CHUNK;
    if (valid <= 0) return;
    const int key_head = head % key_heads;
    const int total_key = key_heads * DELTA_DIM;
    const int key_off = key_head * DELTA_DIM;
    const long long stride = (long long)(total_key * 2 + value_heads * DELTA_DIM);
    const int tid = threadIdx.x;

    __shared__ float tri[DELTA_CHUNK * DELTA_SOLVE_PAD];   // A, then each staged right-hand side
    __shared__ float inverse[DELTA_CHUNK * DELTA_SOLVE_PAD];   // T, row-major
    __shared__ float kinv[DELTA_CHUNK];
    __shared__ float betas[DELTA_CHUNK];
    __shared__ float decays[DELTA_CHUNK];

    const long long mat = ((long long)chunk * value_heads + head)
        * (DELTA_CHUNK * DELTA_CHUNK);
    for (int index = tid; index < DELTA_CHUNK * DELTA_CHUNK; index += 256)
        tri[(index / DELTA_CHUNK) * DELTA_SOLVE_PAD + index % DELTA_CHUNK] = attn[mat + index];
    if (tid < DELTA_CHUNK) {
        float k = 0.0f, b = 0.0f, e = 0.0f;
        if (tid < valid) {
            const long long scalar = (long long)(base + tid) * value_heads + head;
            k = kinv_in[scalar];
            b = beta_in[scalar];
            e = expf(g_cumsum[scalar]);
        }
        kinv[tid] = k;
        betas[tid] = b;
        decays[tid] = e;
    }
    __syncthreads();

    // 64 rows x 64 columns per pass, 16 values a thread.
    float staged[16];
    const auto load_pass = [&](const int pass) {
        const int side = pass >> 1, slab_base = (pass & 1) * DELTA_CHUNK;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int index = tid + k * 256;
            const int m = index / DELTA_CHUNK, d = index % DELTA_CHUNK;
            float value = 0.0f;
            if (m < valid) {
                const float* row = convolved + (long long)(base + m) * stride;
                value = side == 0
                    ? row[total_key + key_off + slab_base + d]
                    : row[total_key * 2 + head * DELTA_DIM + slab_base + d];
            }
            staged[k] = value;
        }
    };
    load_pass(0);
    if (tid < DELTA_CHUNK) {
        const int j = tid;
        float column[DELTA_CHUNK];
        #pragma unroll
        for (int i = 0; i < DELTA_CHUNK; ++i) {
            float sum = (i == j) ? 1.0f : 0.0f;
            #pragma unroll
            for (int m = 0; m < i; ++m) sum -= tri[i * DELTA_SOLVE_PAD + m] * column[m];
            column[i] = i < valid ? sum : tri[i * DELTA_SOLVE_PAD + j];
        }
        #pragma unroll
        for (int i = 0; i < DELTA_CHUNK; ++i) inverse[i * DELTA_SOLVE_PAD + j] = column[i];
    }
    __syncthreads();

    //   Wm[i][d] = sum_m T[i][m] * exp(G_m) * beta_m * kn_m[d]
    //   U[i][d]  = sum_m T[i][m] * beta_m * v_m[d]
    const int i0 = (tid >> 4) * 4, d0 = (tid & 15) * 4;
    const int m_end = i0 + 4 < valid ? i0 + 4 : valid;
    for (int pass = 0; pass < 4; ++pass) {
        const int side = pass >> 1, slab_base = (pass & 1) * DELTA_CHUNK;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int index = tid + k * 256;
            const int m = index / DELTA_CHUNK, d = index % DELTA_CHUNK;
            float value = 0.0f;
            if (m < valid)
                value = side == 0 ? staged[k] * kinv[m] * betas[m] * decays[m]
                                  : staged[k] * betas[m];
            tri[m * DELTA_SOLVE_PAD + d] = value;
        }
        __syncthreads();
        if (pass < 3) load_pass(pass + 1);
        float acc[4][4] = {};
        for (int m = 0; m < m_end; ++m) {
            float t[4], s[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) t[r] = inverse[(i0 + r) * DELTA_SOLVE_PAD + m];
            #pragma unroll
            for (int c = 0; c < 4; ++c) s[c] = tri[m * DELTA_SOLVE_PAD + d0 + c];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                if (m <= i0 + r)
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) acc[r][c] += t[r] * s[c];
        }
        float* target = side == 0 ? w_rows : u_rows;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = i0 + r;
            if (i < valid)
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    target[((long long)(base + i) * value_heads + head) * DELTA_DIM
                           + slab_base + d0 + c] = acc[r][c];
        }
        __syncthreads();
    }
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// Pass 3: the only serial part. Walks chunks in order, carrying the state, and
// emits the un-normalized core outputs. The value dimension is independent
// across the whole recurrence, so the grid splits it into tiles and each block
// owns DELTA_TILE value columns of one head's state.
// Grid (value_heads, DELTA_DIM / DELTA_TILE), block DELTA_STATE_THREADS.
#define DELTA_TILE 32

// Every stage issues all of its global reads before its first shared store
// (the t* register arrays): a staging loop that read and stored one value at
// a time made each warp wait on memory once per value, and the recurrence is
// latency-bound. A row past `valid` reads the last valid row instead and
// stores zero. The block size is a compile-time constant so the staging trip
// counts unroll.
//
// Shared memory is kept under a third of an SM (29 KB): at 41 KB only two
// blocks fit, and a Qwen4 layer's 128 blocks ran in two waves on a 46-SM part.
// Every staged operand is laid out [depth][row] at a pitch of
// DELTA_STATE_PITCH floats, a multiple of 4, so a thread's four rows are one
// 16-byte shared load; reading them one float at a time made the pass bound on
// shared-load issue (10 loads per 16 FMAs). The buffers are float4 arrays for
// the alignment that needs, on the host backend too. The Q slab borrows omega's
// space, which is free until the slabs are done. Each output still sums in the
// same order as before (m, then j, ascending), so results are bit-identical.
// The launch bound keeps registers at 85 or fewer, which three blocks need.
#define DELTA_STATE_THREADS 256
#define DELTA_STATE_DEPTH 16
#define DELTA_STATE_PITCH 68

extern "C" __global__ __launch_bounds__(DELTA_STATE_THREADS, 3)
void qwen_delta_state_pass(
    const float* convolved, const float* pmat, const float* g_cumsum,
    const float* qinv_in, const float* kinv_in,
    const float* w_rows, const float* u_rows, float* state, float* core,
    const int rows, const int key_heads, const int value_heads
) {
    const int head = blockIdx.x;
    const int tile = blockIdx.y * DELTA_TILE;
    const int key_head = head % key_heads;
    const int total_key = key_heads * DELTA_DIM;
    const int key_off = key_head * DELTA_DIM;
    const long long stride = (long long)(total_key * 2 + value_heads * DELTA_DIM);
    const int tid = threadIdx.x;
    const int chunks = (rows + DELTA_CHUNK - 1) / DELTA_CHUNK;
    __shared__ float4 carried4[DELTA_DIM * DELTA_TILE / 4];
    __shared__ float4 omega4[DELTA_CHUNK * DELTA_TILE / 4];
    __shared__ float4 scratch4[(DELTA_STATE_DEPTH * DELTA_STATE_PITCH + 2 * DELTA_CHUNK) / 4];
    float* const carried = reinterpret_cast<float*>(carried4);   // [DELTA_DIM][DELTA_TILE]
    float* const omega = reinterpret_cast<float*>(omega4);       // [DELTA_CHUNK][DELTA_TILE]
    float* const scratch = reinterpret_cast<float*>(scratch4);   // [depth][pitch]
    float* const qslab = omega;
    float* const qscale = scratch + DELTA_STATE_DEPTH * DELTA_STATE_PITCH;
    float* const kscale = qscale + DELTA_CHUNK;
    const int col = (tid & 15) * 2;
    const int row4 = (tid >> 4) * 4;
    enum { kStageN = DELTA_STATE_DEPTH * DELTA_CHUNK / DELTA_STATE_THREADS,
           kCarN = DELTA_DIM * DELTA_TILE / DELTA_STATE_THREADS };
    {
        float t[kCarN];
        #pragma unroll
        for (int k = 0; k < kCarN; ++k) {
            const int index = tid + k * DELTA_STATE_THREADS;
            const int m = index / DELTA_TILE, d = index % DELTA_TILE;
            t[k] = state[((long long)head * DELTA_DIM + m) * DELTA_DIM + tile + d];
        }
        #pragma unroll
        for (int k = 0; k < kCarN; ++k) carried[tid + k * DELTA_STATE_THREADS] = t[k];
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int base = chunk * DELTA_CHUNK;
        const int valid = rows - base < DELTA_CHUNK ? rows - base : DELTA_CHUNK;
        const long long mat = ((long long)chunk * value_heads + head)
            * (DELTA_CHUNK * DELTA_CHUNK);
        const float g_last =
            g_cumsum[(long long)(base + valid - 1) * value_heads + head];
        __syncthreads();   // the previous chunk is done with omega, carried and kscale
        if (tid < DELTA_CHUNK) {
            float qs = 0.0f, ks = 0.0f;
            if (tid < valid) {
                const long long scalar = (long long)(base + tid) * value_heads + head;
                const float g = g_cumsum[scalar];
                qs = qinv_in[scalar] * expf(g);
                ks = kinv_in[scalar] * expf(g_last - g);
            }
            qscale[tid] = qs;
            kscale[tid] = ks;
        }
        __syncthreads();
        // omega_acc = W S and core_acc = (q * qscale) S, DELTA_STATE_DEPTH
        // state rows at a time.
        float omega_acc[4][2] = {}, core_acc[4][2] = {};
        for (int slab = 0; slab < DELTA_DIM; slab += DELTA_STATE_DEPTH) {
            float tw[kStageN], tq[kStageN];
            #pragma unroll
            for (int k = 0; k < kStageN; ++k) {
                const int index = tid + k * DELTA_STATE_THREADS;
                const int i = index / DELTA_STATE_DEPTH, m = index % DELTA_STATE_DEPTH;
                const int ic = i < valid ? i : valid - 1;
                tw[k] = w_rows[((long long)(base + ic) * value_heads + head) * DELTA_DIM
                               + slab + m];
                tq[k] = convolved[(long long)(base + ic) * stride + key_off + slab + m];
            }
            #pragma unroll
            for (int k = 0; k < kStageN; ++k) {
                const int index = tid + k * DELTA_STATE_THREADS;
                const int i = index / DELTA_STATE_DEPTH, m = index % DELTA_STATE_DEPTH;
                const bool live = i < valid;
                scratch[m * DELTA_STATE_PITCH + i] = live ? tw[k] : 0.0f;
                qslab[m * DELTA_STATE_PITCH + i] = live ? tq[k] * qscale[i] : 0.0f;
            }
            __syncthreads();
            #pragma unroll 4
            for (int m = 0; m < DELTA_STATE_DEPTH; ++m) {
                const float2 s = *reinterpret_cast<const float2*>(
                    carried + (slab + m) * DELTA_TILE + col);
                const float4 w = *reinterpret_cast<const float4*>(
                    scratch + m * DELTA_STATE_PITCH + row4);
                const float4 q = *reinterpret_cast<const float4*>(
                    qslab + m * DELTA_STATE_PITCH + row4);
                const float w_row[4] = {w.x, w.y, w.z, w.w};
                const float q_row[4] = {q.x, q.y, q.z, q.w};
                const float state_column[2] = {s.x, s.y};
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        omega_acc[r][c] += w_row[r] * state_column[c];
                        core_acc[r][c] += q_row[r] * state_column[c];
                    }
            }
            __syncthreads();
        }
        // omega = U - W S
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = row4 + r;
            const int ic = i < valid ? i : valid - 1;
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const float u = u_rows[((long long)(base + ic) * value_heads + head) * DELTA_DIM
                                       + tile + col + c];
                omega[i * DELTA_TILE + col + c] = i < valid ? u - omega_acc[r][c] : 0.0f;
            }
        }
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(        // core += P omega, P staged [j][i] DELTA_STATE_DEPTH columns at a time.
        for (int js = 0; js < DELTA_CHUNK; js += DELTA_STATE_DEPTH) {
            float tp[kStageN];
            #pragma unroll
            for (int k = 0; k < kStageN; ++k) {
                const int index = tid + k * DELTA_STATE_THREADS;
                tp[k] = pmat[mat + (index / DELTA_STATE_DEPTH) * DELTA_CHUNK
                             + js + index % DELTA_STATE_DEPTH];
            }
            #pragma unroll
            for (int k = 0; k < kStageN; ++k) {
                const int index = tid + k * DELTA_STATE_THREADS;
                scratch[(index % DELTA_STATE_DEPTH) * DELTA_STATE_PITCH
                        + index / DELTA_STATE_DEPTH] = tp[k];
            }
            __syncthreads();
            #pragma unroll 4
            for (int jj = 0; jj < DELTA_STATE_DEPTH; ++jj) {
                const float2 o = *reinterpret_cast<const float2*>(
                    omega + (js + jj) * DELTA_TILE + col);
                const float4 p = *reinterpret_cast<const float4*>(
                    scratch + jj * DELTA_STATE_PITCH + row4);
                const float p_row[4] = {p.x, p.y, p.z, p.w};
                const float omega_column[2] = {o.x, o.y};
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) core_acc[r][c] += p_row[r] * omega_column[c];
            }
            __syncthreads();
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = row4 + r;
            if (i >= valid) continue;
            #pragma unroll
            for (int c = 0; c < 2; ++c)
                core[((long long)(base + i) * value_heads + head) * DELTA_DIM
                     + tile + col + c] = core_acc[r][c];
        }
        // S = exp(G_last) S + Ktilde^T omega, in two 64-row halves; K staged
        // [j][m] DELTA_STATE_DEPTH tokens at a time.
        const float closing = expf(g_last);
        for (int half = 0; half < 2; ++half) {
            const int m_base = half * DELTA_CHUNK;
            float acc[4][2] = {};
            for (int js = 0; js < DELTA_CHUNK; js += DELTA_STATE_DEPTH) {
                float tk[kStageN];
                #pragma unroll
                for (int k = 0; k < kStageN; ++k) {
                    const int index = tid + k * DELTA_STATE_THREADS;
                    const int j = js + index / DELTA_CHUNK, m = index % DELTA_CHUNK;
                    const int jc = j < valid ? j : valid - 1;
                    tk[k] = convolved[(long long)(base + jc) * stride + total_key + key_off
                                      + m_base + m];
                }
                #pragma unroll
                for (int k = 0; k < kStageN; ++k) {
                    const int index = tid + k * DELTA_STATE_THREADS;
                    const int jj = index / DELTA_CHUNK, m = index % DELTA_CHUNK;
                    scratch[jj * DELTA_STATE_PITCH + m] =
                        js + jj < valid ? tk[k] * kscale[js + jj] : 0.0f;
                }
                __syncthreads();
                #pragma unroll 4
                for (int jj = 0; jj < DELTA_STATE_DEPTH; ++jj) {
                    const float2 o = *reinterpret_cast<const float2*>(
                        omega + (js + jj) * DELTA_TILE + col);
                    const float4 kv = *reinterpret_cast<const float4*>(
                        scratch + jj * DELTA_STATE_PITCH + row4);
                    const float k_row[4] = {kv.x, kv.y, kv.z, kv.w};
                    const float omega_column[2] = {o.x, o.y};
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        #pragma unroll
                        for (int c = 0; c < 2; ++c) acc[r][c] += k_row[r] * omega_column[c];
                }
                __syncthreads();
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int m = m_base + row4 + r;
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float& value = carried[m * DELTA_TILE + col + c];
                    value = value * closing + acc[r][c];
                }
            }
        }
    }
    __syncthreads();
    for (int index = tid; index < DELTA_DIM * DELTA_TILE; index += DELTA_STATE_THREADS) {
        const int m = index / DELTA_TILE, d = index % DELTA_TILE;
        state[((long long)head * DELTA_DIM + m) * DELTA_DIM + tile + d] = carried[index];
    }
}

// Pass 4: the per-token epilogue the sequential kernels fold into their inner
// loop -- RMS norm across the head's value dimension, the learned weight, and
// the SiLU gate. Grid (rows, value_heads), block DELTA_DIM.
extern "C" __global__
void qwen_delta_norm_gate(
    const float* core, const float* gates, const float* norm_weights,
    float* output, const int value_heads, const float epsilon,
    const int gate_sigmoid  // see qwen_delta_recurrent
) {
    const int token = blockIdx.x;
    const int head = blockIdx.y;
    const int lane = threadIdx.x;
    const long long offset =
        ((long long)token * value_heads + head) * DELTA_DIM + lane;
    const float value = core[offset];

    __shared__ float sums[4];
    float square = value * value;
    for (int step = 16; step > 0; step >>= 1)
        square += __shfl_down_sync(0xffffffff, square, step);
    if ((lane & 31) == 0) sums[lane >> 5] = square;
    __syncthreads();
    const float total = sums[0] + sums[1] + sums[2] + sums[3];
    const float inverse_rms = rsqrtf(total / (float)DELTA_DIM + epsilon);

    const float gate = gates[offset];
    const float logistic =
        1.0f / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, gate))));
    output[offset] = value * inverse_rms * norm_weights[lane]
        * (gate_sigmoid ? logistic : gate * logistic);
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// f16 weight rows. Bit-level half decode rather than __half loads so the very
// same text runs as the CPU backend's emulated kernel; mirrors qwen_half_value
// in qwen_kquant.h, including the subnormal normalization loop.
static __device__ __forceinline__ float qwen_f16_bits_value(unsigned short bits) {
    const unsigned int sign = ((unsigned int)(bits & 0x8000u)) << 16;
    unsigned int exponent = (bits >> 10) & 0x1fu, fraction = bits & 0x3ffu;
    unsigned int result;
    if (exponent == 0) {
        if (fraction == 0) return __uint_as_float(sign);
        exponent = 1;
        while ((fraction & 0x400u) == 0) { fraction <<= 1; --exponent; }
        result = sign | ((exponent + 112u) << 23) | ((fraction & 0x3ffu) << 13);
    } else if (exponent == 31) {
        result = sign | 0x7f800000u | (fraction << 13);
    } else {
        result = sign | ((exponent + 112u) << 23) | (fraction << 13);
    }
    return __uint_as_float(result);
}

extern "C" __global__
void qwen_f16_matvec_warp(
    const unsigned short* matrix, const float* input, float* output,
    const int input_size, const int output_size
) {
    // Same shape as qwen_f32_matvec_warp: warp per row, eight rows per block.
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= output_size) return;
    const unsigned short* row_matrix =
        matrix + (long long)row * (long long)input_size;
    float partial = 0.0f;
    for (int column = lane; column < input_size; column += 32)
        partial += qwen_f16_bits_value(row_matrix[column]) * input[column];
    for (int offset = 16; offset > 0; offset >>= 1)
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0) output[row] = partial;
}

extern "C" __global__
void qwen_f16_embedding(
    const unsigned char* packed, float* output,
    const int token, const int hidden
) {
    const unsigned short* row =
        (const unsigned short*)packed + (long long)token * (long long)hidden;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < hidden; index += blockDim.x * gridDim.x) {
        output[index] = qwen_f16_bits_value(row[index]);
    }
}

extern "C" __global__
void qwen_f16_embedding_rows(
    const unsigned char* packed, const unsigned int* tokens, float* output,
    const int rows, const int hidden
) {
    const int row = blockIdx.y;
    if (row >= rows) return;
    const unsigned short* source =
        (const unsigned short*)packed + (long long)tokens[row] * (long long)hidden;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < hidden; index += blockDim.x * gridDim.x) {
        output[row * hidden + index] = qwen_f16_bits_value(source[index]);
    }
}

extern "C" __global__
void qwen_f16_matmul_rows(
    const unsigned short* matrix, const float* input, float* output,
    const int input_size, const int output_size, const int rows
) {
    const int output_row = blockIdx.x;
    const int token = blockIdx.y;
    if (output_row >= output_size || token >= rows) return;
    float partial = 0.0f;
    const float* vector = input + token * input_size;
    const unsigned short* weight_row =
        matrix + (long long)output_row * (long long)input_size;
    for (int column = threadIdx.x; column < input_size; column += blockDim.x)
        partial += qwen_f16_bits_value(weight_row[column]) * vector[column];
    partial = block_reduce_sum(partial);
    if (threadIdx.x == 0) output[token * output_size + output_row] = partial;
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// ---- Interleaved M-RoPE (Qwen3-VL / Qwen3.5) --------------------------------
// The same head norm + rotation as qwen_attention_query/key, with three
// positions: rotary pair p takes the temporal, height or width one by p % 3
// while p lies inside three times that section (rope.dimension_sections);
// with no sections, or for a text token where all three coincide, this is
// exactly the plain rotation. Mirrors flyweight::v2::mrope_component.
__device__ __forceinline__ float qwen_mrope_position(
    const int pair, const int position_t, const int position_h, const int position_w,
    const int sections_t, const int sections_h, const int sections_w, const int sections_e
) {
    const int total = sections_t + sections_h + sections_w + sections_e;
    const int sector = total > 0 ? pair % total : pair;
    const int which = sector % 3;
    if (which == 1 && sector < 3 * sections_h) return (float)position_h;
    if (which == 2 && sector < 3 * sections_w) return (float)position_w;
    return (float)position_t;
}

__device__ __forceinline__ void qwen_attention_query_mrope_body(
    const float* projected, const float* norm_weights,
    float* queries, float* gates, const int heads,
    const int head_dim, const int rotary_dim, const int position,
    const float theta, const float epsilon,
    const int position_h, const int position_w,
    const int sections_t, const int sections_h, const int sections_w, const int sections_e
) {
    const int head = blockIdx.x;
    if (head >= heads) return;
    const float* source = projected + head * 2 * head_dim;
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
            const float rotation = qwen_mrope_position(
                pair, position, position_h, position_w,
                sections_t, sections_h, sections_w, sections_e);
            const float angle = rotation
                / powf(theta, 2.0f * (float)pair / (float)rotary_dim);
            value = index < half
                ? value * cosf(angle) - other * sinf(angle)
                : value * cosf(angle) + other * sinf(angle);
        }
        queries[head * head_dim + index] = value;
        gates[head * head_dim + index] = source[head_dim + index];
    }
}
extern "C" __global__
void qwen_attention_query_mrope(
    const float* projected, const float* norm_weights,
    float* queries, float* gates, const int heads,
    const int head_dim, const int rotary_dim, const int position,
    const float theta, const float epsilon,
    const int position_h, const int position_w,
    const int sections_t, const int sections_h, const int sections_w, const int sections_e
) {
    qwen_attention_query_mrope_body(projected, norm_weights, queries, gates, heads, head_dim, rotary_dim, position, theta, epsilon, position_h, position_w, sections_t, sections_h, sections_w, sections_e);
}
// Batched twin for text prompts: blockIdx.y is the token, and its three
// M-RoPE positions all equal `position + row` (what qwen_rope_args returns
// without image spans). Prompts with images keep the per-token launch.
extern "C" __global__
void qwen_attention_query_mrope_rows(
    const float* projected, const float* norm_weights,
    float* queries, float* gates, const int heads,
    const int head_dim, const int rotary_dim, const int position,
    const float theta, const float epsilon,
    const int position_h, const int position_w,
    const int sections_t, const int sections_h, const int sections_w, const int sections_e,
    const int projected_stride, const int query_stride, const int gate_stride
) {
    const int row = blockIdx.y;
    projected += (long long)row * projected_stride;
    queries += (long long)row * query_stride;
    gates += (long long)row * gate_stride;
    qwen_attention_query_mrope_body(projected, norm_weights, queries, gates, heads, head_dim, rotary_dim, position + row, theta, epsilon, position + row, position + row, sections_t, sections_h, sections_w, sections_e);
}

__device__ __forceinline__ void qwen_attention_key_mrope_body(
    const float* projected, const float* norm_weights,
    float* keys, const int heads, const int head_dim,
    const int rotary_dim, const int position,
    const float theta, const float epsilon,
    const int position_h, const int position_w,
    const int sections_t, const int sections_h, const int sections_w, const int sections_e
) {
    const int head = blockIdx.x;
    if (head >= heads) return;
    const float* source = projected + head * head_dim;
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
            const float rotation = qwen_mrope_position(
                pair, position, position_h, position_w,
                sections_t, sections_h, sections_w, sections_e);
            const float angle = rotation
                / powf(theta, 2.0f * (float)pair / (float)rotary_dim);
            value = index < half
                ? value * cosf(angle) - other * sinf(angle)
                : value * cosf(angle) + other * sinf(angle);
        }
        keys[head * head_dim + index] = value;
    }
}
extern "C" __global__
void qwen_attention_key_mrope(
    const float* projected, const float* norm_weights,
    float* keys, const int heads, const int head_dim,
    const int rotary_dim, const int position,
    const float theta, const float epsilon,
    const int position_h, const int position_w,
    const int sections_t, const int sections_h, const int sections_w, const int sections_e
) {
    qwen_attention_key_mrope_body(projected, norm_weights, keys, heads, head_dim, rotary_dim, position, theta, epsilon, position_h, position_w, sections_t, sections_h, sections_w, sections_e);
}
// Batched twin for text prompts: blockIdx.y is the token, and its three
// M-RoPE positions all equal `position + row` (what qwen_rope_args returns
// without image spans). Prompts with images keep the per-token launch.
extern "C" __global__
void qwen_attention_key_mrope_rows(
    const float* projected, const float* norm_weights,
    float* keys, const int heads, const int head_dim,
    const int rotary_dim, const int position,
    const float theta, const float epsilon,
    const int position_h, const int position_w,
    const int sections_t, const int sections_h, const int sections_w, const int sections_e,
    const int projected_stride, const int key_stride
) {
    const int row = blockIdx.y;
    projected += (long long)row * projected_stride;
    keys += (long long)row * key_stride;
    qwen_attention_key_mrope_body(projected, norm_weights, keys, heads, head_dim, rotary_dim, position + row, theta, epsilon, position + row, position + row, sections_t, sections_h, sections_w, sections_e);
}
)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// One element of qwen_attention_query/key_mrope_body for a text row: RMS norm
// over `dim` (at most the block's 256 threads), the learned scale, then the
// rotation of the first rotary_dim elements at `position`.
__device__ __forceinline__ float qwen_head_norm_rope(
    const float* source, const float* norm_weights, const int dim,
    const int rotary_dim, const int position, const float theta, const float epsilon
) {
    const int index = threadIdx.x;
    float square = index < dim ? source[index] * source[index] : 0.0f;
    square = block_reduce_sum(square);
    __shared__ float inverse_rms;
    if (index == 0) inverse_rms = rsqrtf(square / (float)dim + epsilon);
    __syncthreads();
    if (index >= dim) return 0.0f;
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
    return value;
}

// One 256-wide q8_0 cache row from a value a thread: kv_store_q8's bytes.
__device__ __forceinline__ void kv_store_q8_threads(const float value, unsigned char* row) {
    const int lane = threadIdx.x & 31;
    float amax = fabsf(value);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
    const float scale = amax / 127.0f;
    const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
    unsigned char* out = row + (threadIdx.x >> 5) * 34;
    if (lane == 0) *((__half*)out) = __float2half(scale);
    const int code = __float2int_rn(value * inverse);
    ((signed char*)(out + 2))[lane] = (signed char)max(-127, min(127, code));
}

// Everything a sparse-attention layer of a verify pass does between its
// projections and the block scores, in one launch: the row queries' norm and
// rotation with their gates, the K and V rows into the q8_0 cache, the
// indexer queries (in place) and the indexer's block keys and ring. None of
// it reads what another part writes, so each part is its own thread blocks:
// rows * (heads + 2 * kv_heads + index_heads) + 1 of them, 256 threads, for
// text rows of 256-wide heads. The arithmetic is that of
// qwen_attention_query/key_mrope_rows, kv_store_q8_rows, qsa_query_rows,
// qsa_key_store_rows and qsa_ring_rows. The position comes from device memory
// so that a captured launch stays valid from pass to pass.
extern "C" __global__
void qsa_verify_prepare(
    const int* position, const float* projected_query, const float* projected_key,
    const float* projected_value, float* index_queries, const float* raw_keys,
    const float* query_norm, const float* key_norm, const float* index_query_norm,
    const float* index_key_norm, float* queries, float* gates,
    unsigned char* cache_keys, unsigned char* cache_values, float* ring, float* block_keys,
    const int rows, const int heads, const int kv_heads, const int index_heads,
    const int key_len, const int rotary_dim, const int index_rotary, const int capacity,
    const int ratio, const float theta, const float epsilon
) {
    const int base = *position, index = threadIdx.x;
    int part = blockIdx.x;
    if (part < rows * heads) {
        const int row = part / heads;
        const float* source = projected_query + (long long)part * 512;
        const float value = qwen_head_norm_rope(
            source, query_norm, 256, rotary_dim, base + row, theta, epsilon);
        queries[(long long)part * 256 + index] = value;
        gates[(long long)part * 256 + index] = source[256 + index];
        return;
    }
    part -= rows * heads;
    if (part < rows * kv_heads * 2) {
        const int row = part / (2 * kv_heads), side = part % (2 * kv_heads);
        const int head = side % kv_heads;
        const long long at = ((long long)row * kv_heads + head) * 256;
        const long long slot = ((long long)head * capacity + (base + row) % capacity) * 272;
        if (side < kv_heads)
            kv_store_q8_threads(
                qwen_head_norm_rope(projected_key + at, key_norm, 256, rotary_dim,
                                    base + row, theta, epsilon),
                cache_keys + slot);
        else
            kv_store_q8_threads(projected_value[at + index], cache_values + slot);
        return;
    }
    part -= rows * kv_heads * 2;
    if (part < rows * index_heads) {
        float* query = index_queries + (long long)part * key_len;
        const float value = qwen_head_norm_rope(
            query, index_query_norm, key_len, index_rotary, base + part / index_heads,
            theta, epsilon);
        __syncthreads();
        if (index < key_len) query[index] = value;
        return;
    }
    if (part != rows * index_heads) return;
    for (int block = base / ratio; block < (base + rows) / ratio; ++block) {
        qsa_key_store_block(raw_keys, ring, block_keys, index_key_norm, base, block, ratio,
                            key_len, index_rotary, theta, epsilon);
        __syncthreads();
    }
    qsa_ring_store(raw_keys, ring, base, rows, ratio, key_len);
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// ---- Vision tower (Qwen3-VL style SigLIP ViT + 2x2 merger) -----------------
// Activations are f32 [rows][width] row-major throughout; one row per patch
// in window-major order, so the merger's "4 patches -> 1 token" is a plain
// reinterpretation of the same buffer as [rows/4][4*width].

// Per-row LayerNorm with weight and bias (the ViT's norms are not RMS).
extern "C" __global__
void vision_layer_norm_rows(
    const float* input, const float* weights, const float* bias, float* output,
    const int width, const int rows, const float epsilon
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* source = input + (long long)row * width;
    float* target = output + (long long)row * width;
    float sum = 0.0f;
    for (int index = threadIdx.x; index < width; index += blockDim.x) sum += source[index];
    sum = block_reduce_sum(sum);
    __shared__ float mean;
    if (threadIdx.x == 0) mean = sum / (float)width;
    __syncthreads();
    float square = 0.0f;
    for (int index = threadIdx.x; index < width; index += blockDim.x) {
        const float centered = source[index] - mean;
        square += centered * centered;
    }
    square = block_reduce_sum(square);
    __shared__ float inverse_deviation;
    if (threadIdx.x == 0) inverse_deviation = rsqrtf(square / (float)width + epsilon);
    __syncthreads();
    for (int index = threadIdx.x; index < width; index += blockDim.x)
        target[index] = (source[index] - mean) * inverse_deviation * weights[index] + bias[index];
}

// output[M][N] = input[M][K] * matrix[N][K]^T + bias[N]. A 64x64 output tile
// per 256-thread block, 4x4 outputs per thread, K walked in slabs of 16
// through shared memory. `matrix` is bf16 (unsigned short) or f32 by the
// wrapper; `bias` may be null.
template <typename W>
__device__ __forceinline__ float vision_weight_value(W value);
template <>
__device__ __forceinline__ float vision_weight_value<unsigned short>(unsigned short value) {
    return __uint_as_float(((unsigned int)value) << 16);
}
template <>
__device__ __forceinline__ float vision_weight_value<float>(float value) { return value; }

template <typename W>
__device__ __forceinline__ void vision_gemm_impl(
    const W* matrix, const float* bias, const float* input, float* output,
    const int input_size, const int output_size, const int rows
) {
    __shared__ float a_tile[64][17];
    __shared__ float b_tile[64][17];
    const int thread = threadIdx.x;
    const int tx = thread & 15, ty = thread >> 4;
    const int row_base = blockIdx.y * 64, column_base = blockIdx.x * 64;
    float acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < input_size; k0 += 16) {
        for (int load = thread; load < 64 * 16; load += 256) {
            const int r = load >> 4, k = load & 15;
            const int m = row_base + r, n = column_base + r, kk = k0 + k;
            a_tile[r][k] = (m < rows && kk < input_size)
                ? input[(long long)m * input_size + kk] : 0.0f;
            b_tile[r][k] = (n < output_size && kk < input_size)
                ? vision_weight_value<W>(matrix[(long long)n * input_size + kk]) : 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < 16; ++k) {
            float a[4], b[4];
            for (int i = 0; i < 4; ++i) a[i] = a_tile[ty * 4 + i][k];
            for (int j = 0; j < 4; ++j) b[j] = b_tile[tx * 4 + j][k];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i) {
        const int m = row_base + ty * 4 + i;
        if (m >= rows) continue;
        for (int j = 0; j < 4; ++j) {
            const int n = column_base + tx * 4 + j;
            if (n >= output_size) continue;
            output[(long long)m * output_size + n] = acc[i][j] + (bias ? bias[n] : 0.0f);
        }
    }
}

extern "C" __global__
void vision_bf16_gemm_rows(
    const unsigned short* matrix, const float* bias, const float* input, float* output,
    const int input_size, const int output_size, const int rows
) {
    vision_gemm_impl<unsigned short>(matrix, bias, input, output, input_size, output_size, rows);
}

extern "C" __global__
void vision_f32_gemm_rows(
    const float* matrix, const float* bias, const float* input, float* output,
    const int input_size, const int output_size, const int rows
) {
    vision_gemm_impl<float>(matrix, bias, input, output, input_size, output_size, rows);
}

)FLYWEIGHT_CUDA"
R"FLYWEIGHT_CUDA(
// x += y, elementwise.
extern "C" __global__
void vision_add_rows(float* x, const float* y, const int elements) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < elements; index += blockDim.x * gridDim.x)
        x[index] += y[index];
}

// GELU, tanh form (ggml_gelu / gelu_pytorch_tanh), in place.
extern "C" __global__
void vision_gelu_rows(float* x, const int elements) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < elements; index += blockDim.x * gridDim.x) {
        const float v = x[index];
        x[index] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }
}

// 2D rope over the q and k sections of a fused [rows][3*heads*head_dim]
// projection. Pairs (j, j + head_dim/2): the first half of the pairs rotate
// by the patch row, the second half by the patch column, each half with its
// own frequency ramp over head_dim/2 (Qwen2-VL VisionRotaryEmbedding).
extern "C" __global__
void vision_rope_rows(
    float* qkv, const int* rows_y, const int* rows_x,
    const int heads, const int head_dim, const int rows, const float theta
) {
    const int row = blockIdx.x;
    const int section = blockIdx.y;   // 0 = q, 1 = k
    if (row >= rows || section > 1) return;
    const int half = head_dim / 2, quarter = head_dim / 4;
    const int stride = 3 * heads * head_dim;
    float* base = qkv + (long long)row * stride + section * heads * head_dim;
    const float y = (float)rows_y[row], x = (float)rows_x[row];
    for (int index = threadIdx.x; index < heads * half; index += blockDim.x) {
        const int head = index / half, j = index % half;
        float* vector = base + head * head_dim;
        const int frequency = j < quarter ? j : j - quarter;
        const float position = j < quarter ? y : x;
        const float angle = position / powf(theta, 2.0f * (float)frequency / (float)half);
        const float c = cosf(angle), s = sinf(angle);
        const float first = vector[j], second = vector[j + half];
        vector[j] = first * c - second * s;
        vector[j + half] = second * c + first * s;
    }
}

// Full (non-causal) attention over every patch. One block per (head, tile
// of 32 query rows): keys and values stream through shared memory in chunks
// of 24 so each chunk is read once per 32 queries, and every query's softmax
// runs online across the 8 threads that share it (one key in eight each,
// merged with shuffles at the end). head_dim up to 128; blockDim 256.
//
// The chunk is 24, not 64, because the three tiles are static shared memory
// and static shared memory is capped at 48 KB on every architecture: 64-key
// tiles came to 82 KB, which a Blackwell driver happened to accept and an
// Ada driver refused with CUDA_ERROR_INVALID_PTX -- for the whole corpus, so
// no kernel loaded at all on an RTX 4070, vision model or not. 24 keys keep
// the padded tiles at 41 KB. The launch helper passes no dynamic size, so a
// bigger chunk would need that plumbing plus a per-kernel opt-in attribute.
#define FLYWEIGHT_VISION_KEY_CHUNK 24
extern "C" __global__
void vision_attention_rows(
    const float* qkv, float* output,
    const int heads, const int head_dim, const int rows, const float scale
) {
    const int head = blockIdx.y;
    const int tile = blockIdx.x * 32;
    if (head >= heads || tile >= rows) return;
    const int stride = 3 * heads * head_dim;
    const int query_index = threadIdx.x >> 3;      // 0..31 within the tile
    const int lane_in_query = threadIdx.x & 7;     // which eighth of the keys
    const int row = tile + query_index;
    const bool live = row < rows;
    __shared__ float k_tile[FLYWEIGHT_VISION_KEY_CHUNK][129];
    __shared__ float v_tile[FLYWEIGHT_VISION_KEY_CHUNK][129];
    __shared__ float q_tile[32][129];
    if (live)
        for (int d = lane_in_query; d < head_dim; d += 8)
            q_tile[query_index][d] = qkv[(long long)row * stride + head * head_dim + d] * scale;
    __syncthreads();
    float running_max = -3.0e38f, running_sum = 0.0f;
    float acc[128];
    for (int d = 0; d < 128; ++d) acc[d] = 0.0f;
    for (int chunk = 0; chunk < rows; chunk += FLYWEIGHT_VISION_KEY_CHUNK) {
        const int count = min(FLYWEIGHT_VISION_KEY_CHUNK, rows - chunk);
        for (int load = threadIdx.x; load < FLYWEIGHT_VISION_KEY_CHUNK * head_dim; load += blockDim.x) {
            const int key = load / head_dim, d = load % head_dim;
            if (key < count) {
                const long long base = (long long)(chunk + key) * stride + head * head_dim;
                k_tile[key][d] = qkv[base + heads * head_dim + d];
                v_tile[key][d] = qkv[base + 2 * heads * head_dim + d];
            }
        }
        __syncthreads();
        if (live) {
            for (int key = lane_in_query; key < count; key += 8) {
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += q_tile[query_index][d] * k_tile[key][d];
                if (dot > running_max) {
                    const float rescale = expf(running_max - dot);
                    running_sum *= rescale;
#pragma unroll
                    for (int d = 0; d < 128; ++d) acc[d] *= rescale;
                    running_max = dot;
                }
                const float weight = expf(dot - running_max);
                running_sum += weight;
#pragma unroll
                for (int d = 0; d < 128; ++d)
                    if (d < head_dim) acc[d] += weight * v_tile[key][d];
            }
        }
        __syncthreads();
    }
    // Merge the eight partial softmax states of each query (lanes 8i..8i+7
    // of one warp): bring every lane to the shared maximum, then sum.
    float shared_max = running_max;
    for (int offset = 4; offset > 0; offset >>= 1)
        shared_max = fmaxf(shared_max, __shfl_xor_sync(0xffffffff, shared_max, offset));
    const float rescale = expf(running_max - shared_max);
    running_sum *= rescale;
    for (int offset = 4; offset > 0; offset >>= 1)
        running_sum += __shfl_xor_sync(0xffffffff, running_sum, offset);
#pragma unroll
    for (int d = 0; d < 128; ++d) {
        float value = acc[d] * rescale;
        for (int offset = 4; offset > 0; offset >>= 1)
            value += __shfl_xor_sync(0xffffffff, value, offset);
        acc[d] = value;
    }
    if (live) {
#pragma unroll
        for (int d = 0; d < 128; ++d)
            if (d < head_dim && (d & 7) == lane_in_query)
                output[(long long)row * heads * head_dim + head * head_dim + d] = acc[d] / running_sum;
    }
}
)FLYWEIGHT_CUDA";
}
