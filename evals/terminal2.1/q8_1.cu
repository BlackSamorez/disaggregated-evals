// Use the same row quantizer as ggml's CUDA matrix-vector path.
#include "ggml-cuda/quantize.cu"

static_assert(QK8_1 == 32 && sizeof(block_q8_1) == 36);

template<typename T>
static __global__ void restore(const block_q8_1 * blocks, T * out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const auto & b = blocks[i / QK8_1];
        out[i] = __half2float(__low2half(b.ds)) * b.qs[i % QK8_1];
    }
}

template<typename T>
static void run(const T * src, block_q8_1 * packed, T * out, int rows, int cols, cudaStream_t stream) {
    const dim3 grid((cols + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE, rows);
    quantize_q8_1<T><<<grid, CUDA_QUANTIZE_BLOCK_SIZE, 0, stream>>>(
        src, packed, cols, cols, 0, 0, cols, rows, init_fastdiv_values(1));
    restore<<<(rows * cols + 255) / 256, 256, 0, stream>>>(packed, out, rows * cols);
}

extern "C" __attribute__((visibility("default")))
int simulate_q8_1(const void * src, block_q8_1 * packed, void * out, int rows, int cols, bool bf16, cudaStream_t stream) {
    if (bf16) {
        run(static_cast<const nv_bfloat16 *>(src), packed, static_cast<nv_bfloat16 *>(out), rows, cols, stream);
    } else {
        run(static_cast<const float *>(src), packed, static_cast<float *>(out), rows, cols, stream);
    }
    return cudaGetLastError();
}
