
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// Check CUDA errors
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error: %s\n", cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

// CUDA Kernel: Naive Matrix Multiplication
__global__ void matmul_naive(
    float* C,
    const float* A,
    const float* B,
    int M, int N, int K
) {
    // Calculate global row and column
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Boundary check
    if (row < M && col < N) {
        float sum = 0.0f;

        // Calculate dot product
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }

        // Store result
        C[row * N + col] = sum;
    }
}

int main() {

    // Matrix dimensions
    int M = 4;
    int K = 3;
    int N = 2;

    // A: M x K
    // B: K x N
    // C: M x N

    size_t sizeA = M * K * sizeof(float);
    size_t sizeB = K * N * sizeof(float);
    size_t sizeC = M * N * sizeof(float);

    // Allocate host memory
    float* h_A = (float*)malloc(sizeA);
    float* h_B = (float*)malloc(sizeB);
    float* h_C = (float*)malloc(sizeC);

    // Initialize matrix A
    float A[] = {
        1, 2, 3,
        4, 5, 6,
        7, 8, 9,
        10, 11, 12
    };

    // Initialize matrix B
    float B[] = {
        1, 2,
        3, 4,
        5, 6
    };

    for (int i = 0; i < M * K; i++)
        h_A[i] = A[i];

    for (int i = 0; i < K * N; i++)
        h_B[i] = B[i];

    // Allocate device memory
    float *d_A, *d_B, *d_C;

    CUDA_CHECK(cudaMalloc((void**)&d_A, sizeA));
    CUDA_CHECK(cudaMalloc((void**)&d_B, sizeB));
    CUDA_CHECK(cudaMalloc((void**)&d_C, sizeC));

    // Copy input matrices from CPU to GPU
    CUDA_CHECK(cudaMemcpy(
        d_A, h_A, sizeA, cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_B, h_B, sizeB, cudaMemcpyHostToDevice
    ));

    // Configure thread blocks
    dim3 threadsPerBlock(16, 16);

    // Configure grid dimensions
    dim3 numBlocks(
        (N + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (M + threadsPerBlock.y - 1) / threadsPerBlock.y
    );

    // Launch CUDA kernel
    matmul_naive<<<numBlocks, threadsPerBlock>>>(
        d_C, d_A, d_B, M, N, K
    );

    // Check kernel launch and execution errors
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy result from GPU to CPU
    CUDA_CHECK(cudaMemcpy(
        h_C, d_C, sizeC, cudaMemcpyDeviceToHost
    ));

    // Print result
    printf("Matrix C = A * B:\n");

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            printf("%.1f ", h_C[i * N + j]);
        }
        printf("\n");
    }

    // Free GPU memory
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    // Free CPU memory
    free(h_A);
    free(h_B);
    free(h_C);

    return 0;
}
