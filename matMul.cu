
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define TILE_SIZE 16

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error: %s\n", cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

// Tiled Matrix Multiplication Kernel
__global__ void matmul_tiled(
    float* C,
    const float* A,
    const float* B,
    int M, int N, int K
) {
    __shared__ float a_tile[TILE_SIZE][TILE_SIZE];
    __shared__ float b_tile[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;

    float sum = 0.0f;

    int numTiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int phase = 0; phase < numTiles; phase++) {

        int a_col = phase * TILE_SIZE + tx;
        int b_row = phase * TILE_SIZE + ty;

        // Load A tile
        if (row < M && a_col < K)
            a_tile[ty][tx] = A[row * K + a_col];
        else
            a_tile[ty][tx] = 0.0f;

        // Load B tile
        if (b_row < K && col < N)
            b_tile[ty][tx] = B[b_row * N + col];
        else
            b_tile[ty][tx] = 0.0f;

        __syncthreads();

        // Compute using shared memory
        for (int i = 0; i < TILE_SIZE; i++) {
            sum += a_tile[ty][i] * b_tile[i][tx];
        }

        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = sum;
}

// CPU matrix multiplication for verification
void matmul_cpu(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K
) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {

            float sum = 0.0f;

            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
}

int main() {

    // Matrix dimensions
    int M = 512;
    int K = 512;
    int N = 512;

    size_t sizeA = (size_t)M * K * sizeof(float);
    size_t sizeB = (size_t)K * N * sizeof(float);
    size_t sizeC = (size_t)M * N * sizeof(float);

    // Allocate host memory
    float* h_A = (float*)malloc(sizeA);
    float* h_B = (float*)malloc(sizeB);
    float* h_C = (float*)malloc(sizeC);
    float* h_C_cpu = (float*)malloc(sizeC);

    if (!h_A || !h_B || !h_C || !h_C_cpu) {
        fprintf(stderr, "Host allocation failed\n");
        return EXIT_FAILURE;
    }

    // Initialize matrices
    for (int i = 0; i < M * K; i++)
        h_A[i] = 1.0f;

    for (int i = 0; i < K * N; i++)
        h_B[i] = 2.0f;

    // Allocate device memory
    float *d_A, *d_B, *d_C;

    CUDA_CHECK(cudaMalloc(&d_A, sizeA));
    CUDA_CHECK(cudaMalloc(&d_B, sizeB));
    CUDA_CHECK(cudaMalloc(&d_C, sizeC));

    // Copy matrices to GPU
    CUDA_CHECK(cudaMemcpy(
        d_A, h_A, sizeA, cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_B, h_B, sizeB, cudaMemcpyHostToDevice
    ));

    // Configure kernel
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);

    dim3 numBlocks(
        (N + TILE_SIZE - 1) / TILE_SIZE,
        (M + TILE_SIZE - 1) / TILE_SIZE
    );

    printf("Matrix A: %d x %d\n", M, K);
    printf("Matrix B: %d x %d\n", K, N);
    printf("Matrix C: %d x %d\n", M, N);

    printf("Tile size: %d x %d\n", TILE_SIZE, TILE_SIZE);
    printf("Blocks: %d x %d = %d\n",
           numBlocks.x, numBlocks.y,
           numBlocks.x * numBlocks.y);

    // Launch kernel
    matmul_tiled<<<numBlocks, threadsPerBlock>>>(
        d_C, d_A, d_B, M, N, K
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy result back
    CUDA_CHECK(cudaMemcpy(
        h_C, d_C, sizeC, cudaMemcpyDeviceToHost
    ));

    // Verify using CPU
    printf("\nVerifying result on CPU...\n");

    matmul_cpu(h_A, h_B, h_C_cpu, M, N, K);

    int correct = 1;

    for (int i = 0; i < M * N; i++) {
        if (fabsf(h_C[i] - h_C_cpu[i]) > 1e-3f) {
            correct = 0;
            break;
        }
    }

    printf("Verification: %s\n",
           correct ? "PASSED" : "FAILED");

    // Print a small portion of output
    printf("\nFirst 5x5 elements of C:\n");

    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            printf("%.1f ", h_C[i * N + j]);
        }
        printf("\n");
    }

    // Cleanup
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    free(h_A);
    free(h_B);
    free(h_C);
    free(h_C_cpu);

    return 0;
}
