
#include <stdio.h>
#include <cuda_runtime.h>
#include <chrono>

#define N 256
#define ITERATIONS 5000

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t error = (call);                               \
    if (error != cudaSuccess) {                               \
        printf("CUDA Error: %s\n",                            \
               cudaGetErrorString(error));                    \
        return 1;                                             \
    }                                                         \
} while (0)

// Four small GPU operations
__global__ void kernel1(int *data)
{
    int i = threadIdx.x;
    if (i < N) data[i] += 1;
}

__global__ void kernel2(int *data)
{
    int i = threadIdx.x;
    if (i < N) data[i] += 2;
}

__global__ void kernel3(int *data)
{
    int i = threadIdx.x;
    if (i < N) data[i] += 3;
}

__global__ void kernel4(int *data)
{
    int i = threadIdx.x;
    if (i < N) data[i] += 4;
}

// Execute four operations using normal CUDA launches
void runNormal(int *data, cudaStream_t stream)
{
    kernel1<<<1, N, 0, stream>>>(data);
    kernel2<<<1, N, 0, stream>>>(data);
    kernel3<<<1, N, 0, stream>>>(data);
    kernel4<<<1, N, 0, stream>>>(data);
}

int main()
{
    int *d_data;
    cudaStream_t stream;

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaMalloc(&d_data, N * sizeof(int)));
    CUDA_CHECK(cudaStreamCreate(&stream));

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Initialize GPU data
    CUDA_CHECK(cudaMemset(d_data, 0, N * sizeof(int)));

    // Warm up normal CUDA execution
    for (int i = 0; i < 100; i++)
        runNormal(d_data, stream);

    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemset(d_data, 0, N * sizeof(int)));

    // ----------------------------------
    // METHOD 1: NORMAL CUDA EXECUTION
    // ----------------------------------

    printf("\n--- NORMAL CUDA EXECUTION ---\n");

    CUDA_CHECK(cudaEventRecord(start, stream));

    auto cpuStart = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < ITERATIONS; i++)
        runNormal(d_data, stream);

    auto cpuEnd = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float normalGPUTime;

    CUDA_CHECK(cudaEventElapsedTime(
        &normalGPUTime, start, stop));

    double normalCPUTime =
        std::chrono::duration<double, std::milli>(
            cpuEnd - cpuStart).count();

    printf("CPU submission time: %.3f ms\n", normalCPUTime);
    printf("GPU stream elapsed time: %.3f ms\n", normalGPUTime);

    // ----------------------------------
    // METHOD 2: CUDA GRAPH EXECUTION
    // ----------------------------------

    printf("\n--- CUDA GRAPH EXECUTION ---\n");

    // Reset data
    CUDA_CHECK(cudaMemset(d_data, 0, N * sizeof(int)));

    cudaGraph_t graph;
    cudaGraphExec_t graphExec;

    // Capture four GPU operations
    CUDA_CHECK(cudaStreamBeginCapture(
        stream, cudaStreamCaptureModeGlobal));

    kernel1<<<1, N, 0, stream>>>(d_data);
    kernel2<<<1, N, 0, stream>>>(d_data);
    kernel3<<<1, N, 0, stream>>>(d_data);
    kernel4<<<1, N, 0, stream>>>(d_data);

    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));

    // Instantiate executable graph
    CUDA_CHECK(cudaGraphInstantiate(
        &graphExec, graph, 0));

    // Warm up graph replay
    for (int i = 0; i < 100; i++)
        CUDA_CHECK(cudaGraphLaunch(graphExec, stream));

    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Reset data for fair comparison
    CUDA_CHECK(cudaMemset(d_data, 0, N * sizeof(int)));

    CUDA_CHECK(cudaEventRecord(start, stream));

    cpuStart = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < ITERATIONS; i++)
        CUDA_CHECK(cudaGraphLaunch(graphExec, stream));

    cpuEnd = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float graphGPUTime;

    CUDA_CHECK(cudaEventElapsedTime(
        &graphGPUTime, start, stop));

    double graphCPUTime =
        std::chrono::duration<double, std::milli>(
            cpuEnd - cpuStart).count();

    printf("CPU submission time: %.3f ms\n", graphCPUTime);
    printf("GPU stream elapsed time: %.3f ms\n", graphGPUTime);

    // ----------------------------------
    // PERFORMANCE COMPARISON
    // ----------------------------------

    printf("\n--- PERFORMANCE COMPARISON ---\n");

    printf("Normal CPU submission: %.3f ms\n", normalCPUTime);
    printf("Graph CPU submission:  %.3f ms\n", graphCPUTime);

    printf("Normal GPU elapsed: %.3f ms\n", normalGPUTime);
    printf("Graph GPU elapsed:  %.3f ms\n", graphGPUTime);

    printf("CPU submission speedup: %.2fx\n",
           normalCPUTime / graphCPUTime);

    printf("GPU elapsed speedup: %.2fx\n",
           normalGPUTime / graphGPUTime);

    // Verify final output
    int result[N];

    CUDA_CHECK(cudaMemcpy(
        result, d_data, N * sizeof(int),
        cudaMemcpyDeviceToHost));

    printf("\n--- CORRECTNESS CHECK ---\n");

    printf("Expected value: %d\n", ITERATIONS * 10);
    printf("Actual value:   %d\n", result[0]);

    if (result[0] == ITERATIONS * 10)
        printf("OUTPUT VERIFIED SUCCESSFULLY!\n");
    else
        printf("OUTPUT VERIFICATION FAILED!\n");

    // Cleanup
    CUDA_CHECK(cudaGraphExecDestroy(graphExec));
    CUDA_CHECK(cudaGraphDestroy(graph));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_data));

    return 0;
}
