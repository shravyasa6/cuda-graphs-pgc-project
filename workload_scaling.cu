
#include <stdio.h>
#include <cuda_runtime.h>
#include <chrono>

#define N 256
#define WARMUP 20

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t error = (call);                               \
    if (error != cudaSuccess) {                               \
        printf("CUDA Error: %s\n",                            \
               cudaGetErrorString(error));                    \
        return 1;                                             \
    }                                                         \
} while (0)

// Four small GPU kernels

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

// Normal CUDA execution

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
    int result[N];

    cudaStream_t stream;
    cudaEvent_t start, stop;

    int workloads[] = {
        100, 500, 1000, 5000, 10000
    };

    int count = sizeof(workloads) / sizeof(workloads[0]);

    // Open CSV output file
    FILE *file = fopen(
        "../04_Results/workload_scaling.csv", "w");

    if (file == NULL)
    {
        printf("Could not create CSV file!\n");
        printf("Check whether 04_Results folder exists.\n");
        return 1;
    }

    fprintf(file,
        "Iterations,"
        "Normal_CPU_ms,"
        "Graph_CPU_ms,"
        "Normal_Stream_ms,"
        "Graph_Stream_ms,"
        "Capture_ms,"
        "Instantiation_ms,"
        "CPU_Speedup,"
        "Stream_Speedup,"
        "Correctness\n");

    CUDA_CHECK(cudaMalloc(
        &d_data, N * sizeof(int)));

    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    printf("\n====================================\n");
    printf(" CUDA GRAPH WORKLOAD SCALING TEST\n");
    printf("====================================\n");

    printf("GPU workload size: %d elements\n", N);
    printf("Kernels per iteration: 4\n");

    for (int w = 0; w < count; w++)
    {
        int iterations = workloads[w];

        printf("\n------------------------------------\n");
        printf("WORKLOAD: %d ITERATIONS\n", iterations);
        printf("------------------------------------\n");

        float normalGPU = 0;
        float graphGPU = 0;

        double normalCPU = 0;
        double graphCPU = 0;

        double captureTime = 0;
        double instantiateTime = 0;

        // --------------------------------
        // METHOD 1: NORMAL CUDA
        // --------------------------------

        CUDA_CHECK(cudaMemsetAsync(
            d_data, 0, N * sizeof(int), stream));

        for (int i = 0; i < WARMUP; i++)
            runNormal(d_data, stream);

        CUDA_CHECK(cudaStreamSynchronize(stream));

        CUDA_CHECK(cudaMemsetAsync(
            d_data, 0, N * sizeof(int), stream));

        CUDA_CHECK(cudaStreamSynchronize(stream));

        CUDA_CHECK(cudaEventRecord(start, stream));

        auto cpuStart = std::chrono::steady_clock::now();

        for (int i = 0; i < iterations; i++)
            runNormal(d_data, stream);

        auto cpuEnd = std::chrono::steady_clock::now();

        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));

        CUDA_CHECK(cudaEventElapsedTime(
            &normalGPU, start, stop));

        normalCPU =
            std::chrono::duration<double, std::milli>(
                cpuEnd - cpuStart).count();

        // --------------------------------
        // METHOD 2: CUDA GRAPH
        // --------------------------------

        CUDA_CHECK(cudaMemsetAsync(
            d_data, 0, N * sizeof(int), stream));

        CUDA_CHECK(cudaStreamSynchronize(stream));

        cudaGraph_t graph;
        cudaGraphExec_t graphExec;

        // Capture graph
        auto captureStart =
            std::chrono::steady_clock::now();

        CUDA_CHECK(cudaStreamBeginCapture(
            stream, cudaStreamCaptureModeGlobal));

        kernel1<<<1, N, 0, stream>>>(d_data);
        kernel2<<<1, N, 0, stream>>>(d_data);
        kernel3<<<1, N, 0, stream>>>(d_data);
        kernel4<<<1, N, 0, stream>>>(d_data);

        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));

        auto captureEnd =
            std::chrono::steady_clock::now();

        captureTime =
            std::chrono::duration<double, std::milli>(
                captureEnd - captureStart).count();

        // Instantiate graph
        auto instantiateStart =
            std::chrono::steady_clock::now();

        CUDA_CHECK(cudaGraphInstantiate(
            &graphExec, graph, 0));

        auto instantiateEnd =
            std::chrono::steady_clock::now();

        instantiateTime =
            std::chrono::duration<double, std::milli>(
                instantiateEnd - instantiateStart).count();

        // Warm up graph
        for (int i = 0; i < WARMUP; i++)
            CUDA_CHECK(cudaGraphLaunch(graphExec, stream));

        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Reset data
        CUDA_CHECK(cudaMemsetAsync(
            d_data, 0, N * sizeof(int), stream));

        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Measure graph replay
        CUDA_CHECK(cudaEventRecord(start, stream));

        cpuStart = std::chrono::steady_clock::now();

        for (int i = 0; i < iterations; i++)
            CUDA_CHECK(cudaGraphLaunch(graphExec, stream));

        cpuEnd = std::chrono::steady_clock::now();

        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));

        CUDA_CHECK(cudaEventElapsedTime(
            &graphGPU, start, stop));

        graphCPU =
            std::chrono::duration<double, std::milli>(
                cpuEnd - cpuStart).count();

        // --------------------------------
        // CORRECTNESS CHECK
        // --------------------------------

        CUDA_CHECK(cudaMemcpy(
            result, d_data, N * sizeof(int),
            cudaMemcpyDeviceToHost));

        int expected = iterations * 10;

        bool correct = (result[0] == expected);

        // --------------------------------
        // DISPLAY RESULTS
        // --------------------------------

        double cpuSpeedup =
            normalCPU / graphCPU;

        double streamSpeedup =
            normalGPU / graphGPU;

        printf("Normal CPU time: %.3f ms\n", normalCPU);
        printf("Graph CPU time: %.3f ms\n", graphCPU);

        printf("Normal stream time: %.3f ms\n", normalGPU);
        printf("Graph stream time: %.3f ms\n", graphGPU);

        printf("Capture time: %.3f ms\n", captureTime);
        printf("Instantiation time: %.3f ms\n",
               instantiateTime);

        printf("CPU speedup: %.2fx\n", cpuSpeedup);
        printf("Stream speedup: %.2fx\n", streamSpeedup);

        printf("Expected: %d | Actual: %d\n",
               expected, result[0]);

        printf("Correctness: %s\n",
               correct ? "PASSED" : "FAILED");

        // Save results to CSV
        fprintf(file,
            "%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%s\n",
            iterations,
            normalCPU,
            graphCPU,
            normalGPU,
            graphGPU,
            captureTime,
            instantiateTime,
            cpuSpeedup,
            streamSpeedup,
            correct ? "PASSED" : "FAILED");

        // Clean up this workload's graph
        CUDA_CHECK(cudaGraphExecDestroy(graphExec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    fclose(file);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_data));

    printf("\n====================================\n");
    printf("ALL WORKLOADS COMPLETED!\n");
    printf("Results saved to:\n");
    printf("04_Results/workload_scaling.csv\n");
    printf("====================================\n");

    return 0;
}
