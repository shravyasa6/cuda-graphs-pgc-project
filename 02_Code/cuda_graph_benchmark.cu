
#include <stdio.h>
#include <cuda_runtime.h>
#include <chrono>
#include <algorithm>
#include <cmath>

#define N 256
#define REPEATS 10
#define WARMUP 20
#define ITERATIONS 1000

#define CUDA_CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        printf("CUDA ERROR: %s\n", cudaGetErrorString(e)); \
        return 1; \
    } \
} while (0)

__global__ void kernel1(int *data) {
    int i = threadIdx.x;
    if (i < N) data[i] += 1;
}

__global__ void kernel2(int *data) {
    int i = threadIdx.x;
    if (i < N) data[i] += 2;
}

__global__ void kernel3(int *data) {
    int i = threadIdx.x;
    if (i < N) data[i] += 3;
}

__global__ void kernel4(int *data) {
    int i = threadIdx.x;
    if (i < N) data[i] += 4;
}

void runNormal(int *data, cudaStream_t stream) {
    kernel1<<<1, N, 0, stream>>>(data);
    kernel2<<<1, N, 0, stream>>>(data);
    kernel3<<<1, N, 0, stream>>>(data);
    kernel4<<<1, N, 0, stream>>>(data);
}

double average(double a[], int n) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += a[i];
    return sum / n;
}

double median(double a[], int n) {
    double temp[REPEATS];
    for (int i = 0; i < n; i++) temp[i] = a[i];

    std::sort(temp, temp + n);

    if (n % 2 == 0)
        return (temp[n/2 - 1] + temp[n/2]) / 2.0;

    return temp[n/2];
}

double stddev(double a[], int n) {
    double avg = average(a, n);
    double sum = 0;

    for (int i = 0; i < n; i++)
        sum += (a[i] - avg) * (a[i] - avg);

    return sqrt(sum / (n - 1));
}

int main() {
    int *d_data;
    cudaStream_t stream;
    cudaEvent_t start, stop;

    double normal[REPEATS], graph[REPEATS];

    cudaGraph_t cudaGraph;
    cudaGraphExec_t graphExec;

    CUDA_CHECK(cudaMalloc(&d_data, N * sizeof(int)));
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Prepare graph
    CUDA_CHECK(cudaMemsetAsync(d_data, 0, N * sizeof(int), stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaStreamBeginCapture(
        stream, cudaStreamCaptureModeGlobal));

    kernel1<<<1, N, 0, stream>>>(d_data);
    kernel2<<<1, N, 0, stream>>>(d_data);
    kernel3<<<1, N, 0, stream>>>(d_data);
    kernel4<<<1, N, 0, stream>>>(d_data);

    CUDA_CHECK(cudaStreamEndCapture(stream, &cudaGraph));
    CUDA_CHECK(cudaGraphInstantiate(&graphExec, cudaGraph, 0));

    // Warm up both methods
    for (int i = 0; i < WARMUP; i++)
        runNormal(d_data, stream);

    for (int i = 0; i < WARMUP; i++)
        CUDA_CHECK(cudaGraphLaunch(graphExec, stream));

    CUDA_CHECK(cudaStreamSynchronize(stream));

    printf("\nSTATISTICAL BENCHMARKING\n");
    printf("Iterations per test: %d\n", ITERATIONS);
    printf("Number of measured runs: %d\n", REPEATS);

    FILE *file = fopen("../04_Results/statistical_results.csv", "w");

    if (!file) {
        printf("Could not create CSV file!\n");
        return 1;
    }

    fprintf(file, "Run,Normal_ms,Graph_ms\n");

    for (int r = 0; r < REPEATS; r++) {

        // Normal CUDA
        CUDA_CHECK(cudaMemsetAsync(
            d_data, 0, N * sizeof(int), stream));

        CUDA_CHECK(cudaStreamSynchronize(stream));

        CUDA_CHECK(cudaEventRecord(start, stream));

        auto t1 = std::chrono::steady_clock::now();

        for (int i = 0; i < ITERATIONS; i++)
            runNormal(d_data, stream);

        auto t2 = std::chrono::steady_clock::now();

        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float gpuTime;
        CUDA_CHECK(cudaEventElapsedTime(&gpuTime, start, stop));

        normal[r] = gpuTime;

        // CUDA Graph
        CUDA_CHECK(cudaMemsetAsync(
            d_data, 0, N * sizeof(int), stream));

        CUDA_CHECK(cudaStreamSynchronize(stream));

        CUDA_CHECK(cudaEventRecord(start, stream));

        auto g1 = std::chrono::steady_clock::now();

        for (int i = 0; i < ITERATIONS; i++)
            CUDA_CHECK(cudaGraphLaunch(graphExec, stream));

        auto g2 = std::chrono::steady_clock::now();

        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));

        CUDA_CHECK(cudaEventElapsedTime(&gpuTime, start, stop));

        graph[r] = gpuTime;

        fprintf(file, "%d,%.6f,%.6f\n",
                r + 1, normal[r], graph[r]);

        printf("Run %d: Normal %.3f ms | Graph %.3f ms\n",
               r + 1, normal[r], graph[r]);
    }

    double avgN = average(normal, REPEATS);
    double avgG = average(graph, REPEATS);

    double medN = median(normal, REPEATS);
    double medG = median(graph, REPEATS);

    double sdN = stddev(normal, REPEATS);
    double sdG = stddev(graph, REPEATS);

    printf("\n--- STATISTICAL SUMMARY ---\n");

    printf("Normal Average: %.3f ms\n", avgN);
    printf("Graph Average: %.3f ms\n", avgG);

    printf("Normal Median: %.3f ms\n", medN);
    printf("Graph Median: %.3f ms\n", medG);

    printf("Normal Std Dev: %.3f ms\n", sdN);
    printf("Graph Std Dev: %.3f ms\n", sdG);

    printf("Average Speedup: %.2fx\n", avgN / avgG);
    printf("Median Speedup: %.2fx\n", medN / medG);

    fprintf(file, "\nStatistic,Normal_ms,Graph_ms\n");
    fprintf(file, "Average,%.6f,%.6f\n", avgN, avgG);
    fprintf(file, "Median,%.6f,%.6f\n", medN, medG);
    fprintf(file, "StdDev,%.6f,%.6f\n", sdN, sdG);

    fclose(file);

    // Correctness check: one graph replay after reset
    CUDA_CHECK(cudaMemsetAsync(
        d_data, 0, N * sizeof(int), stream));

    CUDA_CHECK(cudaGraphLaunch(graphExec, stream));

    int result[N];

    CUDA_CHECK(cudaMemcpyAsync(
        result, d_data, N * sizeof(int),
        cudaMemcpyDeviceToHost, stream));

    CUDA_CHECK(cudaStreamSynchronize(stream));

    printf("\nExpected output: 10\n");
    printf("Actual output: %d\n", result[0]);

    printf("CSV saved successfully!\n");

    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(cudaGraph);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaStreamDestroy(stream);
    cudaFree(d_data);

    return 0;
}
