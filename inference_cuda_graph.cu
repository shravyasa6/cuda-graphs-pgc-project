
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <cmath>
#include <iomanip>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                  << " at line " << __LINE__ << std::endl; \
        return 1; \
    } \
} while (0)

const int INPUT_SIZE = 256;
const int HIDDEN_SIZE = 256;
const int OUTPUT_SIZE = 64;
const int THREADS = 256;
const int ITERATIONS = 2000;
const int WARMUP = 20;

// First neural-network layer: matrix-vector multiplication + ReLU
__global__ void firstLayer(
    const float* input,
    const float* weights,
    float* hidden)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < HIDDEN_SIZE) {
        float sum = 0.0f;

        for (int col = 0; col < INPUT_SIZE; col++) {
            sum += weights[row * INPUT_SIZE + col] * input[col];
        }

        hidden[row] = fmaxf(sum, 0.0f);
    }
}

// Second neural-network layer: matrix-vector multiplication + ReLU
__global__ void secondLayer(
    const float* hidden,
    const float* weights,
    float* output)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < OUTPUT_SIZE) {
        float sum = 0.0f;

        for (int col = 0; col < HIDDEN_SIZE; col++) {
            sum += weights[row * HIDDEN_SIZE + col] * hidden[col];
        }

        output[row] = fmaxf(sum, 0.0f);
    }
}

int main()
{
    std::cout << std::fixed << std::setprecision(4);

    std::cout << "\nAI INFERENCE-STYLE CUDA GRAPH BENCHMARK\n";
    std::cout << "Input size: " << INPUT_SIZE
              << ", Hidden size: " << HIDDEN_SIZE
              << ", Output size: " << OUTPUT_SIZE << "\n";
    std::cout << "Iterations: " << ITERATIONS << "\n\n";

    // Host memory
    std::vector<float> h_input(INPUT_SIZE);
    std::vector<float> h_weights1(HIDDEN_SIZE * INPUT_SIZE);
    std::vector<float> h_weights2(OUTPUT_SIZE * HIDDEN_SIZE);
    std::vector<float> h_normal(OUTPUT_SIZE);
    std::vector<float> h_graph(OUTPUT_SIZE);

    // Initialize deterministic input and weights
    for (int i = 0; i < INPUT_SIZE; i++)
        h_input[i] = 0.01f * (i % 10 + 1);

    for (int i = 0; i < HIDDEN_SIZE * INPUT_SIZE; i++)
        h_weights1[i] = 0.001f * ((i % 7) - 3);

    for (int i = 0; i < OUTPUT_SIZE * HIDDEN_SIZE; i++)
        h_weights2[i] = 0.001f * ((i % 5) - 2);

    // Device memory
    float *d_input, *d_weights1, *d_weights2;
    float *d_hidden, *d_output;

    CUDA_CHECK(cudaMalloc(&d_input, INPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_weights1,
        HIDDEN_SIZE * INPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_weights2,
        OUTPUT_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hidden, HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, OUTPUT_SIZE * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(),
        INPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weights1, h_weights1.data(),
        HIDDEN_SIZE * INPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weights2, h_weights2.data(),
        OUTPUT_SIZE * HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t stream;
    cudaEvent_t start, stop;

    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Capture the two-layer inference pipeline
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;

    auto captureStart = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));

    firstLayer<<<1, THREADS, 0, stream>>>(
        d_input, d_weights1, d_hidden);

    secondLayer<<<1, THREADS, 0, stream>>>(
        d_hidden, d_weights2, d_output);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));

    auto captureEnd = std::chrono::high_resolution_clock::now();

    double captureMs =
        std::chrono::duration<double, std::milli>(
            captureEnd - captureStart).count();

    auto instantiateStart = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaGraphInstantiate(&graphExec, graph, 0));

    auto instantiateEnd = std::chrono::high_resolution_clock::now();

    double instantiateMs =
        std::chrono::duration<double, std::milli>(
            instantiateEnd - instantiateStart).count();

    // Warm-up both execution methods
    for (int i = 0; i < WARMUP; i++) {
        firstLayer<<<1, THREADS, 0, stream>>>(
            d_input, d_weights1, d_hidden);
        secondLayer<<<1, THREADS, 0, stream>>>(
            d_hidden, d_weights2, d_output);
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int i = 0; i < WARMUP; i++)
        CUDA_CHECK(cudaGraphLaunch(graphExec, stream));

    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Benchmark normal CUDA launches
    CUDA_CHECK(cudaEventRecord(start, stream));

    auto normalStart = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < ITERATIONS; i++) {
        firstLayer<<<1, THREADS, 0, stream>>>(
            d_input, d_weights1, d_hidden);

        secondLayer<<<1, THREADS, 0, stream>>>(
            d_hidden, d_weights2, d_output);
    }

    auto normalEnd = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float normalStreamMs;
    CUDA_CHECK(cudaEventElapsedTime(
        &normalStreamMs, start, stop));

    double normalCpuMs =
        std::chrono::duration<double, std::milli>(
            normalEnd - normalStart).count();

    CUDA_CHECK(cudaMemcpy(h_normal.data(), d_output,
        OUTPUT_SIZE * sizeof(float), cudaMemcpyDeviceToHost));

    // Benchmark CUDA Graph replay
    CUDA_CHECK(cudaEventRecord(start, stream));

    auto graphStart = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < ITERATIONS; i++)
        CUDA_CHECK(cudaGraphLaunch(graphExec, stream));

    auto graphEnd = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float graphStreamMs;
    CUDA_CHECK(cudaEventElapsedTime(
        &graphStreamMs, start, stop));

    double graphCpuMs =
        std::chrono::duration<double, std::milli>(
            graphEnd - graphStart).count();

    CUDA_CHECK(cudaMemcpy(h_graph.data(), d_output,
        OUTPUT_SIZE * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify output correctness
    float maxDifference = 0.0f;

    for (int i = 0; i < OUTPUT_SIZE; i++) {
        float difference = fabsf(h_normal[i] - h_graph[i]);
        if (difference > maxDifference)
            maxDifference = difference;
    }

    double streamSpeedup = normalStreamMs / graphStreamMs;
    double cpuSpeedup = normalCpuMs / graphCpuMs;

    std::cout << "--- RESULTS ---\n";
    std::cout << "Normal CUDA stream elapsed: "
              << normalStreamMs << " ms\n";
    std::cout << "CUDA Graph stream elapsed: "
              << graphStreamMs << " ms\n";
    std::cout << "Normal CUDA CPU submission: "
              << normalCpuMs << " ms\n";
    std::cout << "CUDA Graph CPU submission: "
              << graphCpuMs << " ms\n";
    std::cout << "Graph capture time: "
              << captureMs << " ms\n";
    std::cout << "Graph instantiate time: "
              << instantiateMs << " ms\n";
    std::cout << "Stream elapsed speedup: "
              << streamSpeedup << "x\n";
    std::cout << "CPU submission speedup: "
              << cpuSpeedup << "x\n";
    std::cout << "Maximum output difference: "
              << maxDifference << "\n";

    if (maxDifference < 0.0001f)
        std::cout << "CORRECTNESS: PASSED\n";
    else
        std::cout << "CORRECTNESS: FAILED\n";

    // Save measured results
    std::ofstream file("../04_Results/inference_results.csv");

    if (file.is_open()) {
        file << "Metric,Value\n";
        file << "Iterations," << ITERATIONS << "\n";
        file << "Normal_Stream_ms," << normalStreamMs << "\n";
        file << "Graph_Stream_ms," << graphStreamMs << "\n";
        file << "Normal_CPU_Submission_ms," << normalCpuMs << "\n";
        file << "Graph_CPU_Submission_ms," << graphCpuMs << "\n";
        file << "Capture_ms," << captureMs << "\n";
        file << "Instantiate_ms," << instantiateMs << "\n";
        file << "Stream_Speedup," << streamSpeedup << "\n";
        file << "CPU_Speedup," << cpuSpeedup << "\n";
        file << "Max_Output_Difference," << maxDifference << "\n";
        file.close();
        std::cout << "\nCSV saved: ../04_Results/inference_results.csv\n";
    } else {
        std::cout << "\nCould not save CSV file.\n";
    }

    // Cleanup
    CUDA_CHECK(cudaGraphExecDestroy(graphExec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaStreamDestroy(stream));

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_weights1));
    CUDA_CHECK(cudaFree(d_weights2));
    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_output));

    return 0;
}
