
#include <stdio.h>
#include <cuda_runtime.h>

__global__ void helloGPU()
{
    printf("Hello from NVIDIA GPU!\\n");
}

int main()
{
    printf("Hello from CPU!\\n");

    helloGPU<<<1, 1>>>();

    cudaError_t error = cudaGetLastError();

    if (error != cudaSuccess)
    {
        printf("Kernel launch error: %s\\n",
               cudaGetErrorString(error));
        return 1;
    }

    error = cudaDeviceSynchronize();

    if (error != cudaSuccess)
    {
        printf("GPU execution error: %s\\n",
               cudaGetErrorString(error));
        return 1;
    }

    printf("CUDA program completed successfully!\\n");

    return 0;
}
