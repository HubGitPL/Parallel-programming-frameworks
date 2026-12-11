/*
CUDA - the program which calculates the avg value over integer numbers within array N with shared memory
*/
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <time.h>

__host__ void errorexit(const char *s)
{
    printf("\n%s", s);
    exit(EXIT_FAILURE);
}

__global__ void computeAvarageSharedMemory(int *data, int *globalHistogram, int N, int A, int B)
{
    extern __shared__ unsigned long long blockSum;

    int threadId = threadIdx.x;
    if (threadId < (B - A + 1))
    {
        sharedHistogram[threadId] = 0;
    }
    __syncthreads();

    int globalId = blockIdx.x * blockDim.x + threadId;

    if (globalId < N)
    {
        atomicAdd(&sharedHistogram[data[globalId]], 1);
    }
    __syncthreads();

    if (threadId < (B - A + 1))
    {
        atomicAdd(&globalHistogram[threadId], sharedHistogram[threadId]);
    }
}

void generateRandomNumbers(int *arr, int N, int A, int B)
{

    srand(time(NULL));

    for (int i = 0; i < N; i++)
    {
        arr[i] = A + rand() % (B - A + 1);
    }
}

int main(int argc, char **argv)
{

    int threadsinblock = 1024;
    int blocksingrid;

    int N;
    int A = 0;
    int B = 100;
    unsigned long long host_sum = 0;

    cudaEvent_t start, stop;
    float milliseconds = 0;

    printf("Enter number of elements: \n");
    scanf("%d", &N);

    int *randomNumbers = (int *)malloc(N * sizeof(int));
    if (randomNumbers == NULL)
    {
        printf("Memory allocation failed.\n");
        return 1;
    }

    generateRandomNumbersInRange(randomNumbers, N, A, B);

    blocksingrid = ceil((double)N / threadsinblock);

    printf("The kernel will run with: %d blocks\n", blocksingrid);

    int *randomNumbersDevice;
    unsigned long long *device_sum;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    cudaMalloc((void **)&randomNumbersDevice, N * sizeof(int));
    cudaMalloc((void **)&device_sum, sizeof(unsigned long long));

    cudaMemcpy(randomNumbersDevice, randomNumbers, N * sizeof(int), cudaMemcpyHostToDevice);

    cudaMemset(device_sum, 0, sizeof(unsigned long long));

    unsigned long long sharedMemorySize = sizeof(unsigned long long);

    computeAvarage<<<blocksingrid, threadsinblock, sharedMemorySize>>>(randomNumbersDevice, device_sum, N);

    cudaMemcpy(&host_sum, device_sum, sizeof(unsigned long long), cudaMemcpyDeviceToHost);

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);

    float avg = (float)host_sum / (float)N;
    unsigned long long cpu_sum = 0;
    for (int i = 0; i < N; i++)
    {
        cpu_sum += randomNumbers[i];
    }

    printf("Benchmark:\n");
    printf("CPU Sum: %llu\n", cpu_sum);
    printf("Average = Sum/N -> Avarage value = %.2f\n", avg);
    printf("Sum: %llu\n", host_sum);
    printf("N: %d\n", N);
    printf("Kernel execution time: %.3f ms\n", milliseconds);

    free(randomNumbers);
    cudaFree(randomNumbersDevice);
    cudaFree(device_sum);

    return 0;
}