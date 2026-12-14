/*
CUDA - generation of array of N elements and calculates histogram - no streams
*/
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <time.h>
#include <math.h>

#define DEBUG 0
__host__ void errorexit(const char *s)
{
	printf("\n%s\n", s);
	exit(EXIT_FAILURE);
}

__host__ void generate(int *arr, int N, int A, int B)
{
	srand(time(NULL));
	for (int i = 0; i < N; i++)
	{
		arr[i] = A + rand() % (B - A + 1);
	}
}

__global__ void calculation(int *data, int *histogram, int N)
{
	int my_index = blockIdx.x * blockDim.x + threadIdx.x;
	if (my_index < N)
	{
		atomicAdd(&histogram[data[my_index]], 1);
	}
}

int main(int argc, char **argv)
{
	int N = 10000000;
	int A = 0;
	int B = 100;
	cudaEvent_t start, stop;
	float milliseconds = 0;

	if (argc >= 2)
		N = atoi(argv[1]);
	if (argc >= 3)
		B = atoi(argv[2]);

	int *hArr = (int *)malloc(N * sizeof(int));
	if (hArr == NULL)
		errorexit("Memory allocation failed.");

	generate(hArr, N, A, B);

	if (DEBUG)
	{
		for (int i = 0; i < N; i++)
			printf("%d ", hArr[i]);
		printf("\n");
	}

	int *hHistogram = (int *)malloc((B - A + 1) * sizeof(int));
	if (hHistogram == NULL)
	{
		printf("Memory allocation failed.\n");
		return 1;
	}

	for (int i = 0; i < B - A + 1; i++)
	{
		hHistogram[i] = 0;
	}

	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start, 0);

	int *dHistogram = NULL;
	int *dArr = NULL;

	if (cudaSuccess != cudaMalloc((void **)&dHistogram, (B - A + 1) * sizeof(int)))
		errorexit("Error");

	if (cudaSuccess != cudaMalloc((void **)&dArr, N * sizeof(int)))
		errorexit("Error");

	if (cudaSuccess != cudaMemset(dHistogram, 0, (B - A + 1) * sizeof(int)))
		errorexit("Error");

	if (cudaSuccess != cudaMemcpy(dArr, hArr, N * sizeof(int), cudaMemcpyHostToDevice))
		errorexit("Error copying input");

	int threadsinblock = 1024;
	int blocksingrid = ceil((double)N / threadsinblock);

	calculation<<<blocksingrid, threadsinblock>>>(dArr, dHistogram, N);

	if (cudaSuccess != cudaMemcpy(hHistogram, dHistogram, (B - A + 1) * sizeof(int), cudaMemcpyDeviceToHost))
		errorexit("Error copying results");

	cudaEventRecord(stop, 0);

	cudaEventSynchronize(stop);
  
	cudaEventElapsedTime(&milliseconds, start, stop);

	int assertion = 0;
	for (int i = 0; i < B - A + 1; i++)
	{
		printf("%d occures %d\n", i, hHistogram[i]);
		assertion += hHistogram[i];
	}
	printf("Total numbers=%d \n", assertion);
	printf("Kernel execution time: %.3f ms\n", milliseconds);
	
	free(hArr);
	free(hHistogram);

	if (cudaSuccess != cudaFree(dHistogram))
		errorexit("Error when deallocating space on the GPU");
	if (cudaSuccess != cudaFree(dArr))
		errorexit("Error when deallocating space on the GPU");
}
