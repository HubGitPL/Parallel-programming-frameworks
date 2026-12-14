/*
CUDA - generation of array of N elements and calculates histogram - with streams
*/
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <time.h>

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


__global__ void calculation(int *data, int *histogram, int startIdx, int endIdx)
{
	int my_index = blockIdx.x * blockDim.x + threadIdx.x + startIdx;
	if (my_index < endIdx)
	{
		atomicAdd(&histogram[data[my_index]], 1);
	}
}

int main(int argc, char **argv)
{
	int numberOfStreams = 4;
	int N = 10000000;
	int A = 0;
	int B = 100;
	cudaEvent_t start, stop;
	float milliseconds = 0;

	if (argc >= 2)
		N = atoi(argv[1]);
	if (argc >= 3)
		B = atoi(argv[2]);
	if (argc >= 4)
		numberOfStreams = atoi(argv[3]);
	if (numberOfStreams < 1)
		errorexit("Incorrect number");

	int bins = B - A + 1;

	int chunkSize = N / numberOfStreams;
	int remainder = N % numberOfStreams;
	printf("Stream chunk is %d \n", chunkSize);

	int threadsinblock = 1024;

	
	int *hArr = NULL;
	if (cudaSuccess != cudaMallocHost((void **)&hArr, N * sizeof(int)))
		errorexit("Error allocating memory on the CPU");

	int *hHistogram = (int *)calloc(bins, sizeof(int));
	if (hHistogram == NULL)
		errorexit("Memory allocation failed.");

	cudaStream_t streams[numberOfStreams];
	for (int i = 0; i < numberOfStreams; i++)
	{
		if (cudaSuccess != cudaStreamCreate(&streams[i]))
			errorexit("Error creating stream");
	}

	generate(hArr, N, A, B);

	if (DEBUG)
	{
		for (int i = 0; i < N; i++)
			printf("%d ", hArr[i]);
		printf("\n");
	}

	int *dHistogram = NULL;
	int *dArr = NULL;

	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start, 0);

	if (cudaSuccess != cudaMalloc((void **)&dHistogram, bins * sizeof(int)))
		errorexit("Error allocating memory on the GPU");

	if (cudaSuccess != cudaMalloc((void **)&dArr, N * sizeof(int)))
		errorexit("Error allocating memory on the GPU");

	if (cudaSuccess != cudaMemset(dHistogram, 0, bins * sizeof(int)))
		errorexit("Error initializing memory on the GPU");

	int offset = 0;
	for (int i = 0; i < numberOfStreams; i++)
	{
		int streamChunk = chunkSize + (i < remainder ? 1 : 0);
		if (streamChunk == 0)
			continue;
		int blocksingrid = ceil((double)streamChunk / threadsinblock);

		int startIdx = offset;
		int endIdx = startIdx + streamChunk;

		cudaMemcpyAsync(&dArr[startIdx], &hArr[startIdx], streamChunk * sizeof(int), cudaMemcpyHostToDevice, streams[i]);
		calculation<<<blocksingrid, threadsinblock, 0, streams[i]>>>(dArr, dHistogram, startIdx, endIdx);

		offset += streamChunk;
	}

	cudaDeviceSynchronize();


	if (cudaSuccess != cudaMemcpy(hHistogram, dHistogram, bins * sizeof(int), cudaMemcpyDeviceToHost))
		errorexit("Error copying results");

	cudaEventRecord(stop, 0);
	cudaEventSynchronize(stop);
	cudaEventElapsedTime(&milliseconds, start, stop);

	int assertion = 0;
	for (int i = 0; i < bins; i++)
	{
		printf("%d occures %d\n", i, hHistogram[i]);
		assertion += hHistogram[i];
	}
	printf("Total numbers=%d \n", assertion);
	printf("Number of streams: %d\n", numberOfStreams);
	printf("Kernel execution time: %.3f ms\n", milliseconds);


	for (int i = 0; i < numberOfStreams; i++)
	{
		if (cudaSuccess != cudaStreamDestroy(streams[i]))
			errorexit("Error destroying stream");
	}

	free(hHistogram);

	if (cudaSuccess != cudaFreeHost(hArr))
		errorexit("Error when deallocating space on the CPU");
	if (cudaSuccess != cudaFree(dHistogram))
		errorexit("Error when deallocating space on the GPU");
	if (cudaSuccess != cudaFree(dArr))
		errorexit("Error when deallocating space on the GPU");
}
