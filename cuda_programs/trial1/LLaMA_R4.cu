#include <cuda_runtime.h>
#include <cuda_device_runtime_api.h>
#include <device_launch_parameters.h>

// CSR graph representation
struct Graph {
    int* offsets;
    int* indices;
    int numVertices;
    int numEdges;
};

// Heuristic 1: Degree-based
__global__ void degreeBased(Graph graph, int* colors, float* scores) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= graph.numVertices) return;

    int degree = graph.offsets[v + 1] - graph.offsets[v];
    scores[v] = 0.5f * degree - 0.2f * graph.offsets[v];
}

// Heuristic 2: Saturation-based
__global__ void saturationBased(Graph graph, int* colors, float* scores) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= graph.numVertices) return;

    int saturation = 0;
    for (int i = graph.offsets[v]; i < graph.offsets[v + 1]; i++) {
        int neighbor = graph.indices[i];
        if (colors[neighbor] != -1) saturation++;
    }
    scores[v] = 0.7f * saturation - 0.1f * graph.offsets[v];
}

// Heuristic 3: Uncolored Neighbors-based
__global__ void uncoloredNeighborsBased(Graph graph, int* colors, float* scores) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= graph.numVertices) return;

    int uncoloredNeighbors = 0;
    for (int i = graph.offsets[v]; i < graph.offsets[v + 1]; i++) {
        int neighbor = graph.indices[i];
        if (colors[neighbor] == -1) uncoloredNeighbors++;
    }
    scores[v] = 0.4f * uncoloredNeighbors - 0.3f * graph.offsets[v];
}

// Heuristic 4: Clustering Coefficient-based
__global__ void clusteringCoefficientBased(Graph graph, int* colors, float* scores) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= graph.numVertices) return;

    int clusteringCoefficient = 0;
    int degree = graph.offsets[v + 1] - graph.offsets[v];
    for (int i = graph.offsets[v]; i < graph.offsets[v + 1]; i++) {
        int neighbor1 = graph.indices[i];
        for (int j = graph.offsets[v]; j < graph.offsets[v + 1]; j++) {
            int neighbor2 = graph.indices[j];
            if (neighbor1 != neighbor2 && graph.offsets[neighbor1 + 1] - graph.offsets[neighbor1] > 0) {
                clusteringCoefficient++;
            }
        }
    }
    scores[v] = 0.3f * clusteringCoefficient - 0.2f * graph.offsets[v];
}

// Heuristic 5: Two-Hop Neighbors-based
__global__ void twoHopNeighborsBased(Graph graph, int* colors, float* scores) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= graph.numVertices) return;

    int twoHopNeighbors = 0;
    for (int i = graph.offsets[v]; i < graph.offsets[v + 1]; i++) {
        int neighbor = graph.indices[i];
        for (int j = graph.offsets[neighbor]; j < graph.offsets[neighbor + 1]; j++) {
            int twoHopNeighbor = graph.indices[j];
            if (twoHopNeighbor != v && twoHopNeighbor != neighbor) twoHopNeighbors++;
        }
    }
    scores[v] = 0.2f * twoHopNeighbors - 0.1f * graph.offsets[v];
}

__global__ void colorGraph(Graph graph, int* colors, float* scores) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= graph.numVertices) return;

    if (colors[v] != -1) return;

    bool isLocalMax = true;
    for (int i = graph.offsets[v]; i < graph.offsets[v + 1]; i++) {
        int neighbor = graph.indices[i];
        if (colors[neighbor] == -1 && scores[neighbor] >= scores[v]) {
            isLocalMax = false;
            break;
        }
    }

    if (isLocalMax) {
        int color = 0;
        while (true) {
            bool isValid = true;
            for (int i = graph.offsets[v]; i < graph.offsets[v + 1]; i++) {
                int neighbor = graph.indices[i];
                if (colors[neighbor] == color) {
                    isValid = false;
                    break;
                }
            }
            if (isValid) break;
            color++;
        }
        colors[v] = color;
    }
}

int main(int argc, char** argv) {
    if (argc != 3) {
        printf("Usage: %s <input_file> <output_file>\n", argv[0]);
        return 1;
    }

    // Read input file
    FILE* inputFile = fopen(argv[1], "r");
    if (!inputFile) {
        printf("Error opening input file\n");
        return 1;
    }

    int numVertices, numEdges;
    fscanf(inputFile, "%d %d", &numVertices, &numEdges);

    Graph graph;
    graph.numVertices = numVertices;
    graph.numEdges = numEdges;

    graph.offsets = (int*)malloc((numVertices + 1) * sizeof(int));
    graph.indices = (int*)malloc(numEdges * sizeof(int));

    for (int i = 0; i < numVertices; i++) {
        graph.offsets[i] = 0;
    }

    for (int i = 0; i < numEdges; i++) {
        int u, v;
        fscanf(inputFile, "%d %d", &u, &v);
        graph.offsets[u + 1]++;
        graph.offsets[v + 1]++;
        graph.indices[i * 2] = v;
        graph.indices[i * 2 + 1] = u;
    }

    for (int i = 1; i <= numVertices; i++) {
        graph.offsets[i] += graph.offsets[i - 1];
    }

    fclose(inputFile);

    // Allocate device memory
    Graph* dGraph;
    int* dColors;
    float* dScores;
    cudaMalloc((void**)&dGraph, sizeof(Graph));
    cudaMalloc((void**)&dColors, numVertices * sizeof(int));
    cudaMalloc((void**)&dScores, numVertices * sizeof(float));

    // Copy graph to device
    cudaMemcpy(dGraph, &graph, sizeof(Graph), cudaMemcpyHostToDevice);

    // Initialize colors and scores
    cudaMemset(dColors, -1, numVertices * sizeof(int));
    cudaMemset(dScores, 0, numVertices * sizeof(float));

    // Run heuristics
    int blockSize = 256;
    int numBlocks = (numVertices + blockSize - 1) / blockSize;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Heuristic 1: Degree-based
    cudaEventRecord(start);
    degreeBased<<<numBlocks, blockSize>>>(dGraph, dColors, dScores);
    cudaDeviceSynchronize();
    colorGraph<<<numBlocks, blockSize>>>(dGraph, dColors, dScores);
    cudaDeviceSynchronize();
    cudaEventRecord(stop);
    cudaEventElapsedTime(&start, &stop);
    printf("Heuristic 1 time: %f ms\n", start);

    // Heuristic 2: Saturation-based
    cudaEventRecord(start);
    saturationBased<<<numBlocks, blockSize>>>(dGraph, dColors, dScores);
    cudaDeviceSynchronize();
    colorGraph<<<numBlocks, blockSize>>>(dGraph, dColors, dScores);
    cudaDeviceSynchronize();
    cudaEventRecord(stop);
    cudaEventElapsedTime(&start, &stop);
    printf("Heuristic 2 time: %f ms\n", start);

    // Heuristic 3: Uncolored Neighbors-based
    cudaEventRecord(start);
    uncoloredNeighborsBased<<<numBlocks, blockSize>>>(dGraph, dColors, dScores);
    cudaDeviceSynchronize();
    colorGraph<<<numBlocks, blockSize>>>(dGraph, dColors, dScores);
    cudaDeviceSynchronize();
    cudaEventRecord(stop);
    cudaEventElapsedTime(&start, &stop);
    printf("Heuristic 3 time: %f ms\n", start);

    // Heuristic 4: Clustering Coefficient-based
    cudaEventRecord(start);
    clusteringCoefficientBased<<<numBlocks, blockSize>>>(dGraph, dColors, dScores);
    cudaDeviceSynchronize();
    colorGraph<<<numBlocks, blockSize>>>(dGraph, dColors, dScores);
    cudaDeviceSynchronize();
    cudaEventRecord(stop);
    cudaEventElapsedTime(&start, &stop);
    printf("Heuristic 4 time: %f ms\n", start);

    // Heuristic 5: Two-Hop Neighbors-based
    cudaEventRecord(start);
    twoHopNeighborsBased<<<numBlocks, blockSize>>>(dGraph, dColors, dScores);
    cudaDeviceSynchronize();
    colorGraph<<<numBlocks, blockSize>>>(dGraph, dColors, dScores);
    cudaDeviceSynchronize();
    cudaEventRecord(stop);
    cudaEventElapsedTime(&start, &stop);
    printf("Heuristic 5 time: %f ms\n", start);

    // Write output file
    FILE* outputFile = fopen(argv[2], "w");
    if (!outputFile) {
        printf("Error opening output file\n");
        return 1;
    }

    int* hColors;
    hColors = (int*)malloc(numVertices * sizeof(int));
    cudaMemcpy(hColors, dColors, numVertices * sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < numVertices; i++) {
        fprintf(outputFile, "%d\n", hColors[i]);
    }

    fclose(outputFile);

    // Free device memory
    cudaFree(dGraph);
    cudaFree(dColors);
    cudaFree(dScores);

    return 0;
}
