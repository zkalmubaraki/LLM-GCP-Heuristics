#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <ctime>
#include <cstdlib>

// Structure to hold graph data in CSR format
struct Graph {
    int nVertices, nEdges;
    int* rowPtr, *colIdx;
};

// CUDA kernel for the Hybrid heuristic
__global__ void colorGraph(Graph graph, int* colors, int* degree, int* saturation, int* uncoloredNeighbors, float* clusteringCoefficient, int* twoHopNeighbors) {
    int vertexId = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertexId >= graph.nVertices) return;

    if (colors[vertexId] != -1) return; // Already colored

    float score = 1.2f * degree[vertexId] + 0.8f * saturation[vertexId] + 0.4f * uncoloredNeighbors[vertexId] + 0.2f * clusteringCoefficient[vertexId] + 0.1f * twoHopNeighbors[vertexId];

    bool isMax = true;
    for (int neighborIdx = graph.rowPtr[vertexId]; neighborIdx < graph.rowPtr[vertexId + 1]; neighborIdx++) {
        int neighborId = graph.colIdx[neighborIdx];
        if (colors[neighborId] == -1) { // Neighbor is uncolored
            float neighborScore = 1.2f * degree[neighborId] + 0.8f * saturation[neighborId] + 0.4f * uncoloredNeighbors[neighborId] + 0.2f * clusteringCoefficient[neighborId] + 0.1f * twoHopNeighbors[neighborId];
            if (neighborScore >= score) {
                isMax = false;
                break;
            }
        }
    }

    if (isMax) {
        int color = 0;
        while (true) {
            bool conflict = false;
            for (int neighborIdx = graph.rowPtr[vertexId]; neighborIdx < graph.rowPtr[vertexId + 1]; neighborIdx++) {
                int neighborId = graph.colIdx[neighborIdx];
                if (colors[neighborId] == color) {
                    conflict = true;
                    break;
                }
            }
            if (!conflict) break;
            color++;
        }
        colors[vertexId] = color;
    } else {
        // Tie-breaking rule
        float tieBreak = 1.0f * degree[vertexId] + 0.5f * saturation[vertexId] + 0.2f * uncoloredNeighbors[vertexId] + 0.1f * clusteringCoefficient[vertexId] + 0.01f * twoHopNeighbors[vertexId] + 0.001f * vertexId;
        for (int neighborIdx = graph.rowPtr[vertexId]; neighborIdx < graph.rowPtr[vertexId + 1]; neighborIdx++) {
            int neighborId = graph.colIdx[neighborIdx];
            if (colors[neighborId] == -1) { // Neighbor is uncolored
                float neighborTieBreak = 1.0f * degree[neighborId] + 0.5f * saturation[neighborId] + 0.2f * uncoloredNeighbors[neighborId] + 0.1f * clusteringCoefficient[neighborId] + 0.01f * twoHopNeighbors[neighborId] + 0.001f * neighborId;
                if (neighborTieBreak > tieBreak) {
                    isMax = false;
                    break;
                }
            }
        }
        if (isMax) {
            int color = 0;
            while (true) {
                bool conflict = false;
                for (int neighborIdx = graph.rowPtr[vertexId]; neighborIdx < graph.rowPtr[vertexId + 1]; neighborIdx++) {
                    int neighborId = graph.colIdx[neighborIdx];
                    if (colors[neighborId] == color) {
                        conflict = true;
                        break;
                    }
                }
                if (!conflict) break;
                color++;
            }
            colors[vertexId] = color;
        }
    }
}

// Function to calculate the clustering coefficient
__global__ void calculateClusteringCoefficient(Graph graph, int* degree, float* clusteringCoefficient) {
    int vertexId = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertexId >= graph.nVertices) return;

    int numNeighbors = graph.rowPtr[vertexId + 1] - graph.rowPtr[vertexId];
    int numTriangles = 0;
    for (int i = 0; i < numNeighbors; i++) {
        for (int j = i + 1; j < numNeighbors; j++) {
            int neighbor1 = graph.colIdx[graph.rowPtr[vertexId] + i];
            int neighbor2 = graph.colIdx[graph.rowPtr[vertexId] + j];
            for (int k = graph.rowPtr[neighbor1]; k < graph.rowPtr[neighbor1 + 1]; k++) {
                if (graph.colIdx[k] == neighbor2) {
                    numTriangles++;
                    break;
                }
            }
        }
    }
    clusteringCoefficient[vertexId] = (2.0f * numTriangles) / (numNeighbors * (numNeighbors - 1));
}

// Function to calculate the number of two-hop neighbors
__global__ void calculateTwoHopNeighbors(Graph graph, int* twoHopNeighbors) {
    int vertexId = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertexId >= graph.nVertices) return;

    int numTwoHopNeighbors = 0;
    for (int neighborIdx = graph.rowPtr[vertexId]; neighborIdx < graph.rowPtr[vertexId + 1]; neighborIdx++) {
        int neighborId = graph.colIdx[neighborIdx];
        for (int twoHopNeighborIdx = graph.rowPtr[neighborId]; twoHopNeighborIdx < graph.rowPtr[neighborId + 1]; twoHopNeighborIdx++) {
            int twoHopNeighborId = graph.colIdx[twoHopNeighborIdx];
            if (twoHopNeighborId != vertexId) {
                bool isNeighbor = false;
                for (int i = graph.rowPtr[vertexId]; i < graph.rowPtr[vertexId + 1]; i++) {
                    if (graph.colIdx[i] == twoHopNeighborId) {
                        isNeighbor = true;
                        break;
                    }
                }
                if (!isNeighbor) {
                    numTwoHopNeighbors++;
                }
            }
        }
    }
    twoHopNeighbors[vertexId] = numTwoHopNeighbors;
}

// Function to calculate the saturation degree
__global__ void calculateSaturation(Graph graph, int* colors, int* saturation) {
    int vertexId = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertexId >= graph.nVertices) return;

    int numColors = 0;
    bool* usedColors = new bool[graph.nVertices];
    for (int i = 0; i < graph.nVertices; i++) usedColors[i] = false;
    for (int neighborIdx = graph.rowPtr[vertexId]; neighborIdx < graph.rowPtr[vertexId + 1]; neighborIdx++) {
        int neighborId = graph.colIdx[neighborIdx];
        if (colors[neighborId] != -1 && !usedColors[colors[neighborId]]) {
            usedColors[colors[neighborId]] = true;
            numColors++;
        }
    }
    delete[] usedColors;
    saturation[vertexId] = numColors;
}

// Function to calculate the number of uncolored neighbors
__global__ void calculateUncoloredNeighbors(Graph graph, int* colors, int* uncoloredNeighbors) {
    int vertexId = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertexId >= graph.nVertices) return;

    int numUncoloredNeighbors = 0;
    for (int neighborIdx = graph.rowPtr[vertexId]; neighborIdx < graph.rowPtr[vertexId + 1]; neighborIdx++) {
        int neighborId = graph.colIdx[neighborIdx];
        if (colors[neighborId] == -1) numUncoloredNeighbors++;
    }
    uncoloredNeighbors[vertexId] = numUncoloredNeighbors;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <input_file> <output_file>" << std::endl;
        return 1;
    }

    std::ifstream inputFile(argv[1]);
    if (!inputFile.is_open()) {
        std::cerr << "Failed to open input file: " << argv[1] << std::endl;
        return 1;
    }

    int nVertices, nEdges;
    inputFile >> nVertices >> nEdges;

    Graph graph;
    graph.nVertices = nVertices;
    graph.nEdges = nEdges;
    graph.rowPtr = new int[nVertices + 1];
    graph.colIdx = new int[nEdges];

    graph.rowPtr[0] = 0;
    for (int i = 0; i < nEdges; i++) {
        int u, v;
        inputFile >> u >> v;
        graph.colIdx[i] = v;
        graph.rowPtr[u + 1]++;
    }
    for (int i = 1; i <= nVertices; i++) {
        graph.rowPtr[i] += graph.rowPtr[i - 1];
    }

    int* h_colors = new int[nVertices];
    int* h_degree = new int[nVertices];
    int* h_saturation = new int[nVertices];
    int* h_uncoloredNeighbors = new int[nVertices];
    float* h_clusteringCoefficient = new float[nVertices];
    int* h_twoHopNeighbors = new int[nVertices];

    for (int i = 0; i < nVertices; i++) {
        h_colors[i] = -1; // Initialize colors to -1 (uncolored)
        h_degree[i] = graph.rowPtr[i + 1] - graph.rowPtr[i];
        h_saturation[i] = 0;
        h_uncoloredNeighbors[i] = graph.rowPtr[i + 1] - graph.rowPtr[i];
        h_clusteringCoefficient[i] = 0.0f;
        h_twoHopNeighbors[i] = 0;
    }

    int* d_colors, *d_degree, *d_saturation, *d_uncoloredNeighbors;
    float* d_clusteringCoefficient;
    int* d_twoHopNeighbors;
    cudaMalloc((void**)&d_colors, nVertices * sizeof(int));
    cudaMalloc((void**)&d_degree, nVertices * sizeof(int));
    cudaMalloc((void**)&d_saturation, nVertices * sizeof(int));
    cudaMalloc((void**)&d_uncoloredNeighbors, nVertices * sizeof(int));
    cudaMalloc((void**)&d_clusteringCoefficient, nVertices * sizeof(float));
    cudaMalloc((void**)&d_twoHopNeighbors, nVertices * sizeof(int));

    cudaMemcpy(d_colors, h_colors, nVertices * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_degree, h_degree, nVertices * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_saturation, h_saturation, nVertices * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_uncoloredNeighbors, h_uncoloredNeighbors, nVertices * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_clusteringCoefficient, h_clusteringCoefficient, nVertices * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_twoHopNeighbors, h_twoHopNeighbors, nVertices * sizeof(int), cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    calculateClusteringCoefficient<<<(nVertices + 255) / 256, 256>>>(graph, d_degree, d_clusteringCoefficient);
    cudaDeviceSynchronize();

    calculateTwoHopNeighbors<<<(nVertices + 255) / 256, 256>>>(graph, d_twoHopNeighbors);
    cudaDeviceSynchronize();

    cudaEventRecord(start, 0);

    int iteration = 0;
    while (true) {
        calculateSaturation<<<(nVertices + 255) / 256, 256>>>(graph, d_colors, d_saturation);
        cudaDeviceSynchronize();

        calculateUncoloredNeighbors<<<(nVertices + 255) / 256, 256>>>(graph, d_colors, d_uncoloredNeighbors);
        cudaDeviceSynchronize();

        colorGraph<<<(nVertices + 255) / 256, 256>>>(graph, d_colors, d_degree, d_saturation, d_uncoloredNeighbors, d_clusteringCoefficient, d_twoHopNeighbors);
        cudaDeviceSynchronize();

        int* h_colorsUpdated = new int[nVertices];
        cudaMemcpy(h_colorsUpdated, d_colors, nVertices * sizeof(int), cudaMemcpyDeviceToHost);
        bool allColored = true;
        for (int i = 0; i < nVertices; i++) {
            if (h_colorsUpdated[i] == -1) allColored = false;
        }
        delete[] h_colorsUpdated;

        if (allColored) break;

        iteration++;
    }

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float kernelTime;
    cudaEventElapsedTime(&kernelTime, start, stop);
    std::cout << "TIME_MS " << kernelTime << std::endl;

    cudaMemcpy(h_colors, d_colors, nVertices * sizeof(int), cudaMemcpyDeviceToHost);

    std::ofstream outputFile(argv[2]);
    for (int i = 0; i < nVertices; i++) {
        outputFile << h_colors[i] << std::endl;
    }

    cudaFree(d_colors);
    cudaFree(d_degree);
    cudaFree(d_saturation);
    cudaFree(d_uncoloredNeighbors);
    cudaFree(d_clusteringCoefficient);
    cudaFree(d_twoHopNeighbors);
    delete[] h_colors;
    delete[] h_degree;
    delete[] h_saturation;
    delete[] h_uncoloredNeighbors;
    delete[] h_clusteringCoefficient;
    delete[] h_twoHopNeighbors;
    delete[] graph.rowPtr;
    delete[] graph.colIdx;

    return 0;
}
