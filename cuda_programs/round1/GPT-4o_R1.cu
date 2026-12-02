#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <algorithm>
#include <cuda.h>

#define MAX_DEGREE 1000
#define MAX_COLOR 1000

// Graph representation in CSR format
struct CSRGraph {
    int n; // number of vertices
    int m; // number of edges
    int* rowPtr;
    int* colIdx;
};

// Utility function to read graph from an edge list file
CSRGraph readGraph(const char* filename) {
    std::ifstream infile(filename);
    int n, m;
    infile >> n >> m;

    std::vector<std::vector<int>> adjList(n);

    int u, v;
    while (infile >> u >> v) {
        adjList[u].push_back(v);
        adjList[v].push_back(u);
    }

    int* rowPtr = new int[n + 1];
    int* colIdx = new int[2 * m];

    int edgeIdx = 0;
    rowPtr[0] = 0;
    for (int i = 0; i < n; ++i) {
        for (int neighbor : adjList[i]) {
            colIdx[edgeIdx++] = neighbor;
        }
        rowPtr[i + 1] = edgeIdx;
    }

    CSRGraph graph = {n, m, rowPtr, colIdx};
    return graph;
}

// Kernel for heuristic 1: Enhanced score calculation
__global__ void colorGraphHeuristic(int n, int* rowPtr, int* colIdx, int* colors, bool* finished) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && colors[idx] == -1) {
        int start = rowPtr[idx];
        int end = rowPtr[idx + 1];
        int degree = end - start;

        // Calculate saturation
        bool neighborColors[MAX_COLOR] = {false};
        for (int i = start; i < end; ++i) {
            int neighbor = colIdx[i];
            if (colors[neighbor] != -1) {
                neighborColors[colors[neighbor]] = true;
            }
        }
        int saturation = 0;
        for (int i = 0; i < MAX_COLOR; ++i) {
            if (neighborColors[i]) saturation++;
        }

        // Calculate uncolored neighbors
        int uncoloredNeighbors = 0;
        for (int i = start; i < end; ++i) {
            int neighbor = colIdx[i];
            if (colors[neighbor] == -1) {
                uncoloredNeighbors++;
            }
        }

        // Calculate clustering coefficient (dummy value for simplicity)
        float clusteringCoefficient = 0.0f; // Placeholder for actual calculation

        // Calculate two-hop neighbors (dummy value for simplicity)
        int twoHopNeighbors = 0; // Placeholder for actual calculation

        // Calculate score
        float score = degree + 2.0f * saturation + 0.5f * uncoloredNeighbors + 0.1f * clusteringCoefficient + 0.3f * twoHopNeighbors;

        // Determine if this vertex should be colored
        bool isLocalMax = true;
        for (int i = start; i < end; ++i) {
            int neighbor = colIdx[i];
            if (colors[neighbor] == -1) {
                int neighborStart = rowPtr[neighbor];
                int neighborEnd = rowPtr[neighbor + 1];
                int neighborDegree = neighborEnd - neighborStart;

                // Calculate neighbor's score (simplified, without recalculating clustering and two-hop neighbors)
                int neighborSaturation = 0;
                for (int j = neighborStart; j < neighborEnd; ++j) {
                    int nNeighbor = colIdx[j];
                    if (colors[nNeighbor] != -1) {
                        neighborColors[colors[nNeighbor]] = true;
                    }
                }
                for (int j = 0; j < MAX_COLOR; ++j) {
                    if (neighborColors[j]) neighborSaturation++;
                }
                int neighborUncoloredNeighbors = 0;
                for (int j = neighborStart; j < neighborEnd; ++j) {
                    int nNeighbor = colIdx[j];
                    if (colors[nNeighbor] == -1) {
                        neighborUncoloredNeighbors++;
                    }
                }

                float neighborScore = neighborDegree + 2.0f * neighborSaturation + 0.5f * neighborUncoloredNeighbors + 0.1f * clusteringCoefficient + 0.3f * twoHopNeighbors;
                if (neighborScore > score || (neighborScore == score && neighbor < idx)) {
                    isLocalMax = false;
                    break;
                }
            }
        }

        if (isLocalMax) {
            bool available[MAX_COLOR];
            for (int i = 0; i < MAX_COLOR; ++i) available[i] = true;

            for (int i = start; i < end; ++i) {
                int neighbor = colIdx[i];
                if (colors[neighbor] != -1) {
                    available[colors[neighbor]] = false;
                }
            }

            for (int c = 0; c < MAX_COLOR; ++c) {
                if (available[c]) {
                    colors[idx] = c;
                    break;
                }
            }

            *finished = false;
        }
    }
}

// Main function
int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: ./program <input_file> <output_file>" << std::endl;
        return 1;
    }

    CSRGraph graph = readGraph(argv[1]);

    int* d_rowPtr;
    int* d_colIdx;
    int* d_colors;
    bool* d_finished;

    cudaMalloc(&d_rowPtr, (graph.n + 1) * sizeof(int));
    cudaMalloc(&d_colIdx, 2 * graph.m * sizeof(int));
    cudaMalloc(&d_colors, graph.n * sizeof(int));
    cudaMalloc(&d_finished, sizeof(bool));

    cudaMemcpy(d_rowPtr, graph.rowPtr, (graph.n + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colIdx, graph.colIdx, 2 * graph.m * sizeof(int), cudaMemcpyHostToDevice);

    int* colors = new int[graph.n];
    std::fill_n(colors, graph.n, -1);
    cudaMemcpy(d_colors, colors, graph.n * sizeof(int), cudaMemcpyHostToDevice);

    bool finished;
    cudaMemcpy(d_finished, &finished, sizeof(bool), cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    do {
        finished = true;
        cudaMemcpy(d_finished, &finished, sizeof(bool), cudaMemcpyHostToDevice);

        int blockSize = 256;
        int numBlocks = (graph.n + blockSize - 1) / blockSize;
        colorGraphHeuristic<<<numBlocks, blockSize>>>(graph.n, d_rowPtr, d_colIdx, d_colors, d_finished);

        cudaMemcpy(&finished, d_finished, sizeof(bool), cudaMemcpyDeviceToHost);
    } while (!finished);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "TIME_MS " << milliseconds << std::endl;

    cudaMemcpy(colors, d_colors, graph.n * sizeof(int), cudaMemcpyDeviceToHost);

    std::ofstream outfile(argv[2]);
    for (int i = 0; i < graph.n; ++i) {
        outfile << colors[i] << std::endl;
    }

    delete[] colors;
    cudaFree(d_rowPtr);
    cudaFree(d_colIdx);
    cudaFree(d_colors);
    cudaFree(d_finished);

    return 0;
}
