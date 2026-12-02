#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <algorithm>
#include <cuda.h>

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

// Kernel for heuristic 1: Improved priority
__global__ void colorGraphHeuristic1(int n, int* rowPtr, int* colIdx, int* colors, bool* finished) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && colors[idx] == -1) {
        int start = rowPtr[idx];
        int end = rowPtr[idx + 1];
        int degree = end - start;

        // Calculate saturation
        bool seen[MAX_COLOR] = {false};
        int saturation = 0;
        for (int i = start; i < end; ++i) {
            int neighbor = colIdx[i];
            if (colors[neighbor] != -1 && !seen[colors[neighbor]]) {
                seen[colors[neighbor]] = true;
                saturation++;
            }
        }

        // Count uncolored neighbors
        int uncolored_neighbors = 0;
        for (int i = start; i < end; ++i) {
            int neighbor = colIdx[i];
            if (colors[neighbor] == -1) {
                uncolored_neighbors++;
            }
        }

        // Calculate clustering coefficient
        int neighbor_pairs = 0;
        int connected_pairs = 0;
        for (int i = start; i < end; ++i) {
            int u = colIdx[i];
            for (int j = i + 1; j < end; ++j) {
                int v = colIdx[j];
                neighbor_pairs++;
                for (int k = rowPtr[u]; k < rowPtr[u + 1]; ++k) {
                    if (colIdx[k] == v) {
                        connected_pairs++;
                        break;
                    }
                }
            }
        }
        float clustering_coefficient = (neighbor_pairs > 0) ? (float)connected_pairs / neighbor_pairs : 0.0;

        // Compute score
        float score = 1.0 * degree + 0.5 * saturation + 0.1 * uncolored_neighbors + 0.2 * clustering_coefficient;

        // Determine if this vertex can be colored
        bool canColor = true;
        for (int i = start; i < end; ++i) {
            int neighbor = colIdx[i];
            if (colors[neighbor] == -1) {
                // Calculate neighbor's score
                int n_start = rowPtr[neighbor];
                int n_end = rowPtr[neighbor + 1];
                int n_degree = n_end - n_start;
                int n_saturation = 0;
                for (int j = n_start; j < n_end; ++j) {
                    int n_neighbor = colIdx[j];
                    if (colors[n_neighbor] != -1 && !seen[colors[n_neighbor]]) {
                        n_saturation++;
                    }
                }
                float n_score = 1.0 * n_degree + 0.5 * n_saturation;
                if (n_score > score) {
                    canColor = false;
                    break;
                }
            }
        }

        if (canColor) {
            // Determine the smallest available color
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
        colorGraphHeuristic1<<<numBlocks, blockSize>>>(graph.n, d_rowPtr, d_colIdx, d_colors, d_finished);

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
