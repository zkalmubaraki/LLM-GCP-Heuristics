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

// Kernel for improved graph coloring
__global__ void colorGraph(int n, int* rowPtr, int* colIdx, int* colors, bool* finished) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && colors[idx] == -1) {
        int start = rowPtr[idx];
        int end = rowPtr[idx + 1];
        int degree = end - start;

        // Calculate saturation
        bool neighborColors[MAX_COLOR] = {false};
        int saturation = 0;
        int uncolored_neighbors = 0;
        
        for (int i = start; i < end; ++i) {
            int neighbor = colIdx[i];
            if (colors[neighbor] != -1) {
                if (!neighborColors[colors[neighbor]]) {
                    neighborColors[colors[neighbor]] = true;
                    saturation++;
                }
            } else {
                uncolored_neighbors++;
            }
        }

        // Compute score
        float score = 10.0f * saturation + 2.0f * degree + 1.0f * uncolored_neighbors;

        // Determine if this vertex is a local maximum
        bool isMax = true;
        for (int i = start; i < end; ++i) {
            int neighbor = colIdx[i];
            if (colors[neighbor] == -1) {
                int neighbor_start = rowPtr[neighbor];
                int neighbor_end = rowPtr[neighbor + 1];
                int neighbor_degree = neighbor_end - neighbor_start;
                int neighbor_uncolored_neighbors = 0;
                int neighbor_saturation = 0;
                bool neighbor_colors[MAX_COLOR] = {false};

                for (int j = neighbor_start; j < neighbor_end; ++j) {
                    int n_neighbor = colIdx[j];
                    if (colors[n_neighbor] != -1) {
                        if (!neighbor_colors[colors[n_neighbor]]) {
                            neighbor_colors[colors[n_neighbor]] = true;
                            neighbor_saturation++;
                        }
                    } else {
                        neighbor_uncolored_neighbors++;
                    }
                }
                
                float neighbor_score = 10.0f * neighbor_saturation + 2.0f * neighbor_degree + 1.0f * neighbor_uncolored_neighbors;

                if (score < neighbor_score || 
                    (score == neighbor_score && idx < neighbor)) {
                    isMax = false;
                    break;
                }
            }
        }

        if (isMax) {
            // Determine the smallest available color
            for (int c = 0; c < MAX_COLOR; ++c) {
                if (!neighborColors[c]) {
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
        colorGraph<<<numBlocks, blockSize>>>(graph.n, d_rowPtr, d_colIdx, d_colors, d_finished);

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
