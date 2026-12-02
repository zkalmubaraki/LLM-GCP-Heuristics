#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <algorithm>
#include <cuda.h>

#define MAX_COLOR 1000

struct CSRGraph {
    int n;
    int m;
    int* rowPtr;
    int* colIdx;
};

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

__global__ void colorGraph(int n, int* rowPtr, int* colIdx, int* colors, bool* finished) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && colors[idx] == -1) {
        int start = rowPtr[idx];
        int end = rowPtr[idx + 1];
        int degree = end - start;

        int saturation = 0;
        int uncolored_neighbors = 0;
        int two_hop_neighbors = 0;
        float clustering_coefficient = 0.0f;

        bool neighbor_colors[MAX_COLOR] = {0};
        for (int i = start; i < end; ++i) {
            int neighbor = colIdx[i];
            if (colors[neighbor] != -1) {
                neighbor_colors[colors[neighbor]] = true;
            } else {
                uncolored_neighbors++;
            }
        }

        for (int i = start; i < end; ++i) {
            int neighbor = colIdx[i];
            int n_start = rowPtr[neighbor];
            int n_end = rowPtr[neighbor + 1];
            for (int j = n_start; j < n_end; ++j) {
                int two_hop = colIdx[j];
                if (two_hop != idx && colors[two_hop] == -1) {
                    two_hop_neighbors++;
                }
            }
        }

        for (bool color_present : neighbor_colors) {
            if (color_present) {
                saturation++;
            }
        }

        int score = 2 * degree + 3 * saturation + uncolored_neighbors - clustering_coefficient + 0.5 * two_hop_neighbors;

        int maxScore = -1;
        int maxVertex = -1;
        for (int i = start; i < end; ++i) {
            int neighbor = colIdx[i];
            if (colors[neighbor] == -1 && score > maxScore) {
                maxScore = score;
                maxVertex = neighbor;
            }
        }

        if (maxVertex == idx) {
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
