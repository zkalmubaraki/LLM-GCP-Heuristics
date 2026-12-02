#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/transform.h>
#include <thrust/functional.h>

#define THREADS_PER_BLOCK 256

struct Graph {
    int n, m;
    thrust::device_vector<int> offsets;
    thrust::device_vector<int> edges;
};

__global__ void computeDegrees(int n, const int* offsets, int* degrees) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        degrees[idx] = offsets[idx + 1] - offsets[idx];
    }
}

__global__ void initColors(int n, int* colors) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        colors[idx] = -1;
    }
}

__global__ void graphColoringKernel(int n, const int* offsets, const int* edges, int* colors, int* degrees, int* saturation, int* uncolored_neighbors, float* clustering_coefficient, int* two_hop_neighbors) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n || colors[idx] != -1) return;

    // Calculate score: Score1 = 0.5 * degree(v) + 1.0 * saturation(v) - 0.3 * uncolored_neighbors(v) + 0.2 * clustering_coefficient(v) + 0.1 * two_hop_neighbors(v)
    float score = 0.5f * degrees[idx] + 1.0f * saturation[idx] - 0.3f * uncolored_neighbors[idx] + 0.2f * clustering_coefficient[idx] + 0.1f * two_hop_neighbors[idx];

    // Check if local maximum
    bool isLocalMax = true;
    for (int i = offsets[idx]; i < offsets[idx + 1]; ++i) {
        int neighbor = edges[i];
        if (colors[neighbor] == -1) {
            float neighbor_score = 0.5f * degrees[neighbor] + 1.0f * saturation[neighbor] - 0.3f * uncolored_neighbors[neighbor] + 0.2f * clustering_coefficient[neighbor] + 0.1f * two_hop_neighbors[neighbor];
            if (neighbor_score >= score) {
                isLocalMax = false;
                break;
            }
        }
    }

    if (isLocalMax) {
        // Assign the smallest valid color
        bool forbidden_colors[32] = { false }; // Assume a max of 32 different colors
        for (int i = offsets[idx]; i < offsets[idx + 1]; ++i) {
            int neighbor = edges[i];
            if (colors[neighbor] != -1) {
                forbidden_colors[colors[neighbor]] = true;
            }
        }
        int color = 0;
        while (forbidden_colors[color]) ++color;
        colors[idx] = color;
    }
}

void readGraph(const char* filename, Graph& graph) {
    std::ifstream infile(filename);
    infile >> graph.n >> graph.m;

    std::vector<int> h_offsets(graph.n + 1, 0);
    std::vector<int> edge_list(graph.m * 2);

    int u, v;
    for (int i = 0; i < graph.m; ++i) {
        infile >> u >> v;
        edge_list[i * 2] = u;
        edge_list[i * 2 + 1] = v;
        h_offsets[u + 1]++;
        h_offsets[v + 1]++;
    }

    for (int i = 1; i <= graph.n; ++i) {
        h_offsets[i] += h_offsets[i - 1];
    }

    std::vector<int> h_edges(graph.m * 2);
    std::vector<int> current_pos = h_offsets;

    for (int i = 0; i < graph.m; ++i) {
        u = edge_list[i * 2];
        v = edge_list[i * 2 + 1];
        h_edges[current_pos[u]++] = v;
        h_edges[current_pos[v]++] = u;
    }

    graph.offsets = h_offsets;
    graph.edges = h_edges;
}

void writeOutput(const char* filename, const thrust::host_vector<int>& colors) {
    std::ofstream outfile(filename);
    for (int i = 0; i < colors.size(); ++i) {
        outfile << colors[i] << "\n";
    }
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: ./program <input_file> <output_file>" << std::endl;
        return 1;
    }

    Graph graph;
    readGraph(argv[1], graph);

    int n = graph.n;
    int m = graph.m;

    thrust::device_vector<int> d_degrees(n, 0);
    thrust::device_vector<int> d_colors(n, -1);
    thrust::device_vector<int> d_saturation(n, 0);
    thrust::device_vector<int> d_uncolored_neighbors(n, 0);
    thrust::device_vector<float> d_clustering_coefficient(n, 0.0f);
    thrust::device_vector<int> d_two_hop_neighbors(n, 0);

    // Allocate device memory
    int* d_offsets = thrust::raw_pointer_cast(graph.offsets.data());
    int* d_edges = thrust::raw_pointer_cast(graph.edges.data());
    int* d_degrees_ptr = thrust::raw_pointer_cast(d_degrees.data());
    int* d_colors_ptr = thrust::raw_pointer_cast(d_colors.data());
    int* d_saturation_ptr = thrust::raw_pointer_cast(d_saturation.data());
    int* d_uncolored_neighbors_ptr = thrust::raw_pointer_cast(d_uncolored_neighbors.data());
    float* d_clustering_coefficient_ptr = thrust::raw_pointer_cast(d_clustering_coefficient.data());
    int* d_two_hop_neighbors_ptr = thrust::raw_pointer_cast(d_two_hop_neighbors.data());

    dim3 blockSize(THREADS_PER_BLOCK);
    dim3 gridSize((n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);

    computeDegrees<<<gridSize, blockSize>>>(n, d_offsets, d_degrees_ptr);
    initColors<<<gridSize, blockSize>>>(n, d_colors_ptr);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    // Execute the kernel
    graphColoringKernel<<<gridSize, blockSize>>>(n, d_offsets, d_edges, d_colors_ptr, d_degrees_ptr, d_saturation_ptr, d_uncolored_neighbors_ptr, d_clustering_coefficient_ptr, d_two_hop_neighbors_ptr);

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "TIME_MS " << milliseconds << std::endl;

    // Copy the result back to host
    thrust::host_vector<int> h_colors = d_colors;
    writeOutput(argv[2], h_colors);

    return 0;
}
