#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <numeric>

#define CUDA_CHECK(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": " \
                  << cudaGetErrorString(err) << std::endl; \
        exit(EXIT_FAILURE); \
    } \
}

struct CSRGraph {
    int n, m;
    int *offsets, *edges;
};

__device__ int atomicMin(int* address, int val) {
    int old = *address, assumed;
    do {
        assumed = old;
        old = atomicCAS(address, assumed, min(val, assumed));
    } while (assumed != old);
    return old;
}

void read_graph(const char* filename, CSRGraph &graph) {
    std::ifstream in(filename);
    if (!in) {
        std::cerr << "Cannot open file: " << filename << std::endl;
        exit(EXIT_FAILURE);
    }
    
    in >> graph.n >> graph.m;
    std::vector<std::vector<int>> adj(graph.n);
    
    for (int i = 0; i < graph.m; ++i) {
        int u, v;
        in >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }
    in.close();

    graph.offsets = new int[graph.n + 1];
    graph.offsets[0] = 0;
    for (int i = 0; i < graph.n; ++i) {
        std::sort(adj[i].begin(), adj[i].end());
        adj[i].erase(std::unique(adj[i].begin(), adj[i].end()), adj[i].end());
        graph.offsets[i + 1] = graph.offsets[i] + adj[i].size();
    }

    graph.edges = new int[graph.offsets[graph.n]];
    for (int i = 0, k = 0; i < graph.n; ++i) {
        for (int v : adj[i]) {
            graph.edges[k++] = v;
        }
    }
}

void write_output(const char* filename, const std::vector<int>& colors) {
    std::ofstream out(filename);
    if (!out) {
        std::cerr << "Cannot open file: " << filename << std::endl;
        exit(EXIT_FAILURE);
    }
    for (int color : colors) {
        out << color << "\n";
    }
    out.close();
}

__global__ void compute_degrees(const CSRGraph d_graph, int* degrees) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < d_graph.n) {
        degrees[v] = d_graph.offsets[v + 1] - d_graph.offsets[v];
    }
}

__global__ void compute_clustering(const CSRGraph d_graph, float* clustering) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= d_graph.n) return;

    int degree = d_graph.offsets[v + 1] - d_graph.offsets[v];
    if (degree < 2) {
        clustering[v] = 0.0f;
        return;
    }

    int triangles = 0;
    for (int i = d_graph.offsets[v]; i < d_graph.offsets[v + 1]; ++i) {
        int u = d_graph.edges[i];
        int u_start = d_graph.offsets[u], u_end = d_graph.offsets[u + 1];
        int v_start = d_graph.offsets[v], v_end = d_graph.offsets[v + 1];

        // Count common neighbors
        int p = v_start, q = u_start;
        while (p < v_end && q < u_end) {
            if (d_graph.edges[p] == d_graph.edges[q]) {
                triangles++;
                p++; q++;
            } else if (d_graph.edges[p] < d_graph.edges[q]) {
                p++;
            } else {
                q++;
            }
        }
    }

    clustering[v] = (2.0f * triangles) / (degree * (degree - 1));
}

__global__ void compute_two_hop(const CSRGraph d_graph, int* two_hop) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= d_graph.n) return;

    bool* visited = new bool[d_graph.n];
    for (int i = 0; i < d_graph.n; ++i) visited[i] = false;
    visited[v] = true;

    // Mark direct neighbors
    for (int i = d_graph.offsets[v]; i < d_graph.offsets[v + 1]; ++i) {
        int u = d_graph.edges[i];
        visited[u] = true;
    }

    // Count two-hop neighbors
    int count = 0;
    for (int i = d_graph.offsets[v]; i < d_graph.offsets[v + 1]; ++i) {
        int u = d_graph.edges[i];
        for (int j = d_graph.offsets[u]; j < d_graph.offsets[u + 1]; ++j) {
            int w = d_graph.edges[j];
            if (!visited[w]) {
                visited[w] = true;
                count++;
            }
        }
    }

    two_hop[v] = count;
    delete[] visited;
}

__global__ void coloring_kernel(
    const CSRGraph d_graph,
    const int* degrees,
    const float* clustering,
    const int* two_hop,
    int* colors,
    int* saturation,
    bool* colored,
    int* priority,
    int* uncolored_neighbors,
    int round
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= d_graph.n || colored[v]) return;

    // Update saturation and uncolored neighbors
    saturation[v] = 0;
    uncolored_neighbors[v] = 0;
    bool used_colors[64] = {false}; // Assuming <= 64 colors

    for (int i = d_graph.offsets[v]; i < d_graph.offsets[v + 1]; ++i) {
        int u = d_graph.edges[i];
        if (colored[u]) {
            int c = colors[u];
            if (c < 64 && !used_colors[c]) {
                used_colors[c] = true;
                saturation[v]++;
            }
        } else {
            uncolored_neighbors[v]++;
        }
    }

    // Heuristic 5: Balanced Local and Global Influence
    // score = 3*degree + 5*saturation + 2*uncolored_neighbors + 1*clustering + 0.5*two_hop
    priority[v] = 3 * degrees[v] + 
                  5 * saturation[v] + 
                  2 * uncolored_neighbors[v] + 
                  (int)(clustering[v] * 100) + // scaled to avoid float ops
                  two_hop[v] / 2;

    __syncthreads();

    // Check if local maximum
    bool is_max = true;
    for (int i = d_graph.offsets[v]; i < d_graph.offsets[v + 1]; ++i) {
        int u = d_graph.edges[i];
        if (!colored[u]) {
            // Tie-breaking: saturation > degree > uncolored_neighbors > clustering > two_hop > vertex_id
            if (priority[u] > priority[v] || 
                (priority[u] == priority[v] && saturation[u] > saturation[v]) ||
                (priority[u] == priority[v] && saturation[u] == saturation[v] && degrees[u] > degrees[v]) ||
                (priority[u] == priority[v] && saturation[u] == saturation[v] && degrees[u] == degrees[v] && uncolored_neighbors[u] > uncolored_neighbors[v]) ||
                (priority[u] == priority[v] && saturation[u] == saturation[v] && degrees[u] == degrees[v] && uncolored_neighbors[u] == uncolored_neighbors[v] && clustering[u]*100 > clustering[v]*100) ||
                (priority[u] == priority[v] && saturation[u] == saturation[v] && degrees[u] == degrees[v] && uncolored_neighbors[u] == uncolored_neighbors[v] && clustering[u]*100 == clustering[v]*100 && two_hop[u] > two_hop[v]) ||
                (priority[u] == priority[v] && saturation[u] == saturation[v] && degrees[u] == degrees[v] && uncolored_neighbors[u] == uncolored_neighbors[v] && clustering[u]*100 == clustering[v]*100 && two_hop[u] == two_hop[v] && u < v)) {
                is_max = false;
                break;
            }
        }
    }

    if (is_max) {
        // Find smallest available color
        bool used[64] = {false}; // Assuming <= 64 colors
        for (int i = d_graph.offsets[v]; i < d_graph.offsets[v + 1]; ++i) {
            int u = d_graph.edges[i];
            if (colored[u]) {
                int c = colors[u];
                if (c < 64) used[c] = true;
            }
        }

        int color = 0;
        while (color < 64 && used[color]) color++;
        colors[v] = color;
        colored[v] = true;
    }
}

void color_graph(const CSRGraph &h_graph, std::vector<int> &colors) {
    colors.resize(h_graph.n, -1);

    // Device memory allocations
    CSRGraph d_graph;
    d_graph.n = h_graph.n;
    d_graph.m = h_graph.m;
    CUDA_CHECK(cudaMalloc(&d_graph.offsets, (h_graph.n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_graph.edges, h_graph.m * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_graph.offsets, h_graph.offsets, (h_graph.n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_graph.edges, h_graph.edges, h_graph.m * sizeof(int), cudaMemcpyHostToDevice));

    int *d_degrees, *d_colors, *d_saturation, *d_uncolored_neighbors, *d_two_hop, *d_priority;
    float *d_clustering;
    bool *d_colored;

    CUDA_CHECK(cudaMalloc(&d_degrees, h_graph.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colors, h_graph.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_saturation, h_graph.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_uncolored_neighbors, h_graph.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_two_hop, h_graph.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_priority, h_graph.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_clustering, h_graph.n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_colored, h_graph.n * sizeof(bool)));

    CUDA_CHECK(cudaMemset(d_colors, -1, h_graph.n * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_colored, 0, h_graph.n * sizeof(bool)));

    // Precompute features
    int block_size = 256;
    int grid_size = (h_graph.n + block_size - 1) / block_size;

    compute_degrees<<<grid_size, block_size>>>(d_graph, d_degrees);
    compute_clustering<<<grid_size, block_size>>>(d_graph, d_clustering);
    compute_two_hop<<<grid_size, block_size>>>(d_graph, d_two_hop);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timing setup
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    // Coloring loop
    int remaining = h_graph.n;
    int round = 0;
    while (remaining > 0) {
        coloring_kernel<<<grid_size, block_size>>>(
            d_graph, d_degrees, d_clustering, d_two_hop,
            d_colors, d_saturation, d_colored, d_priority,
            d_uncolored_neighbors, round
        );
        CUDA_CHECK(cudaDeviceSynchronize());

        int new_remaining;
        CUDA_CHECK(cudaMemcpy(&new_remaining, d_colored, sizeof(int), cudaMemcpyDeviceToHost));
        remaining = h_graph.n - new_remaining;
        round++;
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    std::cout << "TIME_MS " << milliseconds << std::endl;

    // Copy results back
    CUDA_CHECK(cudaMemcpy(colors.data(), d_colors, h_graph.n * sizeof(int), cudaMemcpyDeviceToHost));

    // Cleanup
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_graph.offsets));
    CUDA_CHECK(cudaFree(d_graph.edges));
    CUDA_CHECK(cudaFree(d_degrees));
    CUDA_CHECK(cudaFree(d_colors));
    CUDA_CHECK(cudaFree(d_saturation));
    CUDA_CHECK(cudaFree(d_uncolored_neighbors));
    CUDA_CHECK(cudaFree(d_two_hop));
    CUDA_CHECK(cudaFree(d_priority));
    CUDA_CHECK(cudaFree(d_clustering));
    CUDA_CHECK(cudaFree(d_colored));
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <input_file> <output_file>" << std::endl;
        return EXIT_FAILURE;
    }

    CSRGraph graph;
    read_graph(argv[1], graph);

    std::vector<int> colors;
    color_graph(graph, colors);
    write_output(argv[2], colors);

    delete[] graph.offsets;
    delete[] graph.edges;

    return EXIT_SUCCESS;
}
