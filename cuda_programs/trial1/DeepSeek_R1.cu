#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/scan.h>

#define CUDA_CHECK(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
}

struct CSRGraph {
    int n, m;
    thrust::device_vector<int> offsets, edges;
};

CSRGraph read_graph(const char* filename) {
    FILE* file = fopen(filename, "r");
    if (!file) {
        fprintf(stderr, "Failed to open input file\n");
        exit(1);
    }

    int n, m;
    fscanf(file, "%d %d", &n, &m);
    std::vector<std::pair<int, int>> edge_list(m);
    for (int i = 0; i < m; ++i) {
        int u, v;
        fscanf(file, "%d %d", &u, &v);
        edge_list[i] = {u, v};
    }
    fclose(file);

    // Build CSR
    std::vector<int> offsets(n+1, 0), edges(2*m);
    for (const auto& e : edge_list) {
        offsets[e.first+1]++;
        offsets[e.second+1]++;
    }
    for (int i = 1; i <= n; ++i) {
        offsets[i] += offsets[i-1];
    }
    std::vector<int> pos = offsets;
    for (const auto& e : edge_list) {
        edges[pos[e.first]++] = e.second;
        edges[pos[e.second]++] = e.first;
    }

    CSRGraph graph;
    graph.n = n;
    graph.m = m;
    graph.offsets = thrust::device_vector<int>(offsets.begin(), offsets.end());
    graph.edges = thrust::device_vector<int>(edges.begin(), edges.end());
    return graph;
}

__global__ void compute_colors(
    const int* offsets, const int* edges, int n, 
    int* colors, int* saturation, int* uncolored,
    bool* active, bool* changed, int round
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || !active[v]) return;

    // Compute saturation and uncolored counts
    int sat = 0, uncol = 0;
    int start = offsets[v], end = offsets[v+1];
    bool used[64] = {false}; // Assumes <= 64 colors
    
    for (int i = start; i < end; ++i) {
        int u = edges[i];
        if (colors[u] != -1) {
            if (!used[colors[u]]) {
                used[colors[u]] = true;
                sat++;
            }
        } else {
            uncol++;
        }
    }

    saturation[v] = sat;
    uncolored[v] = uncol;

    // Compute priority score (DDS heuristic)
    float score = 2.0f * sat + 1.5f * (end - start);

    // Check if local maximum
    bool is_max = true;
    for (int i = start; i < end && is_max; ++i) {
        int u = edges[i];
        if (active[u] && u != v) {
            int u_start = offsets[u], u_end = offsets[u+1];
            float u_score = 2.0f * saturation[u] + 1.5f * (u_end - u_start);
            
            // Tie-breaking: saturation -> degree -> uncolored -> vertex_id
            if (u_score > score || 
                (u_score == score && (
                    saturation[u] > sat || 
                    (saturation[u] == sat && (u_end - u_start) > (end - start)) ||
                    ((u_end - u_start) == (end - start) && uncolored[u] > uncol) ||
                    (uncolored[u] == uncol && u > v)
                ))
            ) {
                is_max = false;
            }
        }
    }

    if (is_max) {
        // Find smallest available color
        int color = 0;
        while (used[color]) color++;
        colors[v] = color;
        active[v] = false;
        *changed = true;
    }
}

void write_output(const char* filename, const thrust::device_vector<int>& colors) {
    FILE* file = fopen(filename, "w");
    if (!file) {
        fprintf(stderr, "Failed to open output file\n");
        exit(1);
    }
    for (int i = 0; i < colors.size(); ++i) {
        fprintf(file, "%d\n", colors[i]);
    }
    fclose(file);
}

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input_file> <output_file>\n", argv[0]);
        return 1;
    }

    CSRGraph graph = read_graph(argv[1]);
    thrust::device_vector<int> colors(graph.n, -1);
    thrust::device_vector<int> saturation(graph.n, 0);
    thrust::device_vector<int> uncolored(graph.n, 0);
    thrust::device_vector<bool> active(graph.n, true);
    
    bool changed;
    bool* d_changed;
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(bool)));

    const int block_size = 256;
    int grid_size = (graph.n + block_size - 1) / block_size;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    int round = 0;
    do {
        changed = false;
        CUDA_CHECK(cudaMemcpy(d_changed, &changed, sizeof(bool), cudaMemcpyHostToDevice));
        
        compute_colors<<<grid_size, block_size>>>(
            thrust::raw_pointer_cast(graph.offsets.data()),
            thrust::raw_pointer_cast(graph.edges.data()),
            graph.n,
            thrust::raw_pointer_cast(colors.data()),
            thrust::raw_pointer_cast(saturation.data()),
            thrust::raw_pointer_cast(uncolored.data()),
            thrust::raw_pointer_cast(active.data()),
            d_changed,
            round++
        );
        CUDA_CHECK(cudaGetLastError());
        
        CUDA_CHECK(cudaMemcpy(&changed, d_changed, sizeof(bool), cudaMemcpyDeviceToHost));
    } while (changed);

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("TIME_MS %.3f\n", ms);

    write_output(argv[2], colors);

    CUDA_CHECK(cudaFree(d_changed));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return 0;
}
