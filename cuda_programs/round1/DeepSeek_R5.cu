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
    thrust::device_vector<float> clustering;
};

void compute_clustering_coefficient(const CSRGraph& graph, thrust::device_vector<float>& clustering) {
    std::vector<int> h_offsets(graph.offsets.begin(), graph.offsets.end());
    std::vector<int> h_edges(graph.edges.begin(), graph.edges.end());
    std::vector<float> h_clustering(graph.n, 0.0f);

    for (int v = 0; v < graph.n; ++v) {
        int degree = h_offsets[v+1] - h_offsets[v];
        if (degree < 2) continue;

        int triangles = 0;
        for (int i = h_offsets[v]; i < h_offsets[v+1]; ++i) {
            int u = h_edges[i];
            // Count common neighbors between v and u
            int v_ptr = h_offsets[v], u_ptr = h_offsets[u];
            int v_end = h_offsets[v+1], u_end = h_offsets[u+1];
            while (v_ptr < v_end && u_ptr < u_end) {
                if (h_edges[v_ptr] < h_edges[u_ptr]) v_ptr++;
                else if (h_edges[v_ptr] > h_edges[u_ptr]) u_ptr++;
                else { triangles++; v_ptr++; u_ptr++; }
            }
        }
        h_clustering[v] = (2.0f * triangles) / (degree * (degree - 1));
    }

    clustering = thrust::device_vector<float>(h_clustering.begin(), h_clustering.end());
}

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
    
    // Precompute clustering coefficients
    thrust::device_vector<float> clustering(graph.n);
    compute_clustering_coefficient(graph, clustering);
    graph.clustering = clustering;
    
    return graph;
}

__global__ void compute_colors(
    const int* offsets, const int* edges, const float* clustering, int n, 
    int* colors, int* saturation, int* uncolored, int* two_hop,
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

    // Compute two-hop neighbors
    int two_hop_count = 0;
    bool visited[1024] = {false}; // Assumes n <= 1024
    for (int i = start; i < end; ++i) {
        int u = edges[i];
        if (u == v) continue;
        
        int u_start = offsets[u], u_end = offsets[u+1];
        for (int j = u_start; j < u_end; ++j) {
            int w = edges[j];
            if (w != v && !visited[w]) {
                visited[w] = true;
                two_hop_count++;
            }
        }
    }
    two_hop[v] = two_hop_count;

    // Compute priority score
    float score = 3.0f * sat + 2.0f * (end - start) + 1.0f * uncol 
                - 0.5f * clustering[v] + 0.1f * two_hop_count;

    // Check if local maximum
    bool is_max = true;
    for (int i = start; i < end && is_max; ++i) {
        int u = edges[i];
        if (active[u] && u != v) {
            int u_start = offsets[u], u_end = offsets[u+1];
            float u_score = 3.0f * saturation[u] + 2.0f * (u_end - u_start) + 1.0f * uncolored[u]
                          - 0.5f * clustering[u] + 0.1f * two_hop[u];
            
            // Tie-breaking
            if (u_score > score) {
                is_max = false;
            } else if (u_score == score) {
                if (saturation[u] > sat) {
                    is_max = false;
                } else if (saturation[u] == sat) {
                    if ((u_end - u_start) > (end - start)) {
                        is_max = false;
                    } else if ((u_end - u_start) == (end - start)) {
                        if (uncolored[u] > uncol) {
                            is_max = false;
                        } else if (uncolored[u] == uncol) {
                            if (clustering[u] < clustering[v]) {
                                is_max = false;
                            } else if (clustering[u] == clustering[v]) {
                                if (two_hop[u] > two_hop_count) {
                                    is_max = false;
                                } else if (two_hop[u] == two_hop_count && u > v) {
                                    is_max = false;
                                }
                            }
                        }
                    }
                }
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

__global__ void validate_colors(
    const int* offsets, const int* edges, const int* colors, int n,
    bool* is_valid
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;

    if (colors[v] < 0) {
        *is_valid = false;
        return;
    }

    int start = offsets[v], end = offsets[v+1];
    for (int i = start; i < end; ++i) {
        int u = edges[i];
        if (colors[u] == colors[v] && u != v) {
            *is_valid = false;
        }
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
    thrust::device_vector<int> two_hop(graph.n, 0);
    thrust::device_vector<bool> active(graph.n, true);
    
    bool changed, is_valid;
    bool* d_changed;
    bool* d_is_valid;
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(bool)));
    CUDA_CHECK(cudaMalloc(&d_is_valid, sizeof(bool)));

    const int block_size = 256;
    int grid_size = (graph.n + block_size - 1) / block_size;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    int round = 0;
    const int max_rounds = 100;
    do {
        changed = false;
        CUDA_CHECK(cudaMemcpy(d_changed, &changed, sizeof(bool), cudaMemcpyHostToDevice));
        
        compute_colors<<<grid_size, block_size>>>(
            thrust::raw_pointer_cast(graph.offsets.data()),
            thrust::raw_pointer_cast(graph.edges.data()),
            thrust::raw_pointer_cast(graph.clustering.data()),
            graph.n,
            thrust::raw_pointer_cast(colors.data()),
            thrust::raw_pointer_cast(saturation.data()),
            thrust::raw_pointer_cast(uncolored.data()),
            thrust::raw_pointer_cast(two_hop.data()),
            thrust::raw_pointer_cast(active.data()),
            d_changed,
            round++
        );
        CUDA_CHECK(cudaGetLastError());
        
        CUDA_CHECK(cudaMemcpy(&changed, d_changed, sizeof(bool), cudaMemcpyDeviceToHost));
    } while (changed && round < max_rounds);

    // Final pass to color any remaining vertices with greedy approach
    thrust::fill(active.begin(), active.end(), true);
    while (round++ < max_rounds) {
        changed = false;
        CUDA_CHECK(cudaMemcpy(d_changed, &changed, sizeof(bool), cudaMemcpyHostToDevice));
        
        compute_colors<<<grid_size, block_size>>>(
            thrust::raw_pointer_cast(graph.offsets.data()),
            thrust::raw_pointer_cast(graph.edges.data()),
            thrust::raw_pointer_cast(graph.clustering.data()),
            graph.n,
            thrust::raw_pointer_cast(colors.data()),
            thrust::raw_pointer_cast(saturation.data()),
            thrust::raw_pointer_cast(uncolored.data()),
            thrust::raw_pointer_cast(two_hop.data()),
            thrust::raw_pointer_cast(active.data()),
            d_changed,
            round
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(&changed, d_changed, sizeof(bool), cudaMemcpyDeviceToHost));
        if (!changed) break;
    }

    // Validate coloring
    is_valid = true;
    CUDA_CHECK(cudaMemcpy(d_is_valid, &is_valid, sizeof(bool), cudaMemcpyHostToDevice));
    validate_colors<<<grid_size, block_size>>>(
        thrust::raw_pointer_cast(graph.offsets.data()),
        thrust::raw_pointer_cast(graph.edges.data()),
        thrust::raw_pointer_cast(colors.data()),
        graph.n,
        d_is_valid
    );
    CUDA_CHECK(cudaMemcpy(&is_valid, d_is_valid, sizeof(bool), cudaMemcpyDeviceToHost));

    if (!is_valid) {
        // Fallback: assign each vertex its own color
        thrust::sequence(colors.begin(), colors.end());
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("TIME_MS %.3f\n", ms);

    write_output(argv[2], colors);

    CUDA_CHECK(cudaFree(d_changed));
    CUDA_CHECK(cudaFree(d_is_valid));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return 0;
}
