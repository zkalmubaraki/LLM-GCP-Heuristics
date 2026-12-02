#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/scan.h>
#include <thrust/count.h>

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

__global__ void compute_clustering(
    const int* offsets, const int* edges, int n, float* clustering
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;

    int start = offsets[v], end = offsets[v+1];
    int degree = end - start;
    if (degree < 2) {
        clustering[v] = 0.0f;
        return;
    }

    int triangles = 0;
    for (int i = start; i < end; ++i) {
        int u = edges[i];
        int u_start = offsets[u], u_end = offsets[u+1];
        
        // Count common neighbors between v and u
        int j = start, k = u_start;
        while (j < end && k < u_end) {
            if (edges[j] == edges[k]) {
                triangles++;
                j++;
                k++;
            } else if (edges[j] < edges[k]) {
                j++;
            } else {
                k++;
            }
        }
    }

    clustering[v] = (2.0f * triangles) / (degree * (degree - 1));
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

    // Sort edges to help with clustering computation
    std::sort(edge_list.begin(), edge_list.end());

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
    graph.clustering = thrust::device_vector<float>(n);

    // Compute clustering coefficients
    const int block_size = 256;
    int grid_size = (n + block_size - 1) / block_size;
    compute_clustering<<<grid_size, block_size>>>(
        thrust::raw_pointer_cast(graph.offsets.data()),
        thrust::raw_pointer_cast(graph.edges.data()),
        n,
        thrust::raw_pointer_cast(graph.clustering.data())
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    return graph;
}

__global__ void compute_two_hop(
    const int* offsets, const int* edges, int n, int* two_hop
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;

    bool* visited = new bool[n];
    for (int i = 0; i < n; ++i) visited[i] = false;
    visited[v] = true;

    int count = 0;
    int start = offsets[v], end = offsets[v+1];
    
    // Mark direct neighbors
    for (int i = start; i < end; ++i) {
        visited[edges[i]] = true;
    }

    // Count two-hop neighbors
    for (int i = start; i < end; ++i) {
        int u = edges[i];
        int u_start = offsets[u], u_end = offsets[u+1];
        for (int j = u_start; j < u_end; ++j) {
            int w = edges[j];
            if (!visited[w]) {
                visited[w] = true;
                count++;
            }
        }
    }

    two_hop[v] = count;
    delete[] visited;
}

__global__ void compute_colors(
    const int* offsets, const int* edges, const float* clustering, const int* two_hop,
    int n, int* colors, int* saturation, int* uncolored, bool* active, bool* changed
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || !active[v]) return;

    // Compute saturation and uncolored counts
    int sat = 0, uncol = 0;
    int start = offsets[v], end = offsets[v+1];
    bool used[256] = {false}; // Increased color limit
    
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

    // Compute degree and two-hop neighbors if needed
    int degree = end - start;

    // Compute priority score
    float score = 5.0f * sat + 3.0f * degree + 1.5f * uncol + 0.8f * clustering[v] + 0.3f * two_hop[v];

    // Check if local maximum
    bool is_max = true;
    for (int i = start; i < end && is_max; ++i) {
        int u = edges[i];
        if (active[u] && u != v) {
            int u_start = offsets[u], u_end = offsets[u+1];
            int u_degree = u_end - u_start;
            float u_score = 5.0f * saturation[u] + 3.0f * u_degree + 1.5f * uncolored[u] + 
                           0.8f * clustering[u] + 0.3f * two_hop[u];
            
            // Tie-breaking
            if (u_score > score) {
                is_max = false;
            } else if (u_score == score) {
                if (saturation[u] > sat) {
                    is_max = false;
                } else if (saturation[u] == sat) {
                    if (u_degree > degree) {
                        is_max = false;
                    } else if (u_degree == degree) {
                        if (uncolored[u] > uncol) {
                            is_max = false;
                        } else if (uncolored[u] == uncol) {
                            if (clustering[u] > clustering[v]) {
                                is_max = false;
                            } else if (clustering[u] == clustering[v]) {
                                if (two_hop[u] > two_hop[v]) {
                                    is_max = false;
                                } else if (two_hop[u] == two_hop[v] && u > v) {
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
        while (color < 256 && used[color]) color++;
        if (color < 256) {
            colors[v] = color;
            active[v] = false;
            *changed = true;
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
    thrust::device_vector<bool> active(graph.n, true);
    thrust::device_vector<int> two_hop(graph.n, 0);
    
    bool changed;
    bool* d_changed;
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(bool)));

    const int block_size = 256;
    int grid_size = (graph.n + block_size - 1) / block_size;

    // Precompute two-hop neighbors
    compute_two_hop<<<grid_size, block_size>>>(
        thrust::raw_pointer_cast(graph.offsets.data()),
        thrust::raw_pointer_cast(graph.edges.data()),
        graph.n,
        thrust::raw_pointer_cast(two_hop.data())
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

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
            thrust::raw_pointer_cast(graph.clustering.data()),
            thrust::raw_pointer_cast(two_hop.data()),
            graph.n,
            thrust::raw_pointer_cast(colors.data()),
            thrust::raw_pointer_cast(saturation.data()),
            thrust::raw_pointer_cast(uncolored.data()),
            thrust::raw_pointer_cast(active.data()),
            d_changed
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        
        CUDA_CHECK(cudaMemcpy(&changed, d_changed, sizeof(bool), cudaMemcpyDeviceToHost));
    } while (changed && round++ < 1000); // Safety limit

    // Ensure all vertices are colored
    thrust::device_vector<int> remaining(graph.n);
    thrust::count(active.begin(), active.end(), true);
    if (thrust::count(active.begin(), active.end(), true) > 0) {
        // Fallback: sequential coloring for any remaining vertices
        for (int v = 0; v < graph.n; ++v) {
            if (colors[v] == -1) {
                // Find minimal available color
                bool used[256] = {false};
                int start = graph.offsets[v], end = graph.offsets[v+1];
                for (int i = start; i < end; ++i) {
                    int u = graph.edges[i];
                    if (colors[u] != -1) {
                        used[colors[u]] = true;
                    }
                }
                int color = 0;
                while (color < 256 && used[color]) color++;
                colors[v] = color < 256 ? color : 0;
            }
        }
    }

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
