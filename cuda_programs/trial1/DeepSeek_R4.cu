#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CUDA_CHECK(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char* file, int line) {
    if (code != cudaSuccess) {
        fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        exit(code);
    }
}

struct CSRGraph {
    int n, m;
    int *offsets, *edges;
};

__device__ int compute_saturation(int v, const int *colors, const int *offsets, const int *edges) {
    bool used[64] = {false};
    int sat = 0;
    for (int i = offsets[v]; i < offsets[v + 1]; ++i) {
        int u = edges[i];
        int c = colors[u];
        if (c != -1 && !used[c]) {
            used[c] = true;
            ++sat;
        }
    }
    return sat;
}

__device__ int compute_uncolored(int v, const int *colors, const int *offsets, const int *edges) {
    int unc = 0;
    for (int i = offsets[v]; i < offsets[v + 1]; ++i)
        if (colors[edges[i]] == -1) ++unc;
    return unc;
}

__device__ float compute_clustering(int v, const int *offsets, const int *edges) {
    int triangles = 0;
    int degree = offsets[v + 1] - offsets[v];
    if (degree < 2) return 0.0f;

    for (int i = offsets[v]; i < offsets[v + 1]; ++i) {
        int u = edges[i];
        for (int j = offsets[v]; j < i; ++j) {
            int w = edges[j];
            // Check if u and w are connected
            for (int k = offsets[u]; k < offsets[u + 1]; ++k)
                if (edges[k] == w) { ++triangles; break; }
        }
    }
    return (2.0f * triangles) / (degree * (degree - 1));
}

__device__ int compute_two_hop(int v, const int *offsets, const int *edges, bool *visited) {
    int count = 0;
    int degree = offsets[v + 1] - offsets[v];
    
    // Mark direct neighbors
    for (int i = offsets[v]; i < offsets[v + 1]; ++i)
        visited[edges[i]] = true;

    // Count two-hop neighbors (excluding direct and self)
    for (int i = offsets[v]; i < offsets[v + 1]; ++i) {
        int u = edges[i];
        for (int j = offsets[u]; j < offsets[u + 1]; ++j) {
            int w = edges[j];
            if (w != v && !visited[w]) {
                visited[w] = true;
                ++count;
            }
        }
    }

    // Reset visited
    for (int i = offsets[v]; i < offsets[v + 1]; ++i)
        visited[edges[i]] = false;
    for (int i = offsets[v]; i < offsets[v + 1]; ++i) {
        int u = edges[i];
        for (int j = offsets[u]; j < offsets[u + 1]; ++j)
            visited[edges[j]] = false;
    }
    return count;
}

__global__ void coloring_kernel(int n, const int *offsets, const int *edges, 
                               int *colors, bool *modified, bool *visited) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || colors[v] != -1) return;

    int degree = offsets[v + 1] - offsets[v];
    int saturation = compute_saturation(v, colors, offsets, edges);
    int uncolored = compute_uncolored(v, colors, offsets, edges);
    float clustering = compute_clustering(v, offsets, edges);
    int two_hop = compute_two_hop(v, offsets, edges, visited);

    float score = 1.2f * saturation + 1.0f * degree + 0.8f * uncolored - 0.3f * two_hop;
    float max_score = score;
    bool is_max = true;

    // Check against uncolored neighbors
    for (int i = offsets[v]; i < offsets[v + 1]; ++i) {
        int u = edges[i];
        if (colors[u] == -1) {
            int u_deg = offsets[u + 1] - offsets[u];
            int u_sat = compute_saturation(u, colors, offsets, edges);
            int u_unc = compute_uncolored(u, colors, offsets, edges);
            float u_clust = compute_clustering(u, offsets, edges);
            int u_two_hop = compute_two_hop(u, offsets, edges, visited);
            float u_score = 1.2f * u_sat + 1.0f * u_deg + 0.8f * u_unc - 0.3f * u_two_hop;

            if (u_score > max_score) {
                max_score = u_score;
                is_max = false;
                break;
            } else if (u_score == max_score) {
                // Tie-breaking: sum(sat+deg) -> uncolored -> vertex_id
                if ((u_sat + u_deg) > (saturation + degree)) {
                    is_max = false;
                    break;
                } else if ((u_sat + u_deg) == (saturation + degree) && u_unc > uncolored) {
                    is_max = false;
                    break;
                } else if ((u_sat + u_deg) == (saturation + degree) && u_unc == uncolored && u < v) {
                    is_max = false;
                    break;
                }
            }
        }
    }

    if (is_max) {
        // Find smallest valid color
        bool used[64] = {false};
        for (int i = offsets[v]; i < offsets[v + 1]; ++i) {
            int c = colors[edges[i]];
            if (c != -1) used[c] = true;
        }
        int c = 0;
        while (used[c]) ++c;
        colors[v] = c;
        *modified = true;
    }
}

void color_graph(CSRGraph &g, int *h_colors) {
    int *d_offsets, *d_edges, *d_colors;
    bool *d_modified, *d_visited;

    CUDA_CHECK(cudaMalloc(&d_offsets, (g.n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_edges, g.m * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colors, g.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_modified, sizeof(bool)));
    CUDA_CHECK(cudaMalloc(&d_visited, g.n * sizeof(bool)));

    CUDA_CHECK(cudaMemcpy(d_offsets, g.offsets, (g.n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_edges, g.edges, g.m * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_colors, -1, g.n * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_visited, 0, g.n * sizeof(bool)));

    dim3 block(256);
    dim3 grid((g.n + block.x - 1) / block.x);

    bool modified = true;
    int iterations = 0;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    while (modified && iterations < 100) {
        modified = false;
        CUDA_CHECK(cudaMemcpy(d_modified, &modified, sizeof(bool), cudaMemcpyHostToDevice));
        coloring_kernel<<<grid, block>>>(g.n, d_offsets, d_edges, d_colors, d_modified, d_visited);
        CUDA_CHECK(cudaMemcpy(&modified, d_modified, sizeof(bool), cudaMemcpyDeviceToHost));
        ++iterations;
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("TIME_MS %.3f\n", ms);

    CUDA_CHECK(cudaMemcpy(h_colors, d_colors, g.n * sizeof(int), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_offsets));
    CUDA_CHECK(cudaFree(d_edges));
    CUDA_CHECK(cudaFree(d_colors));
    CUDA_CHECK(cudaFree(d_modified));
    CUDA_CHECK(cudaFree(d_visited));
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input_file> <output_file>\n", argv[0]);
        return 1;
    }

    FILE *fin = fopen(argv[1], "r");
    if (!fin) {
        perror("Cannot open input file");
        return 1;
    }

    int n, m;
    fscanf(fin, "%d %d", &n, &m);
    std::vector<std::pair<int, int>> edges(m);
    for (int i = 0; i < m; ++i)
        fscanf(fin, "%d %d", &edges[i].first, &edges[i].second);
    fclose(fin);

    // Build CSR graph
    CSRGraph g;
    g.n = n;
    g.m = m;
    g.offsets = new int[n + 1];
    g.edges = new int[m];

    std::vector<int> degree(n, 0);
    for (const auto &e : edges) {
        ++degree[e.first];
        ++degree[e.second];
    }

    g.offsets[0] = 0;
    for (int i = 1; i <= n; ++i)
        g.offsets[i] = g.offsets[i - 1] + degree[i - 1];

    std::vector<int> pos(n, 0);
    for (const auto &e : edges) {
        int u = e.first, v = e.second;
        g.edges[g.offsets[u] + pos[u]++] = v;
        g.edges[g.offsets[v] + pos[v]++] = u;
    }

    int *colors = new int[n];
    color_graph(g, colors);

    FILE *fout = fopen(argv[2], "w");
    if (!fout) {
        perror("Cannot open output file");
        return 1;
    }

    for (int i = 0; i < n; ++i)
        fprintf(fout, "%d\n", colors[i]);
    fclose(fout);

    delete[] g.offsets;
    delete[] g.edges;
    delete[] colors;
    return 0;
}
