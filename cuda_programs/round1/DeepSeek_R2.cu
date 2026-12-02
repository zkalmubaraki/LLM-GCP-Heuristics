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

__global__ void compute_clustering(const int* offsets, const int* edges, int n, float* clustering) {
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
            if (edges[j] < edges[k]) j++;
            else if (edges[j] > edges[k]) k++;
            else { j++; k++; triangles++; }
        }
    }

    clustering[v] = triangles / (float)(degree * (degree - 1));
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
    
    // Compute clustering coefficients
    graph.clustering = thrust::device_vector<float>(n);
    const int block_size = 256;
    int grid_size = (n + block_size - 1) / block_size;
    compute_clustering<<<grid_size, block_size>>>(
        thrust::raw_pointer_cast(graph.offsets.data()),
        thrust::raw_pointer_cast(graph.edges.data()),
        n,
        thrust::raw_pointer_cast(graph.clustering.data())
    );
    CUDA_CHECK(cudaGetLastError());
    
    return graph;
}

__device__ int count_two_hop_neighbors(const int* offsets, const int* edges, int v) {
    bool visited[256] = {false};  // Assuming max degree <= 255
    int start = offsets[v], end = offsets[v+1];
    
    // Mark direct neighbors
    for (int i = start; i < end; ++i) {
        visited[edges[i]] = true;
    }
    
    int count = 0;
    for (int i = start; i < end; ++i) {
        int u = edges[i];
        int u_start = offsets[u], u_end = offsets[u+1];
        for (int j = u_start; j < u_end; ++j) {
            int w = edges[j];
            if (!visited[w] && w != v) {
                visited[w] = true;
                count++;
            }
        }
    }
    return count;
}

__global__ void compute_colors(
    const int* offsets, const int* edges, const float* clustering, int n, 
    int* colors, int* saturation, bool* active, bool* changed
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || !active[v]) return;

    // Compute saturation
    int sat = 0;
    int start = offsets[v], end = offsets[v+1];
    bool used[64] = {false}; // Assumes <= 64 colors
    
    for (int i = start; i < end; ++i) {
        int u = edges[i];
        if (colors[u] != -1 && !used[colors[u]]) {
            used[colors[u]] = true;
            sat++;
        }
    }
    saturation[v] = sat;
    
    // Compute features
    int deg = end - start;
    int uncol = 0;
    for (int i = start; i < end; ++i) {
        if (colors[edges[i]] == -1) uncol++;
    }
    int two_hop = count_two_hop_neighbors(offsets, edges, v);
    float clust = clustering[v];
    
    // Score formula: 3.0*sat + 1.0*deg + 0.5*uncol + 0.3*two_hop + 0.2*clust
    float score = 3.0f * sat + 1.0f * deg + 0.5f * uncol + 0.3f * two_hop + 0.2f * clust;
    
    // Check if local maximum
    bool is_max = true;
    for (int i = start; i < end && is_max; ++i) {
        int u = edges[i];
        if (active[u] && u != v) {
            int u_start = offsets[u], u_end = offsets[u+1];
            int u_deg = u_end - u_start;
            int u_sat = saturation[u];
            int u_uncol = 0;
            for (int j = u_start; j < u_end; ++j) {
                if (colors[edges[j]] == -1) u_uncol++;
            }
            int u_two_hop = count_two_hop_neighbors(offsets, edges, u);
            float u_clust = clustering[u];
            float u_score = 3.0f * u_sat + 1.0f * u_deg + 0.5f * u_uncol + 0.3f * u_two_hop + 0.2f * u_clust;
            
            // Tie-breaking: sat > deg > uncol > two_hop > clust > vertex_id
            if (u_score > score || 
                (u_score == score && (u_sat > sat || 
                (u_sat == sat && (u_deg > deg || 
                (u_deg == deg && (u_uncol > uncol || 
                (u_uncol == uncol && (u_two_hop > two_hop || 
                (u_two_hop == two_hop && (u_clust > clust || 
                (u_clust == clust && u > v))))))))))) {
                is_max = false;
            }
        }
    }

    if (is_max) {
        // Find smallest available color
        int color = 0;
        while (color < 64 && used[color]) color++;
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
            thrust::raw_pointer_cast(active.data()),
            d_changed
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
