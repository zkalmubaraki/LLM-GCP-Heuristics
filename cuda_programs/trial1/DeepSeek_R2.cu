#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <thrust/scan.h>
#include <thrust/execution_policy.h>

#define CUDA_CHECK(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        exit(code);
    }
}

struct Graph {
    int n, m;
    int *row_ptr, *col_idx;
    int *degree;
    float *clustering_coeff;
};

__global__ void compute_features_kernel(int n, int *row_ptr, int *col_idx, int *degree, 
                                      float *clustering_coeff) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;

    int start = row_ptr[v], end = row_ptr[v+1];
    degree[v] = end - start;

    // Compute clustering coefficient
    int triangles = 0;
    for (int i = start; i < end; ++i) {
        int u = col_idx[i];
        int u_start = row_ptr[u], u_end = row_ptr[u+1];
        // Count common neighbors between v and u
        int j = start, k = u_start;
        while (j < end && k < u_end) {
            if (col_idx[j] == col_idx[k]) { triangles++; j++; k++; }
            else if (col_idx[j] < col_idx[k]) j++;
            else k++;
        }
    }
    int possible = degree[v] * (degree[v] - 1) / 2;
    clustering_coeff[v] = (possible > 0) ? (float)triangles / possible : 0.0f;
}

__global__ void coloring_kernel(int n, int *row_ptr, int *col_idx, int *degree, 
                               float *clustering_coeff, int *colors, int *saturation,
                               int *uncolored, bool *active, float *scores) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || !active[v]) return;

    // Compute score (Clustering-Aware heuristic)
    scores[v] = 2 * clustering_coeff[v] * degree[v] + saturation[v];

    // Find local maximum
    bool is_max = true;
    float my_score = scores[v];
    for (int i = row_ptr[v]; i < row_ptr[v+1]; ++i) {
        int u = col_idx[i];
        if (!active[u]) continue;
        if (scores[u] > my_score || 
           (scores[u] == my_score && 
           (uncolored[u] > uncolored[v] || 
           (uncolored[u] == uncolored[v] && degree[u] > degree[v]) ||
           (degree[u] == degree[v] && u < v)))) {
            is_max = false;
            break;
        }
    }

    if (is_max) {
        // Find minimum available color
        bool used[64] = {false}; // Assuming max degree < 64 for simplicity
        for (int i = row_ptr[v]; i < row_ptr[v+1]; ++i) {
            int u = col_idx[i];
            if (colors[u] != -1) used[colors[u]] = true;
        }
        int c;
        for (c = 0; c < 64; ++c) if (!used[c]) break;
        colors[v] = c;
        active[v] = false;

        // Update neighbors' saturation and uncolored counts
        for (int i = row_ptr[v]; i < row_ptr[v+1]; ++i) {
            int u = col_idx[i];
            atomicAdd(&saturation[u], 1);
            atomicSub(&uncolored[u], 1);
        }
    }
}

void read_graph(const char *filename, Graph &graph) {
    FILE *file = fopen(filename, "r");
    if (!file) { perror("File open failed"); exit(1); }

    fscanf(file, "%d %d", &graph.n, &graph.m);
    int *edges = (int*)malloc(2 * graph.m * sizeof(int));

    for (int i = 0; i < graph.m; ++i) {
        fscanf(file, "%d %d", &edges[2*i], &edges[2*i+1]);
    }
    fclose(file);

    // Convert edge list to CSR
    int *degree = (int*)calloc(graph.n, sizeof(int));
    for (int i = 0; i < 2*graph.m; ++i) degree[edges[i]]++;

    graph.row_ptr = (int*)malloc((graph.n+1)*sizeof(int));
    graph.row_ptr[0] = 0;
    for (int i = 0; i < graph.n; ++i) {
        graph.row_ptr[i+1] = graph.row_ptr[i] + degree[i];
        degree[i] = 0; // Reset for building col_idx
    }

    graph.col_idx = (int*)malloc(2*graph.m*sizeof(int));
    for (int i = 0; i < graph.m; ++i) {
        int u = edges[2*i], v = edges[2*i+1];
        graph.col_idx[graph.row_ptr[u] + degree[u]++] = v;
        graph.col_idx[graph.row_ptr[v] + degree[v]++] = u;
    }
    free(edges);

    CUDA_CHECK(cudaMalloc(&graph.degree, graph.n*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&graph.clustering_coeff, graph.n*sizeof(float)));
}

void write_colors(const char *filename, int *colors, int n) {
    FILE *file = fopen(filename, "w");
    if (!file) { perror("File open failed"); exit(1); }
    for (int i = 0; i < n; ++i) fprintf(file, "%d\n", colors[i]);
    fclose(file);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        printf("Usage: %s <input_file> <output_file>\n", argv[0]);
        return 1;
    }

    Graph graph;
    read_graph(argv[1], graph);

    // Allocate device memory
    int *d_row_ptr, *d_col_idx, *d_colors, *d_saturation, *d_uncolored;
    float *d_clustering_coeff, *d_scores;
    bool *d_active;

    CUDA_CHECK(cudaMalloc(&d_row_ptr, (graph.n+1)*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col_idx, 2*graph.m*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colors, graph.n*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_saturation, graph.n*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_uncolored, graph.n*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_scores, graph.n*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_active, graph.n*sizeof(bool)));

    // Copy CSR to device
    CUDA_CHECK(cudaMemcpy(d_row_ptr, graph.row_ptr, (graph.n+1)*sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_idx, graph.col_idx, 2*graph.m*sizeof(int), cudaMemcpyHostToDevice));

    // Initialize device arrays
    int block_size = 256;
    int grid_size = (graph.n + block_size - 1) / block_size;

    compute_features_kernel<<<grid_size, block_size>>>(graph.n, d_row_ptr, d_col_idx, 
                                                     graph.degree, graph.clustering_coeff);

    CUDA_CHECK(cudaMemset(d_colors, -1, graph.n*sizeof(int)));
    CUDA_CHECK(cudaMemset(d_saturation, 0, graph.n*sizeof(int)));
    cudaMemcpy(d_uncolored, graph.degree, graph.n*sizeof(int), cudaMemcpyDeviceToDevice);
    CUDA_CHECK(cudaMemset(d_active, true, graph.n*sizeof(bool)));

    // Coloring loop
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    bool *d_has_active;
    CUDA_CHECK(cudaMalloc(&d_has_active, sizeof(bool)));
    bool h_has_active = true;

    while (h_has_active) {
        h_has_active = false;
        CUDA_CHECK(cudaMemset(d_has_active, false, sizeof(bool)));

        coloring_kernel<<<grid_size, block_size>>>(graph.n, d_row_ptr, d_col_idx, graph.degree,
                                                 graph.clustering_coeff, d_colors, d_saturation,
                                                 d_uncolored, d_active, d_scores);

        CUDA_CHECK(cudaMemcpy(&h_has_active, d_has_active, sizeof(bool), cudaMemcpyDeviceToHost));
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("TIME_MS %.3f\n", ms);

    // Copy results back
    int *colors = (int*)malloc(graph.n*sizeof(int));
    CUDA_CHECK(cudaMemcpy(colors, d_colors, graph.n*sizeof(int), cudaMemcpyDeviceToHost));
    write_colors(argv[2], colors, graph.n);

    // Cleanup
    free(colors);
    free(graph.row_ptr);
    free(graph.col_idx);
    CUDA_CHECK(cudaFree(d_row_ptr));
    CUDA_CHECK(cudaFree(d_col_idx));
    CUDA_CHECK(cudaFree(d_colors));
    CUDA_CHECK(cudaFree(d_saturation));
    CUDA_CHECK(cudaFree(d_uncolored));
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_active));
    CUDA_CHECK(cudaFree(graph.degree));
    CUDA_CHECK(cudaFree(graph.clustering_coeff));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return 0;
}
