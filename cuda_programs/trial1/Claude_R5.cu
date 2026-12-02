#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

// Kernel for parallel graph coloring
__global__ void coloringKernel(
    const int* rowPtr, const int* colIdx, 
    int* colors, float* scores, int* changed,
    int n, int round)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    
    // Skip if already colored
    if (colors[v] >= 0) return;
    
    // Compute features
    int degree = rowPtr[v + 1] - rowPtr[v];
    int saturation = 0;
    int uncolored_neighbors = 0;
    int two_hop_neighbors = 0;
    float clustering_coefficient = 0.0f;
    
    // Count distinct colors in neighborhood and uncolored neighbors
    bool color_present[64] = {false};
    for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
        int u = colIdx[i];
        int c = colors[u];
        if (c >= 0 && c < 64) {
            color_present[c] = true;
        }
        if (c < 0) {
            uncolored_neighbors++;
        }
    }
    
    for (int i = 0; i < 64; i++) {
        if (color_present[i]) saturation++;
    }
    
    // Compute two-hop neighbors
    bool visited[1024] = {false};
    for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
        int u = colIdx[i];
        visited[u] = true;
    }
    
    for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
        int u = colIdx[i];
        for (int j = rowPtr[u]; j < rowPtr[u + 1]; j++) {
            int w = colIdx[j];
            if (w != v && !visited[w]) {
                two_hop_neighbors++;
                visited[w] = true;
            }
        }
    }
    
    // Compute clustering coefficient
    if (degree > 1) {
        int edges_in_neighborhood = 0;
        for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
            int u = colIdx[i];
            for (int j = rowPtr[u]; j < rowPtr[u + 1]; j++) {
                int w = colIdx[j];
                // Check if w is also a neighbor of v
                for (int k = rowPtr[v]; k < rowPtr[v + 1]; k++) {
                    if (colIdx[k] == w) {
                        edges_in_neighborhood++;
                        break;
                    }
                }
            }
        }
        clustering_coefficient = (float)edges_in_neighborhood / (degree * (degree - 1));
    }
    
    // Heuristic: Saturation-Degree-Uncolored (SDU)
    float score = 100.0f * saturation + 10.0f * degree + 5.0f * uncolored_neighbors 
                  + 0.1f * clustering_coefficient + 0.01f * two_hop_neighbors;
    
    scores[v] = score;
    
    // Check if local maximum
    bool is_max = true;
    for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
        int u = colIdx[i];
        if (colors[u] < 0) {  // uncolored neighbor
            if (scores[u] > score || 
                (scores[u] == score && u > v)) {  // tie-breaking
                is_max = false;
                break;
            }
        }
    }
    
    if (is_max) {
        // Find smallest valid color
        bool used[64] = {false};
        for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
            int u = colIdx[i];
            int c = colors[u];
            if (c >= 0 && c < 64) {
                used[c] = true;
            }
        }
        
        int color = 0;
        for (int c = 0; c < 64; c++) {
            if (!used[c]) {
                color = c;
                break;
            }
        }
        
        colors[v] = color;
        *changed = 1;
    }
}

void readGraph(const char* filename, int& n, int& m, 
               std::vector<int>& rowPtr, std::vector<int>& colIdx)
{
    FILE* f = fopen(filename, "r");
    if (!f) {
        fprintf(stderr, "Cannot open input file\n");
        exit(EXIT_FAILURE);
    }
    
    fscanf(f, "%d %d", &n, &m);
    
    std::vector<std::vector<int>> adj(n);
    for (int i = 0; i < m; i++) {
        int u, v;
        fscanf(f, "%d %d", &u, &v);
        adj[u].push_back(v);
        adj[v].push_back(u);
    }
    fclose(f);
    
    // Build CSR
    rowPtr.resize(n + 1);
    rowPtr[0] = 0;
    for (int i = 0; i < n; i++) {
        std::sort(adj[i].begin(), adj[i].end());
        adj[i].erase(std::unique(adj[i].begin(), adj[i].end()), adj[i].end());
        rowPtr[i + 1] = rowPtr[i] + adj[i].size();
    }
    
    colIdx.resize(rowPtr[n]);
    for (int i = 0; i < n; i++) {
        for (size_t j = 0; j < adj[i].size(); j++) {
            colIdx[rowPtr[i] + j] = adj[i][j];
        }
    }
}

int main(int argc, char** argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input_file> <output_file>\n", argv[0]);
        return EXIT_FAILURE;
    }
    
    int n, m;
    std::vector<int> h_rowPtr, h_colIdx;
    readGraph(argv[1], n, m, h_rowPtr, h_colIdx);
    
    // Allocate device memory
    int *d_rowPtr, *d_colIdx, *d_colors, *d_changed;
    float *d_scores;
    
    CUDA_CHECK(cudaMalloc(&d_rowPtr, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colIdx, h_colIdx.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colors, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_scores, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(int)));
    
    CUDA_CHECK(cudaMemcpy(d_rowPtr, h_rowPtr.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_colIdx, h_colIdx.data(), h_colIdx.size() * sizeof(int), cudaMemcpyHostToDevice));
    
    std::vector<int> h_colors(n, -1);
    CUDA_CHECK(cudaMemcpy(d_colors, h_colors.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    
    // Create events for timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    int blockSize = 256;
    int gridSize = (n + blockSize - 1) / blockSize;
    
    CUDA_CHECK(cudaEventRecord(start));
    
    int round = 0;
    int h_changed = 1;
    while (h_changed) {
        h_changed = 0;
        CUDA_CHECK(cudaMemcpy(d_changed, &h_changed, sizeof(int), cudaMemcpyHostToDevice));
        
        coloringKernel<<<gridSize, blockSize>>>(d_rowPtr, d_colIdx, d_colors, d_scores, d_changed, n, round);
        CUDA_CHECK(cudaGetLastError());
        
        CUDA_CHECK(cudaMemcpy(&h_changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
        round++;
    }
    
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    // Copy results back
    CUDA_CHECK(cudaMemcpy(h_colors.data(), d_colors, n * sizeof(int), cudaMemcpyDeviceToHost));
    
    // Write output
    FILE* out = fopen(argv[2], "w");
    for (int i = 0; i < n; i++) {
        fprintf(out, "%d\n", h_colors[i]);
    }
    fclose(out);
    
    printf("TIME_MS %.3f\n", milliseconds);
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_rowPtr));
    CUDA_CHECK(cudaFree(d_colIdx));
    CUDA_CHECK(cudaFree(d_colors));
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_changed));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return 0;
}
