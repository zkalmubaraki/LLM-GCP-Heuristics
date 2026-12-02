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
    int* colors, float* scores, bool* changed,
    int n, int m,
    float c1, float c2, float c3, float c4, float c5,
    float t1, float t2, float t3, float t4, float t5)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    
    if (colors[v] >= 0) return; // Already colored
    
    // Compute features for vertex v
    int degree = rowPtr[v + 1] - rowPtr[v];
    int saturation = 0;
    int uncolored_neighbors = 0;
    int two_hop_neighbors = 0;
    
    // Track seen colors for saturation
    bool seen_colors[64] = {false};
    int max_color_seen = 0;
    
    // First pass: compute saturation and uncolored neighbors
    for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
        int u = colIdx[i];
        int c = colors[u];
        if (c >= 0) {
            if (c < 64 && !seen_colors[c]) {
                seen_colors[c] = true;
                saturation++;
            }
            if (c > max_color_seen) max_color_seen = c;
        } else {
            uncolored_neighbors++;
        }
    }
    
    // Handle colors >= 64
    if (max_color_seen >= 64) {
        for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
            int u = colIdx[i];
            int c = colors[u];
            if (c >= 64) {
                bool found = false;
                for (int j = rowPtr[v]; j < rowPtr[v + 1]; j++) {
                    int w = colIdx[j];
                    if (colors[w] == c && w < u) {
                        found = true;
                        break;
                    }
                }
                if (!found) saturation++;
            }
        }
    }
    
    // Second pass: compute two-hop neighbors
    bool two_hop_seen[1024] = {false};
    for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
        int u = colIdx[i];
        for (int j = rowPtr[u]; j < rowPtr[u + 1]; j++) {
            int w = colIdx[j];
            if (w != v && w < 1024) {
                two_hop_seen[w] = true;
            }
        }
    }
    for (int i = 0; i < min(1024, n); i++) {
        if (two_hop_seen[i]) two_hop_neighbors++;
    }
    
    // Compute clustering coefficient
    float clustering = 0.0f;
    if (degree > 1) {
        int edges_among_neighbors = 0;
        for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
            int u = colIdx[i];
            for (int j = rowPtr[v]; j < rowPtr[v + 1]; j++) {
                int w = colIdx[j];
                if (u < w) {
                    // Check if edge (u,w) exists
                    for (int k = rowPtr[u]; k < rowPtr[u + 1]; k++) {
                        if (colIdx[k] == w) {
                            edges_among_neighbors++;
                            break;
                        }
                    }
                }
            }
        }
        clustering = (2.0f * edges_among_neighbors) / (degree * (degree - 1));
    }
    
    // Compute score
    float score = c1 * degree + c2 * saturation + c3 * uncolored_neighbors + 
                  c4 * clustering + c5 * two_hop_neighbors;
    
    // Compute tie-breaking score
    float tie_score = t1 * degree + t2 * saturation + t3 * uncolored_neighbors + 
                      t4 * clustering + t5 * two_hop_neighbors;
    
    scores[v] = score;
    
    // Check if local maximum
    bool is_max = true;
    for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
        int u = colIdx[i];
        if (colors[u] < 0) { // Uncolored neighbor
            float u_score = scores[u];
            if (u_score > score || (u_score == score && 
                (tie_score < scores[u] || (tie_score == scores[u] && v < u)))) {
                is_max = false;
                break;
            }
        }
    }
    
    if (is_max) {
        // Find smallest valid color
        bool forbidden[64] = {false};
        int max_forbidden = -1;
        
        for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
            int u = colIdx[i];
            int c = colors[u];
            if (c >= 0) {
                if (c < 64) {
                    forbidden[c] = true;
                }
                if (c > max_forbidden) max_forbidden = c;
            }
        }
        
        int color = 0;
        for (color = 0; color < 64; color++) {
            if (!forbidden[color]) break;
        }
        
        if (color >= 64 || max_forbidden >= 64) {
            color = max_forbidden + 1;
        }
        
        colors[v] = color;
        *changed = true;
    }
}

void graphColoring(const int* h_rowPtr, const int* h_colIdx, int* h_colors, 
                   int n, int m, float* kernel_time,
                   float c1, float c2, float c3, float c4, float c5,
                   float t1, float t2, float t3, float t4, float t5)
{
    int *d_rowPtr, *d_colIdx, *d_colors;
    float *d_scores;
    bool *d_changed, h_changed;
    
    CUDA_CHECK(cudaMalloc(&d_rowPtr, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colIdx, m * 2 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colors, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_scores, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(bool)));
    
    CUDA_CHECK(cudaMemcpy(d_rowPtr, h_rowPtr, (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_colIdx, h_colIdx, m * 2 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_colors, h_colors, n * sizeof(int), cudaMemcpyHostToDevice));
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    int blockSize = 256;
    int gridSize = (n + blockSize - 1) / blockSize;
    
    CUDA_CHECK(cudaEventRecord(start));
    
    int iterations = 0;
    do {
        h_changed = false;
        CUDA_CHECK(cudaMemcpy(d_changed, &h_changed, sizeof(bool), cudaMemcpyHostToDevice));
        
        coloringKernel<<<gridSize, blockSize>>>(
            d_rowPtr, d_colIdx, d_colors, d_scores, d_changed, n, m * 2,
            c1, c2, c3, c4, c5, t1, t2, t3, t4, t5);
        
        CUDA_CHECK(cudaMemcpy(&h_changed, d_changed, sizeof(bool), cudaMemcpyDeviceToHost));
        iterations++;
    } while (h_changed && iterations < 10000);
    
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    *kernel_time = milliseconds;
    
    CUDA_CHECK(cudaMemcpy(h_colors, d_colors, n * sizeof(int), cudaMemcpyDeviceToHost));
    
    CUDA_CHECK(cudaFree(d_rowPtr));
    CUDA_CHECK(cudaFree(d_colIdx));
    CUDA_CHECK(cudaFree(d_colors));
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_changed));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}

int main(int argc, char** argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input_file> <output_file>\n", argv[0]);
        return 1;
    }
    
    FILE* fin = fopen(argv[1], "r");
    if (!fin) {
        fprintf(stderr, "Cannot open input file\n");
        return 1;
    }
    
    int n, m;
    fscanf(fin, "%d %d", &n, &m);
    
    std::vector<std::vector<int>> adj(n);
    for (int i = 0; i < m; i++) {
        int u, v;
        fscanf(fin, "%d %d", &u, &v);
        adj[u].push_back(v);
        adj[v].push_back(u);
    }
    fclose(fin);
    
    // Build CSR
    std::vector<int> rowPtr(n + 1);
    std::vector<int> colIdx;
    
    rowPtr[0] = 0;
    for (int i = 0; i < n; i++) {
        rowPtr[i + 1] = rowPtr[i] + adj[i].size();
        for (int j : adj[i]) {
            colIdx.push_back(j);
        }
    }
    
    std::vector<int> colors(n, -1);
    float kernel_time;
    
    // Use Heuristic 1: Saturation-Driven Maximal Priority
    graphColoring(rowPtr.data(), colIdx.data(), colors.data(), n, m, &kernel_time,
                  0.0f, 5.0f, 2.0f, 0.0f, 0.1f,  // Main score
                  1.0f, 0.0f, 0.0f, 0.0f, 0.0f);  // Tie-breaking
    
    FILE* fout = fopen(argv[2], "w");
    if (!fout) {
        fprintf(stderr, "Cannot open output file\n");
        return 1;
    }
    
    for (int i = 0; i < n; i++) {
        fprintf(fout, "%d\n", colors[i]);
    }
    fclose(fout);
    
    printf("TIME_MS %.3f\n", kernel_time);
    
    return 0;
}
