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

// Kernel for computing vertex features
__global__ void computeFeatures(
    const int* rowPtr, const int* colIdx, int n,
    int* degree, float* clustering, int* twoHop)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    
    int deg = rowPtr[v + 1] - rowPtr[v];
    degree[v] = deg;
    
    // Compute clustering coefficient
    if (deg <= 1) {
        clustering[v] = 0.0f;
    } else {
        int triangles = 0;
        for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
            int u = colIdx[i];
            for (int j = rowPtr[v]; j < rowPtr[v + 1]; j++) {
                int w = colIdx[j];
                if (u >= w) continue;
                // Check if u and w are connected
                for (int k = rowPtr[u]; k < rowPtr[u + 1]; k++) {
                    if (colIdx[k] == w) {
                        triangles++;
                        break;
                    }
                }
            }
        }
        clustering[v] = (2.0f * triangles) / (deg * (deg - 1));
    }
    
    // Compute two-hop neighbors (approximate - count with duplicates)
    int twoHopCount = 0;
    for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
        int u = colIdx[i];
        twoHopCount += rowPtr[u + 1] - rowPtr[u];
    }
    twoHop[v] = twoHopCount;
}

// Kernel for parallel graph coloring with priority scoring
__global__ void coloringKernel(
    const int* rowPtr, const int* colIdx, int n,
    const int* degree, const float* clustering, const int* twoHop,
    int* colors, int* uncoloredNeighbors, int* saturation,
    float c1, float c2, float c3, float c4, float c5,
    float t1, float t2, float t3, float t4, float t5,
    int* changed)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || colors[v] >= 0) return;
    
    // Compute priority score
    float score = c1 * degree[v] + c2 * saturation[v] + c3 * uncoloredNeighbors[v] +
                  c4 * clustering[v] + c5 * twoHop[v];
    
    // Tie-breaking score
    float tieBreaker = t1 * degree[v] + t2 * saturation[v] + t3 * uncoloredNeighbors[v] +
                       t4 * clustering[v] + t5 * twoHop[v];
    
    // Check if local maximum
    bool isMax = true;
    for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
        int u = colIdx[i];
        if (colors[u] >= 0) continue;
        
        float uScore = c1 * degree[u] + c2 * saturation[u] + c3 * uncoloredNeighbors[u] +
                       c4 * clustering[u] + c5 * twoHop[u];
        
        if (uScore > score) {
            isMax = false;
            break;
        } else if (uScore == score) {
            float uTieBreaker = t1 * degree[u] + t2 * saturation[u] + t3 * uncoloredNeighbors[u] +
                                t4 * clustering[u] + t5 * twoHop[u];
            if (uTieBreaker > tieBreaker || (uTieBreaker == tieBreaker && u > v)) {
                isMax = false;
                break;
            }
        }
    }
    
    if (isMax) {
        // Find smallest valid color
        bool used[256];
        for (int i = 0; i < 256; i++) used[i] = false;
        
        for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
            int u = colIdx[i];
            if (colors[u] >= 0 && colors[u] < 256) {
                used[colors[u]] = true;
            }
        }
        
        int color = 0;
        while (color < 256 && used[color]) color++;
        
        colors[v] = color;
        *changed = 1;
    }
}

// Kernel to update saturation and uncolored neighbors
__global__ void updateMetrics(
    const int* rowPtr, const int* colIdx, int n,
    const int* colors, int* uncoloredNeighbors, int* saturation)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    
    if (colors[v] >= 0) return;
    
    int uncolored = 0;
    bool colorSeen[256];
    for (int i = 0; i < 256; i++) colorSeen[i] = false;
    int satCount = 0;
    
    for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
        int u = colIdx[i];
        if (colors[u] < 0) {
            uncolored++;
        } else if (colors[u] < 256 && !colorSeen[colors[u]]) {
            colorSeen[colors[u]] = true;
            satCount++;
        }
    }
    
    uncoloredNeighbors[v] = uncolored;
    saturation[v] = satCount;
}

void runColoring(const int* d_rowPtr, const int* d_colIdx, int n, int m,
                 float c1, float c2, float c3, float c4, float c5,
                 float t1, float t2, float t3, float t4, float t5,
                 int* d_colors, float* kernelTime)
{
    int *d_degree, *d_twoHop, *d_uncoloredNeighbors, *d_saturation, *d_changed;
    float *d_clustering;
    int h_changed;
    
    CUDA_CHECK(cudaMalloc(&d_degree, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_clustering, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_twoHop, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_uncoloredNeighbors, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_saturation, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(int)));
    
    int blockSize = 256;
    int gridSize = (n + blockSize - 1) / blockSize;
    
    // Compute features
    computeFeatures<<<gridSize, blockSize>>>(d_rowPtr, d_colIdx, n, d_degree, d_clustering, d_twoHop);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Initialize metrics
    CUDA_CHECK(cudaMemset(d_uncoloredNeighbors, 0, n * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_saturation, 0, n * sizeof(int)));
    updateMetrics<<<gridSize, blockSize>>>(d_rowPtr, d_colIdx, n, d_colors, d_uncoloredNeighbors, d_saturation);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    
    // Coloring loop
    int iterations = 0;
    do {
        h_changed = 0;
        CUDA_CHECK(cudaMemcpy(d_changed, &h_changed, sizeof(int), cudaMemcpyHostToDevice));
        
        coloringKernel<<<gridSize, blockSize>>>(
            d_rowPtr, d_colIdx, n, d_degree, d_clustering, d_twoHop,
            d_colors, d_uncoloredNeighbors, d_saturation,
            c1, c2, c3, c4, c5, t1, t2, t3, t4, t5, d_changed);
        
        updateMetrics<<<gridSize, blockSize>>>(d_rowPtr, d_colIdx, n, d_colors, d_uncoloredNeighbors, d_saturation);
        
        CUDA_CHECK(cudaMemcpy(&h_changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
        iterations++;
    } while (h_changed && iterations < 10000);
    
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(kernelTime, start, stop));
    
    CUDA_CHECK(cudaFree(d_degree));
    CUDA_CHECK(cudaFree(d_clustering));
    CUDA_CHECK(cudaFree(d_twoHop));
    CUDA_CHECK(cudaFree(d_uncoloredNeighbors));
    CUDA_CHECK(cudaFree(d_saturation));
    CUDA_CHECK(cudaFree(d_changed));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}

int main(int argc, char** argv) {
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
        std::sort(adj[i].begin(), adj[i].end());
        adj[i].erase(std::unique(adj[i].begin(), adj[i].end()), adj[i].end());
        for (int j : adj[i]) {
            colIdx.push_back(j);
        }
        rowPtr[i + 1] = colIdx.size();
    }
    
    int *d_rowPtr, *d_colIdx, *d_colors;
    CUDA_CHECK(cudaMalloc(&d_rowPtr, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colIdx, colIdx.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colors, n * sizeof(int)));
    
    CUDA_CHECK(cudaMemcpy(d_rowPtr, rowPtr.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_colIdx, colIdx.data(), colIdx.size() * sizeof(int), cudaMemcpyHostToDevice));
    
    std::vector<int> colors(n, -1);
    CUDA_CHECK(cudaMemcpy(d_colors, colors.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    
    float kernelTime;
    
    // Balanced saturation-driven with uncolored neighbor tie-breaking
    runColoring(d_rowPtr, d_colIdx, n, m,
                3.0f, 6.0f, 4.0f, 1.0f, 0.01f,   // Priority: balanced saturation and degree
                1.0f, 0.0f, 5.0f, 0.1f, 0.01f,   // Tie-breaker: uncolored neighbors dominant
                d_colors, &kernelTime);
    
    CUDA_CHECK(cudaMemcpy(colors.data(), d_colors, n * sizeof(int), cudaMemcpyDeviceToHost));
    
    FILE* fout = fopen(argv[2], "w");
    for (int i = 0; i < n; i++) {
        fprintf(fout, "%d\n", colors[i]);
    }
    fclose(fout);
    
    printf("TIME_MS %.3f\n", kernelTime);
    
    CUDA_CHECK(cudaFree(d_rowPtr));
    CUDA_CHECK(cudaFree(d_colIdx));
    CUDA_CHECK(cudaFree(d_colors));
    
    return 0;
}
