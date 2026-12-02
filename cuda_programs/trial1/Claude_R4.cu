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

// Kernel for computing scores
__global__ void computeScores(
    const int* rowPtr, const int* colIdx, const int* colors,
    float* scores, int* saturation, int* uncoloredNeighbors,
    float* clusteringCoeff, int* twoHopNeighbors,
    int n, int round, int heuristic)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || colors[v] >= 0) return;

    int degree = rowPtr[v + 1] - rowPtr[v];
    
    // Compute saturation
    bool colorPresent[256] = {false};
    int sat = 0;
    int uncol = 0;
    for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
        int u = colIdx[i];
        int c = colors[u];
        if (c >= 0 && c < 256 && !colorPresent[c]) {
            colorPresent[c] = true;
            sat++;
        }
        if (c < 0) uncol++;
    }
    saturation[v] = sat;
    uncoloredNeighbors[v] = uncol;
    
    // Compute clustering coefficient
    float clustering = 0.0f;
    if (degree > 1) {
        int edges = 0;
        for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
            int u = colIdx[i];
            for (int j = rowPtr[v]; j < rowPtr[v + 1]; j++) {
                int w = colIdx[j];
                if (u < w) {
                    // Check if u-w edge exists
                    for (int k = rowPtr[u]; k < rowPtr[u + 1]; k++) {
                        if (colIdx[k] == w) {
                            edges++;
                            break;
                        }
                    }
                }
            }
        }
        clustering = (2.0f * edges) / (degree * (degree - 1));
    }
    clusteringCoeff[v] = clustering;
    
    // Compute two-hop neighbors
    bool visited[8192] = {false};
    visited[v] = true;
    for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
        visited[colIdx[i]] = true;
    }
    int twoHop = 0;
    for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
        int u = colIdx[i];
        for (int j = rowPtr[u]; j < rowPtr[u + 1]; j++) {
            int w = colIdx[j];
            if (!visited[w]) {
                visited[w] = true;
                twoHop++;
            }
        }
    }
    twoHopNeighbors[v] = twoHop;
    
    // Compute score based on heuristic
    float score = 0.0f;
    float d = (float)degree;
    float s = (float)sat;
    float u = (float)uncol;
    float cc = clustering;
    float th = (float)twoHop;
    
    if (heuristic == 0) {
        // Saturation-Density: prioritize high saturation and high two-hop density
        score = 10.0f * s + 2.0f * d + 5.0f * th + 1.0f * u;
    } else if (heuristic == 1) {
        // Clustering-Aware: prioritize high clustering and uncolored neighbors
        score = 8.0f * u + 15.0f * cc + 3.0f * d + 2.0f * s;
    } else if (heuristic == 2) {
        // Two-Hop Expansion: prioritize vertices with large two-hop neighborhoods
        score = 12.0f * th + 5.0f * s + 1.0f * d + 3.0f * u;
    } else if (heuristic == 3) {
        // Balanced Pressure: balance all features with negative clustering
        score = 4.0f * s + 3.0f * d + 5.0f * u - 8.0f * cc + 2.0f * th;
    } else if (heuristic == 4) {
        // Uncolored-First: strongly prioritize uncolored neighbors
        score = 20.0f * u + 6.0f * s + 2.0f * d + 1.0f * th - 3.0f * cc;
    }
    
    scores[v] = score;
}

// Kernel for selecting vertices to color
__global__ void selectVertices(
    const int* rowPtr, const int* colIdx, const int* colors,
    const float* scores, const int* saturation, const int* uncoloredNeighbors,
    const float* clusteringCoeff, const int* twoHopNeighbors,
    int* selected, int n)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || colors[v] >= 0) return;
    
    float myScore = scores[v];
    bool isMax = true;
    
    for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
        int u = colIdx[i];
        if (colors[u] >= 0) continue;
        
        float uScore = scores[u];
        if (uScore > myScore) {
            isMax = false;
            break;
        }
        if (uScore == myScore) {
            // Tie-breaking: saturation, then uncolored, then degree, then clustering, then two-hop, then vertex ID
            if (saturation[u] > saturation[v]) { isMax = false; break; }
            if (saturation[u] == saturation[v]) {
                if (uncoloredNeighbors[u] > uncoloredNeighbors[v]) { isMax = false; break; }
                if (uncoloredNeighbors[u] == uncoloredNeighbors[v]) {
                    int degV = rowPtr[v + 1] - rowPtr[v];
                    int degU = rowPtr[u + 1] - rowPtr[u];
                    if (degU > degV) { isMax = false; break; }
                    if (degU == degV) {
                        if (clusteringCoeff[u] > clusteringCoeff[v]) { isMax = false; break; }
                        if (clusteringCoeff[u] == clusteringCoeff[v]) {
                            if (twoHopNeighbors[u] > twoHopNeighbors[v]) { isMax = false; break; }
                            if (twoHopNeighbors[u] == twoHopNeighbors[v]) {
                                if (u > v) { isMax = false; break; }
                            }
                        }
                    }
                }
            }
        }
    }
    
    selected[v] = isMax ? 1 : 0;
}

// Kernel for assigning colors
__global__ void assignColors(
    const int* rowPtr, const int* colIdx, int* colors,
    const int* selected, int n)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || colors[v] >= 0 || selected[v] == 0) return;
    
    bool used[256] = {false};
    for (int i = rowPtr[v]; i < rowPtr[v + 1]; i++) {
        int u = colIdx[i];
        int c = colors[u];
        if (c >= 0 && c < 256) {
            used[c] = true;
        }
    }
    
    for (int c = 0; c < 256; c++) {
        if (!used[c]) {
            colors[v] = c;
            break;
        }
    }
}

void graphColoring(int* d_rowPtr, int* d_colIdx, int* d_colors, int n, int m, int heuristic, float* timeMs) {
    float *d_scores, *d_clusteringCoeff;
    int *d_saturation, *d_uncoloredNeighbors, *d_twoHopNeighbors, *d_selected;
    
    CUDA_CHECK(cudaMalloc(&d_scores, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_saturation, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_uncoloredNeighbors, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_clusteringCoeff, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_twoHopNeighbors, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_selected, n * sizeof(int)));
    
    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    
    int round = 0;
    int colored = 0;
    while (colored < n && round < 1000) {
        computeScores<<<numBlocks, blockSize>>>(
            d_rowPtr, d_colIdx, d_colors, d_scores,
            d_saturation, d_uncoloredNeighbors, d_clusteringCoeff,
            d_twoHopNeighbors, n, round, heuristic);
        
        selectVertices<<<numBlocks, blockSize>>>(
            d_rowPtr, d_colIdx, d_colors, d_scores,
            d_saturation, d_uncoloredNeighbors, d_clusteringCoeff,
            d_twoHopNeighbors, d_selected, n);
        
        assignColors<<<numBlocks, blockSize>>>(
            d_rowPtr, d_colIdx, d_colors, d_selected, n);
        
        // Count colored vertices
        int* h_colors = new int[n];
        CUDA_CHECK(cudaMemcpy(h_colors, d_colors, n * sizeof(int), cudaMemcpyDeviceToHost));
        colored = 0;
        for (int i = 0; i < n; i++) {
            if (h_colors[i] >= 0) colored++;
        }
        delete[] h_colors;
        
        round++;
    }
    
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(timeMs, start, stop));
    
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_saturation));
    CUDA_CHECK(cudaFree(d_uncoloredNeighbors));
    CUDA_CHECK(cudaFree(d_clusteringCoeff));
    CUDA_CHECK(cudaFree(d_twoHopNeighbors));
    CUDA_CHECK(cudaFree(d_selected));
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
        for (int j : adj[i]) {
            colIdx.push_back(j);
        }
        rowPtr[i + 1] = colIdx.size();
    }
    
    int* d_rowPtr, *d_colIdx, *d_colors;
    CUDA_CHECK(cudaMalloc(&d_rowPtr, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colIdx, colIdx.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colors, n * sizeof(int)));
    
    CUDA_CHECK(cudaMemcpy(d_rowPtr, rowPtr.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_colIdx, colIdx.data(), colIdx.size() * sizeof(int), cudaMemcpyHostToDevice));
    
    std::vector<int> colors(n, -1);
    CUDA_CHECK(cudaMemcpy(d_colors, colors.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    
    // Use heuristic 4 (Uncolored-First)
    float timeMs;
    graphColoring(d_rowPtr, d_colIdx, d_colors, n, m, 4, &timeMs);
    
    CUDA_CHECK(cudaMemcpy(colors.data(), d_colors, n * sizeof(int), cudaMemcpyDeviceToHost));
    
    FILE* fout = fopen(argv[2], "w");
    for (int i = 0; i < n; i++) {
        fprintf(fout, "%d\n", colors[i]);
    }
    fclose(fout);
    
    printf("TIME_MS %.3f\n", timeMs);
    
    CUDA_CHECK(cudaFree(d_rowPtr));
    CUDA_CHECK(cudaFree(d_colIdx));
    CUDA_CHECK(cudaFree(d_colors));
    
    return 0;
}
