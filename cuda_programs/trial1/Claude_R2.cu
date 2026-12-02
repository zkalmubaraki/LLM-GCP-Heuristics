#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error in %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

// Kernel to compute features and scores
__global__ void computeScoresKernel(
    int n,
    const int* __restrict__ rowPtr,
    const int* __restrict__ colIdx,
    const int* __restrict__ colors,
    float* __restrict__ scores,
    int* __restrict__ degree,
    int* __restrict__ saturation,
    int* __restrict__ uncoloredNeighbors,
    float* __restrict__ clustering,
    int* __restrict__ twoHopNeighbors,
    int heuristic)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || colors[v] >= 0) return;

    int start = rowPtr[v];
    int end = rowPtr[v + 1];
    int deg = end - start;
    degree[v] = deg;

    // Compute saturation
    bool colorPresent[256] = {false};
    int sat = 0;
    int uncolored = 0;
    
    for (int i = start; i < end; i++) {
        int u = colIdx[i];
        int c = colors[u];
        if (c >= 0 && c < 256 && !colorPresent[c]) {
            colorPresent[c] = true;
            sat++;
        }
        if (c < 0) uncolored++;
    }
    saturation[v] = sat;
    uncoloredNeighbors[v] = uncolored;

    // Compute clustering coefficient
    float clust = 0.0f;
    if (deg > 1) {
        int edges = 0;
        for (int i = start; i < end; i++) {
            int u = colIdx[i];
            int uStart = rowPtr[u];
            int uEnd = rowPtr[u + 1];
            for (int j = start; j < end; j++) {
                int w = colIdx[j];
                if (u < w) {
                    for (int k = uStart; k < uEnd; k++) {
                        if (colIdx[k] == w) {
                            edges++;
                            break;
                        }
                    }
                }
            }
        }
        clust = (2.0f * edges) / (deg * (deg - 1));
    }
    clustering[v] = clust;

    // Compute two-hop neighbors
    bool visited[4096] = {false};
    visited[v] = true;
    for (int i = start; i < end; i++) {
        visited[colIdx[i]] = true;
    }
    int twoHop = 0;
    for (int i = start; i < end; i++) {
        int u = colIdx[i];
        int uStart = rowPtr[u];
        int uEnd = rowPtr[u + 1];
        for (int j = uStart; j < uEnd; j++) {
            int w = colIdx[j];
            if (w < n && !visited[w]) {
                visited[w] = true;
                twoHop++;
            }
        }
    }
    twoHopNeighbors[v] = twoHop;

    // Compute score based on heuristic
    float score = 0.0f;
    float d = (float)deg;
    float s = (float)sat;
    float u = (float)uncolored;
    float c = clust;
    float t = (float)twoHop;

    if (heuristic == 1) {
        // Saturation-Degree with Clustering
        score = 100.0f * s + 10.0f * d + 50.0f * c;
    } else if (heuristic == 2) {
        // Uncolored-Neighborhood Focus
        score = 200.0f * u + 5.0f * d - 20.0f * s;
    } else if (heuristic == 3) {
        // Two-Hop Expansion Priority
        score = 50.0f * t + 30.0f * u + 15.0f * d;
    } else if (heuristic == 4) {
        // Balanced Multi-Feature
        score = 40.0f * s + 25.0f * d + 35.0f * u + 80.0f * c + 10.0f * t;
    } else if (heuristic == 5) {
        // Clustering-Aware Saturation
        score = 70.0f * s + 100.0f * c + 20.0f * d - 10.0f * u + 5.0f * t;
    }

    scores[v] = score;
}

// Kernel to select vertices to color
__global__ void selectVerticesKernel(
    int n,
    const int* __restrict__ rowPtr,
    const int* __restrict__ colIdx,
    const int* __restrict__ colors,
    const float* __restrict__ scores,
    const int* __restrict__ saturation,
    const int* __restrict__ degree,
    const int* __restrict__ uncoloredNeighbors,
    int* __restrict__ selected)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || colors[v] >= 0) return;

    float myScore = scores[v];
    bool isMax = true;

    int start = rowPtr[v];
    int end = rowPtr[v + 1];

    for (int i = start; i < end; i++) {
        int u = colIdx[i];
        if (colors[u] >= 0) continue;

        float uScore = scores[u];
        if (uScore > myScore) {
            isMax = false;
            break;
        } else if (uScore == myScore) {
            // Tie-breaking: saturation, then degree, then uncolored neighbors, then vertex id
            int mySat = saturation[v];
            int uSat = saturation[u];
            if (uSat > mySat) {
                isMax = false;
                break;
            } else if (uSat == mySat) {
                int myDeg = degree[v];
                int uDeg = degree[u];
                if (uDeg > myDeg) {
                    isMax = false;
                    break;
                } else if (uDeg == myDeg) {
                    int myUn = uncoloredNeighbors[v];
                    int uUn = uncoloredNeighbors[u];
                    if (uUn > myUn) {
                        isMax = false;
                        break;
                    } else if (uUn == myUn) {
                        if (u > v) {
                            isMax = false;
                            break;
                        }
                    }
                }
            }
        }
    }

    selected[v] = isMax ? 1 : 0;
}

// Kernel to assign colors
__global__ void assignColorsKernel(
    int n,
    const int* __restrict__ rowPtr,
    const int* __restrict__ colIdx,
    int* __restrict__ colors,
    const int* __restrict__ selected)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || colors[v] >= 0 || selected[v] == 0) return;

    bool used[256] = {false};
    int start = rowPtr[v];
    int end = rowPtr[v + 1];

    for (int i = start; i < end; i++) {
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

void colorGraph(int n, int* h_rowPtr, int* h_colIdx, int* h_colors, int heuristic, float& timeMs) {
    int* d_rowPtr, *d_colIdx, *d_colors;
    float* d_scores, *d_clustering;
    int* d_degree, *d_saturation, *d_uncoloredNeighbors, *d_twoHopNeighbors, *d_selected;

    int m = h_rowPtr[n];

    CUDA_CHECK(cudaMalloc(&d_rowPtr, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colIdx, m * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colors, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_scores, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_degree, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_saturation, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_uncoloredNeighbors, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_clustering, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_twoHopNeighbors, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_selected, n * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_rowPtr, h_rowPtr, (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_colIdx, h_colIdx, m * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_colors, -1, n * sizeof(int)));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;

    CUDA_CHECK(cudaEventRecord(start));

    int iterations = 0;
    while (iterations < n) {
        computeScoresKernel<<<numBlocks, blockSize>>>(
            n, d_rowPtr, d_colIdx, d_colors, d_scores,
            d_degree, d_saturation, d_uncoloredNeighbors,
            d_clustering, d_twoHopNeighbors, heuristic);

        selectVerticesKernel<<<numBlocks, blockSize>>>(
            n, d_rowPtr, d_colIdx, d_colors, d_scores,
            d_saturation, d_degree, d_uncoloredNeighbors, d_selected);

        assignColorsKernel<<<numBlocks, blockSize>>>(
            n, d_rowPtr, d_colIdx, d_colors, d_selected);

        iterations++;
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&timeMs, start, stop));

    CUDA_CHECK(cudaMemcpy(h_colors, d_colors, n * sizeof(int), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_rowPtr));
    CUDA_CHECK(cudaFree(d_colIdx));
    CUDA_CHECK(cudaFree(d_colors));
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_degree));
    CUDA_CHECK(cudaFree(d_saturation));
    CUDA_CHECK(cudaFree(d_uncoloredNeighbors));
    CUDA_CHECK(cudaFree(d_clustering));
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

    std::vector<int> colors(n);
    float timeMs;

    // Use heuristic 4 (Balanced Multi-Feature)
    colorGraph(n, rowPtr.data(), colIdx.data(), colors.data(), 4, timeMs);

    FILE* fout = fopen(argv[2], "w");
    if (!fout) {
        fprintf(stderr, "Cannot open output file\n");
        return 1;
    }

    for (int i = 0; i < n; i++) {
        fprintf(fout, "%d\n", colors[i]);
    }
    fclose(fout);

    printf("TIME_MS %.3f\n", timeMs);

    return 0;
}
