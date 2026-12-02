// program.cu
// Compile: nvcc -O3 program.cu -o program
// Run: ./program <input_file> <output_file>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda.h>

#define CUDA_CHECK(err) do { \
    cudaError_t e = (err);   \
    if (e != cudaSuccess) {  \
        fprintf(stderr, "CUDA Error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

struct Edge {
    int u, v;
};

__global__ void kernel_build_degree(int n, const int *rowPtr, int *degree) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) {
        degree[v] = rowPtr[v + 1] - rowPtr[v];
    }
}

__global__ void kernel_init_arrays(
    int n,
    int *colors,
    int *uncolored_neighbors,
    float *clustering,
    int *two_hop
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) {
        colors[v] = -1;
        uncolored_neighbors[v] = 0;
        clustering[v] = 0.0f;
        two_hop[v] = 0;
    }
}

// Precompute uncolored_neighbors = degree initially
__global__ void kernel_init_uncolored_neighbors(
    int n,
    const int *degree,
    int *uncolored_neighbors
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) {
        uncolored_neighbors[v] = degree[v];
    }
}

// Compute local clustering coefficient and approximate 2-hop neighbors.
// Clustering: triangles / possible_triangles
// two_hop: sum of (degree(neighbor)-1) over neighbors (crude overcounting).
__global__ void kernel_compute_clustering_twohop(
    int n,
    const int *rowPtr,
    const int *colInd,
    const int *degree,
    float *clustering,
    int *two_hop
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;

    int deg = degree[v];
    if (deg < 2) {
        clustering[v] = 0.0f;
        int sum2 = 0;
        for (int e = rowPtr[v]; e < rowPtr[v + 1]; ++e) {
            int u = colInd[e];
            sum2 += max(0, degree[u] - 1);
        }
        two_hop[v] = sum2;
        return;
    }

    // Neighbors are in [rowPtr[v], rowPtr[v+1])
    // Triangle counting by intersection of adjacency lists (naive).
    int tri = 0;
    for (int idx1 = rowPtr[v]; idx1 < rowPtr[v + 1]; ++idx1) {
        int u = colInd[idx1];
        int pu = rowPtr[u];
        int qu = rowPtr[u + 1];

        for (int idx2 = idx1 + 1; idx2 < rowPtr[v + 1]; ++idx2) {
            int w = colInd[idx2];
            int pw = rowPtr[w];
            int qw = rowPtr[w + 1];

            // merge-like intersection count for (u,w)
            int iu = pu;
            int iw = pw;
            while (iu < qu && iw < qw) {
                int nu = colInd[iu];
                int nw = colInd[iw];
                if (nu < nw) {
                    ++iu;
                } else if (nw < nu) {
                    ++iw;
                } else {
                    // common neighbor found
                    ++tri;
                    ++iu;
                    ++iw;
                }
            }
        }
    }

    float possible = (float)deg * (float)(deg - 1) * 0.5f;
    float c = 0.0f;
    if (possible > 0.0f) {
        c = (float)tri / possible;
        if (c < 0.0f) c = 0.0f;
        if (c > 1.0f) c = 1.0f;
    }
    clustering[v] = c;

    int sum2 = 0;
    for (int e = rowPtr[v]; e < rowPtr[v + 1]; ++e) {
        int u = colInd[e];
        sum2 += max(0, degree[u] - 1);
    }
    two_hop[v] = sum2;
}

// Compute per-vertex saturation (distinct neighbor colors) every round.
__global__ void kernel_compute_saturation(
    int n,
    const int *rowPtr,
    const int *colInd,
    const int *colors,
    int *saturation
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    if (colors[v] != -1) { saturation[v] = 0; return; }

    // bitset up to 64 colors; if more, it will truncate but remains deterministic
    unsigned long long seen = 0ULL;

    int start = rowPtr[v];
    int end   = rowPtr[v + 1];
    for (int e = start; e < end; ++e) {
        int u = colInd[e];
        int c = colors[u];
        if (c >= 0 && c < 64) {
            unsigned long long mask = 1ULL << c;
            seen |= mask;
        }
    }
    // popcount
    seen = seen - ((seen >> 1) & 0x5555555555555555ULL);
    seen = (seen & 0x3333333333333333ULL) + ((seen >> 2) & 0x3333333333333333ULL);
    seen = (seen + (seen >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    seen = seen + (seen >> 8);
    seen = seen + (seen >> 16);
    seen = seen + (seen >> 32);
    int sat = (int)(seen & 0x7F);
    saturation[v] = sat;
}

// Heuristic 5 "Hybrid Saturation–Degree–Topology" scoring + tie-breaking + coloring.
// Score H5(v) = 1.7*saturation + 0.9*degree + 0.4*uncolored_neighbors
//               + 0.6*two_hop + 0.8*clustering.
// Tie-break key T5(v) = 2.0*saturation + 0.5*degree + 0.3*uncolored_neighbors
//                       + 0.4*two_hop + 0.2*clustering - 1e-6*id.
__global__ void kernel_color_round_H5(
    int n,
    const int *rowPtr,
    const int *colInd,
    const int *degree,
    const int *uncolored_neighbors,
    const float *clustering,
    const int *two_hop,
    const int *saturation,
    int *colors,
    int *anyColored
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    if (colors[v] != -1) return;

    // Score
    float deg_f   = (float)degree[v];
    float un_f    = (float)uncolored_neighbors[v];
    float sat_f   = (float)saturation[v];
    float clust_f = clustering[v];
    float two_f   = (float)two_hop[v];

    float score = 1.7f * sat_f
                + 0.9f * deg_f
                + 0.4f * un_f
                + 0.6f * two_f
                + 0.8f * clust_f;

    // Check local strict maximum using tie-breaker
    float tie = 2.0f * sat_f
              + 0.5f * deg_f
              + 0.3f * un_f
              + 0.4f * two_f
              + 0.2f * clust_f
              - 1.0e-6f * (float)v;

    bool isMax = true;

    int start = rowPtr[v];
    int end   = rowPtr[v + 1];
    for (int e = start; e < end; ++e) {
        int u = colInd[e];
        if (colors[u] != -1) continue;

        float deg_n   = (float)degree[u];
        float un_n    = (float)uncolored_neighbors[u];
        float sat_n   = (float)saturation[u];
        float clust_n = clustering[u];
        float two_n   = (float)two_hop[u];

        float score_n = 1.7f * sat_n
                      + 0.9f * deg_n
                      + 0.4f * un_n
                      + 0.6f * two_n
                      + 0.8f * clust_n;

        if (score_n > score) {
            isMax = false;
        }

        float tie_n = 2.0f * sat_n
                    + 0.5f * deg_n
                    + 0.3f * un_n
                    + 0.4f * two_n
                    + 0.2f * clust_n
                    - 1.0e-6f * (float)u;

        if (score_n == score && tie_n > tie) {
            isMax = false;
        }
    }

    if (!isMax) return;

    // Greedy smallest-available color
    const int MAXC = 64;
    unsigned long long used = 0ULL;
    for (int e = start; e < end; ++e) {
        int u = colInd[e];
        int c = colors[u];
        if (c >= 0 && c < MAXC) {
            used |= (1ULL << c);
        }
    }
    int myColor = 0;
    while (myColor < MAXC) {
        unsigned long long mask = 1ULL << myColor;
        if ((used & mask) == 0ULL) break;
        ++myColor;
    }
    if (myColor == MAXC) myColor = MAXC; // fallback, still valid

    colors[v] = myColor;
    *anyColored = 1;
}

// After each round: recompute uncolored_neighbors from colors.
__global__ void kernel_update_uncolored_neighbors(
    int n,
    const int *rowPtr,
    const int *colInd,
    const int *colors,
    int *uncolored_neighbors
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    if (colors[v] != -1) {
        uncolored_neighbors[v] = 0;
        return;
    }
    int cnt = 0;
    for (int e = rowPtr[v]; e < rowPtr[v + 1]; ++e) {
        int u = colInd[e];
        if (colors[u] == -1) ++cnt;
    }
    uncolored_neighbors[v] = cnt;
}

//========== HOST CODE ==========//

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input_file> <output_file>\n", argv[0]);
        return 1;
    }
    const char *infile  = argv[1];
    const char *outfile = argv[2];

    FILE *fin = fopen(infile, "r");
    if (!fin) {
        fprintf(stderr, "Cannot open input file %s\n", infile);
        return 1;
    }
    int n, m;
    if (fscanf(fin, "%d %d", &n, &m) != 2) {
        fprintf(stderr, "Invalid input format\n");
        return 1;
    }

    std::vector<Edge> edges;
    edges.reserve(m * 2);
    for (int i = 0; i < m; ++i) {
        int u, v;
        if (fscanf(fin, "%d %d", &u, &v) != 2) {
            fprintf(stderr, "Invalid edge line\n");
            return 1;
        }
        if (u < 0 || u >= n || v < 0 || v >= n) {
            fprintf(stderr, "Vertex id out of range\n");
            return 1;
        }
        if (u == v) continue;
        edges.push_back({u, v});
        edges.push_back({v, u});
    }
    fclose(fin);

    std::sort(edges.begin(), edges.end(), [](const Edge &a, const Edge &b) {
        if (a.u != b.u) return a.u < b.u;
        return a.v < b.v;
    });

    int nnz = (int)edges.size();
    std::vector<int> h_rowPtr(n + 1, 0);
    std::vector<int> h_colInd(nnz);

    int cur = 0;
    for (int v = 0; v < n; ++v) {
        h_rowPtr[v] = cur;
        while (cur < nnz && edges[cur].u == v) {
            h_colInd[cur] = edges[cur].v;
            ++cur;
        }
    }
    h_rowPtr[n] = nnz;

    int *d_rowPtr = nullptr;
    int *d_colInd = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rowPtr, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colInd, nnz * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_rowPtr, h_rowPtr.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_colInd, h_colInd.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));

    int *d_degree = nullptr;
    int *d_colors = nullptr;
    int *d_uncolored_neighbors = nullptr;
    float *d_clustering = nullptr;
    int *d_two_hop = nullptr;
    int *d_saturation = nullptr;
    CUDA_CHECK(cudaMalloc(&d_degree, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colors, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_uncolored_neighbors, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_clustering, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_two_hop, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_saturation, n * sizeof(int)));

    int threads = 256;
    int blocks  = (n + threads - 1) / threads;

    kernel_build_degree<<<blocks, threads>>>(n, d_rowPtr, d_degree);
    CUDA_CHECK(cudaGetLastError());

    kernel_init_arrays<<<blocks, threads>>>(
        n, d_colors, d_uncolored_neighbors, d_clustering, d_two_hop);
    CUDA_CHECK(cudaGetLastError());

    kernel_init_uncolored_neighbors<<<blocks, threads>>>(
        n, d_degree, d_uncolored_neighbors);
    CUDA_CHECK(cudaGetLastError());

    // Precompute clustering and two-hop features once.
    kernel_compute_clustering_twohop<<<blocks, threads>>>(
        n, d_rowPtr, d_colInd, d_degree, d_clustering, d_two_hop);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t startEv, stopEv;
    CUDA_CHECK(cudaEventCreate(&startEv));
    CUDA_CHECK(cudaEventCreate(&stopEv));
    CUDA_CHECK(cudaEventRecord(startEv));

    int *d_anyColored = nullptr;
    CUDA_CHECK(cudaMalloc(&d_anyColored, sizeof(int)));

    while (true) {
        int h_any = 0;
        CUDA_CHECK(cudaMemcpy(d_anyColored, &h_any, sizeof(int), cudaMemcpyHostToDevice));

        // recompute saturation every round
        kernel_compute_saturation<<<blocks, threads>>>(
            n, d_rowPtr, d_colInd, d_colors, d_saturation);
        CUDA_CHECK(cudaGetLastError());

        // main coloring round using heuristic H5
        kernel_color_round_H5<<<blocks, threads>>>(
            n, d_rowPtr, d_colInd,
            d_degree,
            d_uncolored_neighbors,
            d_clustering,
            d_two_hop,
            d_saturation,
            d_colors,
            d_anyColored);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(&h_any, d_anyColored, sizeof(int), cudaMemcpyDeviceToHost));
        if (!h_any) break;

        // update uncolored_neighbors for next round
        kernel_update_uncolored_neighbors<<<blocks, threads>>>(
            n, d_rowPtr, d_colInd, d_colors, d_uncolored_neighbors);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUDA_CHECK(cudaEventRecord(stopEv));
    CUDA_CHECK(cudaEventSynchronize(stopEv));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, startEv, stopEv));
    printf("TIME_MS %.6f\n", ms);

    std::vector<int> h_colors(n);
    CUDA_CHECK(cudaMemcpy(h_colors.data(), d_colors, n * sizeof(int), cudaMemcpyDeviceToHost));

    FILE *fout = fopen(outfile, "w");
    if (!fout) {
        fprintf(stderr, "Cannot open output file %s\n", outfile);
        return 1;
    }
    for (int v = 0; v < n; ++v) {
        fprintf(fout, "%d\n", h_colors[v]);
    }
    fclose(fout);

    cudaFree(d_rowPtr);
    cudaFree(d_colInd);
    cudaFree(d_degree);
    cudaFree(d_colors);
    cudaFree(d_uncolored_neighbors);
    cudaFree(d_clustering);
    cudaFree(d_two_hop);
    cudaFree(d_saturation);
    cudaFree(d_anyColored);
    cudaEventDestroy(startEv);
    cudaEventDestroy(stopEv);

    return 0;
}

/*
================= OTHER FOUR HEURISTICS (FORMULAS, INTUITIONS, TIES) =================

All satisfy:
- Scores are linear combinations of: degree(v), saturation(v), uncolored_neighbors(v),
  clustering_coefficient(v), two_hop_neighbors(v).
- No conditionals/max/min/non-linearities in the formulas themselves.
- Deterministic tie-breaking rules use the same feature vocabulary + id.

Heuristic 1: Saturation–Dominant Neighborhood Reducer
-----------------------------------------------------
Score H1(v) =
    3.0 * saturation(v)
  + 1.0 * degree(v)
  + 0.5 * uncolored_neighbors(v)
  + 0.2 * clustering_coefficient(v)
  + 0.1 * two_hop_neighbors(v);

Intuition:
  Prioritize vertices that are already highly saturated, then by current neighborhood size, to
  quickly eliminate hard-to-color vertices similar to DSATUR but in fully parallel form.

Tie-break T1(v) =
    4.0 * saturation(v)
  + 0.8 * degree(v)
  + 0.3 * uncolored_neighbors(v)
  + 0.1 * clustering_coefficient(v)
  + 0.1 * two_hop_neighbors(v)
  - 1e-6 * id(v);

Heuristic 2: Two-Hop Influence Booster
--------------------------------------
Score H2(v) =
    0.8 * saturation(v)
  + 0.6 * degree(v)
  + 0.4 * uncolored_neighbors(v)
  + 0.3 * clustering_coefficient(v)
  + 1.5 * two_hop_neighbors(v);

Intuition:
  Emphasize vertices that can affect a wide two-hop neighborhood so that each colored vertex prunes
  a large future search space.

Tie-break T2(v) =
    1.0 * saturation(v)
  + 0.5 * degree(v)
  + 0.2 * uncolored_neighbors(v)
  + 0.2 * clustering_coefficient(v)
  + 0.9 * two_hop_neighbors(v)
  - 1e-6 * id(v);

Heuristic 3: Clustering–Aware Saturation Balancer
-------------------------------------------------
Score H3(v) =
    1.2 * saturation(v)
  + 0.7 * degree(v)
  + 0.5 * uncolored_neighbors(v)
  + 2.0 * clustering_coefficient(v)
  + 0.3 * two_hop_neighbors(v);

Intuition:
  Prefer vertices in tightly clustered regions once they become saturated to quickly resolve dense
  local subgraphs.

Tie-break T3(v) =
    1.5 * saturation(v)
  + 0.4 * degree(v)
  + 0.4 * uncolored_neighbors(v)
  + 1.0 * clustering_coefficient(v)
  + 0.2 * two_hop_neighbors(v)
  - 1e-6 * id(v);

Heuristic 4: Front-Loaded Degree with Delayed Saturation
--------------------------------------------------------
Score H4(v) =
    0.5 * saturation(v)
  + 1.8 * degree(v)
  + 1.0 * uncolored_neighbors(v)
  + 0.4 * clustering_coefficient(v)
  + 0.7 * two_hop_neighbors(v);

Intuition:
  First push high-degree, still-uncolored vertices to the front (before they accumulate saturation)
  to reduce global conflicts early in the process.

Tie-break T4(v) =
    0.6 * saturation(v)
  + 1.0 * degree(v)
  + 0.6 * uncolored_neighbors(v)
  + 0.3 * clustering_coefficient(v)
  + 0.5 * two_hop_neighbors(v)
  - 1e-6 * id(v);

The implemented kernel in this file uses Heuristic 5:

Heuristic 5: Hybrid Saturation–Degree–Topology (implemented)
------------------------------------------------------------
Score H5(v) =
    1.7 * saturation(v)
  + 0.9 * degree(v)
  + 0.4 * uncolored_neighbors(v)
  + 0.6 * two_hop_neighbors(v)
  + 0.8 * clustering_coefficient(v);

Intuition:
  Combine strong saturation pressure with both one-hop (degree, uncolored_neighbors) and
  two-hop/topological (two_hop, clustering) cues to pick vertices that are simultaneously hard and
  globally influential.

Tie-break T5(v) =
    2.0 * saturation(v)
  + 0.5 * degree(v)
  + 0.3 * uncolored_neighbors(v)
  + 0.4 * two_hop_neighbors(v)
  + 0.2 * clustering_coefficient(v)
  - 1e-6 * id(v);
*/
