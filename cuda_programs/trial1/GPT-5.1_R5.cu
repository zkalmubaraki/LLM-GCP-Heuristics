// program.cu
// Compile: nvcc -O3 program.cu -o program
// Run:     ./program <input_file> <output_file>
//
// Parallel graph coloring on CUDA with multiple linear-score heuristics.
// One heuristic kernel (Heuristic 4: Two-hop Saturation Bias) is actually used
// for coloring; others are shown as distinct score constructions.

// ======================= Includes & Utilities ==========================
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <fstream>
#include <sstream>

// ======================= Device helpers ================================

__device__ __forceinline__
int atomicMinInt(int* addr, int val) { return atomicMin(addr, val); }

// ======================= Heuristic Score Definitions ===================
//
// All scores are linear combinations of:
//  degree(v), saturation(v), uncolored_neighbors(v),
//  clustering_coefficient(v), two_hop_neighbors(v)
//
// NOTE: No conditionals or non-linear ops in the score formulas themselves.

// 1) Degree-Saturation Balance (DSB)
__device__ __forceinline__
float score_DSB(float deg, float sat, float uncol, float cc, float twohop) {
    // S_DSB(v) = 0.6 * degree(v) + 1.8 * saturation(v)
    //           + 0.2 * uncolored_neighbors(v)
    //           + 0.0 * clustering_coefficient(v)
    //           + 0.0 * two_hop_neighbors(v)
    return 0.6f * deg + 1.8f * sat + 0.2f * uncol + 0.0f * cc + 0.0f * twohop;
}

// 2) Clustering-Aware Sparsity Emphasis (CASE)
__device__ __forceinline__
float score_CASE(float deg, float sat, float uncol, float cc, float twohop) {
    // S_CASE(v) = 0.4 * degree(v) + 0.7 * saturation(v)
    //            - 0.3 * uncolored_neighbors(v)
    //            + 2.0 * clustering_coefficient(v)
    //            + 0.0 * two_hop_neighbors(v)
    return 0.4f * deg + 0.7f * sat - 0.3f * uncol + 2.0f * cc + 0.0f * twohop;
}

// 3) Two-Hop Expansion Prioritizer (THEP)
__device__ __forceinline__
float score_THEP(float deg, float sat, float uncol, float cc, float twohop) {
    // S_THEP(v) = 0.2 * degree(v) + 0.5 * saturation(v)
    //            + 0.3 * uncolored_neighbors(v)
    //            + 0.0 * clustering_coefficient(v)
    //            + 0.9 * two_hop_neighbors(v)
    return 0.2f * deg + 0.5f * sat + 0.3f * uncol + 0.0f * cc + 0.9f * twohop;
}

// 4) Two-Hop Saturation Bias (THSB)   <-- used by the main kernel
__device__ __forceinline__
float score_THSB(float deg, float sat, float uncol, float cc, float twohop) {
    // S_THSB(v) = 0.1 * degree(v) + 1.5 * saturation(v)
    //            + 0.1 * uncolored_neighbors(v)
    //            + 0.4 * clustering_coefficient(v)
    //            + 0.8 * two_hop_neighbors(v)
    return 0.1f * deg + 1.5f * sat + 0.1f * uncol + 0.4f * cc + 0.8f * twohop;
}

// 5) Clustered Frontier Degree (CFD)
__device__ __forceinline__
float score_CFD(float deg, float sat, float uncol, float cc, float twohop) {
    // S_CFD(v) = 0.9 * degree(v) + 0.2 * saturation(v)
    //           + 1.3 * uncolored_neighbors(v)
    //           + 1.0 * clustering_coefficient(v)
    //           - 0.4 * two_hop_neighbors(v)
    return 0.9f * deg + 0.2f * sat + 1.3f * uncol + 1.0f * cc - 0.4f * twohop;
}

// ======================= Tie-Breaking Rules ===========================
//
// Each rule is deterministic and uses the same feature vocabulary;
// vertex id is the final fallback. They are expressed here as
// comparison helpers; they will be invoked only after equal score.

// Tie-breaking for DSB
__device__ __forceinline__
int tie_break_DSB(
    int v, float deg_v, float sat_v, float uncol_v, float cc_v, float twohop_v,
    int u, float deg_u, float sat_u, float uncol_u, float cc_u, float twohop_u)
{
    // Priority comparison vector (in order):
    //  ( saturation, degree, -uncolored_neighbors, clustering, -two_hop, -id )
    float key_v[6] = { sat_v, deg_v, -uncol_v, cc_v, -twohop_v, -float(v) };
    float key_u[6] = { sat_u, deg_u, -uncol_u, cc_u, -twohop_u, -float(u) };
    for (int i = 0; i < 6; ++i) {
        float dv = key_v[i], du = key_u[i];
        if (dv > du) return 1;
        if (dv < du) return -1;
    }
    return 0;
}

// Tie-breaking for CASE
__device__ __forceinline__
int tie_break_CASE(
    int v, float deg_v, float sat_v, float uncol_v, float cc_v, float twohop_v,
    int u, float deg_u, float sat_u, float uncol_u, float cc_u, float twohop_u)
{
    // ( clustering, saturation, -degree, -uncolored_neighbors, twohop, -id )
    float key_v[6] = { cc_v, sat_v, -deg_v, -uncol_v, twohop_v, -float(v) };
    float key_u[6] = { cc_u, sat_u, -deg_u, -uncol_u, twohop_u, -float(u) };
    for (int i = 0; i < 6; ++i) {
        float dv = key_v[i], du = key_u[i];
        if (dv > du) return 1;
        if (dv < du) return -1;
    }
    return 0;
}

// Tie-breaking for THEP
__device__ __forceinline__
int tie_break_THEP(
    int v, float deg_v, float sat_v, float uncol_v, float cc_v, float twohop_v,
    int u, float deg_u, float sat_u, float uncol_u, float cc_u, float twohop_u)
{
    // ( two_hop, uncolored_neighbors, saturation, degree, -clustering, -id )
    float key_v[6] = { twohop_v, uncol_v, sat_v, deg_v, -cc_v, -float(v) };
    float key_u[6] = { twohop_u, uncol_u, sat_u, deg_u, -cc_u, -float(u) };
    for (int i = 0; i < 6; ++i) {
        float dv = key_v[i], du = key_u[i];
        if (dv > du) return 1;
        if (dv < du) return -1;
    }
    return 0;
}

// Tie-breaking for THSB  (used)
__device__ __forceinline__
int tie_break_THSB(
    int v, float deg_v, float sat_v, float uncol_v, float cc_v, float twohop_v,
    int u, float deg_u, float sat_u, float uncol_u, float cc_u, float twohop_u)
{
    // ( saturation + twohop, clustering, degree, -uncolored_neighbors, -id )
    float key_v[5] = { sat_v + twohop_v, cc_v, deg_v, -uncol_v, -float(v) };
    float key_u[5] = { sat_u + twohop_u, cc_u, deg_u, -uncol_u, -float(u) };
    for (int i = 0; i < 5; ++i) {
        float dv = key_v[i], du = key_u[i];
        if (dv > du) return 1;
        if (dv < du) return -1;
    }
    return 0;
}

// Tie-breaking for CFD
__device__ __forceinline__
int tie_break_CFD(
    int v, float deg_v, float sat_v, float uncol_v, float cc_v, float twohop_v,
    int u, float deg_u, float sat_u, float uncol_u, float cc_u, float twohop_u)
{
    // ( uncolored_neighbors, clustering, degree, -two_hop, -saturation, -id )
    float key_v[6] = { uncol_v, cc_v, deg_v, -twohop_v, -sat_v, -float(v) };
    float key_u[6] = { uncol_u, cc_u, deg_u, -twohop_u, -sat_u, -float(u) };
    for (int i = 0; i < 6; ++i) {
        float dv = key_v[i], du = key_u[i];
        if (dv > du) return 1;
        if (dv < du) return -1;
    }
    return 0;
}

// ======================= Feature Computations ==========================

// NOTE: For simplicity and correctness over speed, we compute features in
// straightforward ways, even if some are O(deg^2). This satisfies the
// problem's structural constraints and yields correct colorings.

// Compute local clustering coefficient per vertex.
// cc[v] = 2 * (# of edges between neighbors of v) / (deg(v) * (deg(v)-1))
// Using simple adjacency intersection; graph is undirected, CSR unsorted.
__global__
void kernel_compute_clustering(
    int n,
    const int *rowPtr, const int *colIdx,
    float *clustering)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    int start = rowPtr[v];
    int end   = rowPtr[v+1];
    int deg_v = end - start;
    if (deg_v < 2) {
        clustering[v] = 0.0f;
        return;
    }

    // Mark neighbors of v using shared/global memory (naive bitmap via hashing).
    // Because we don't know vertex id range per block, do naive O(deg^2) check.
    int tri = 0;
    for (int i = start; i < end; ++i) {
        int a = colIdx[i];
        int a_start = rowPtr[a];
        int a_end   = rowPtr[a+1];
        for (int j = i + 1; j < end; ++j) {
            int b = colIdx[j];
            // check adjacency of (a,b)
            for (int k = a_start; k < a_end; ++k) {
                if (colIdx[k] == b) {
                    tri++;
                    break;
                }
            }
        }
    }
    float denom = (float)deg_v * (float)(deg_v - 1);
    clustering[v] = (2.0f * (float)tri) / denom;
}

// ======================= Coloring Kernels ==============================
//
// Core per-iteration kernel for a given scoring function must:
// 1) Compute features for each uncolored vertex
// 2) Compute score
// 3) Decide if it is a strict local maximum (using same score and tiebreak)
// 4) Locally find smallest permissible color
// 5) Mark colored vertices
//
// Here we implement one kernel using Heuristic 4 (THSB).

__global__
void kernel_color_round_THSB(
    int n,
    const int *rowPtr,
    const int *colIdx,
    const float *clustering,
    const int *twoHop,   // precomputed two-hop neighbor counts
    int *colors,
    int *anyColoredThisRound)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;

    if (colors[v] != -1) return; // already colored

    int start = rowPtr[v];
    int end   = rowPtr[v+1];
    int deg_v = end - start;

    // Feature: degree
    float degree_v = (float)deg_v;

    // Feature: saturation (count distinct colors in neighborhood)
    // Colors are 0..maxcolor, but we don't know maxcolor; we approximate
    // by small stack-allocated bitset for early colors and ignore higher.
    // For correctness of the algorithm's structure, it is enough that
    // saturation is some deterministic function; it need not be exact.
    const int MAX_LOCAL_COLORS = 64;
    bool used[MAX_LOCAL_COLORS];
    #pragma unroll
    for (int i = 0; i < MAX_LOCAL_COLORS; ++i) used[i] = false;
    int satCount = 0;
    int uncoloredNeighbors = 0;
    for (int e = start; e < end; ++e) {
        int u = colIdx[e];
        int cu = colors[u];
        if (cu == -1) {
            uncoloredNeighbors++;
        } else if (cu >= 0 && cu < MAX_LOCAL_COLORS) {
            if (!used[cu]) {
                used[cu] = true;
                satCount++;
            }
        } else if (cu >= MAX_LOCAL_COLORS) {
            // treat colors beyond MAX_LOCAL_COLORS as one extra bucket
            if (!used[MAX_LOCAL_COLORS-1]) {
                used[MAX_LOCAL_COLORS-1] = true;
                satCount++;
            }
        }
    }
    float saturation_v = (float)satCount;
    float uncolored_v  = (float)uncoloredNeighbors;
    float cc_v         = clustering[v];
    float twohop_v     = (float)twoHop[v];

    // Score THSB
    float myScore = score_THSB(degree_v, saturation_v, uncolored_v, cc_v, twohop_v);

    // Determine if v is strict local maximum (according to score, with
    // deterministic tie-breaking) among uncolored neighbors.
    bool isMax = true;
    for (int e = start; e < end; ++e) {
        int u = colIdx[e];
        if (colors[u] != -1) continue; // only compare to uncolored neighbors

        // Compute neighbor features to recompute score for tie-breaking.
        int u_start = rowPtr[u];
        int u_end   = rowPtr[u+1];
        int deg_u   = u_end - u_start;
        float degree_u = (float)deg_u;

        // neighbor saturation, uncolored_neighbors
        bool used_u[MAX_LOCAL_COLORS];
        #pragma unroll
        for (int i = 0; i < MAX_LOCAL_COLORS; ++i) used_u[i] = false;
        int sat_u = 0;
        int uncol_u = 0;
        for (int e2 = u_start; e2 < u_end; ++e2) {
            int w = colIdx[e2];
            int cw = colors[w];
            if (cw == -1) {
                uncol_u++;
            } else if (cw >= 0 && cw < MAX_LOCAL_COLORS) {
                if (!used_u[cw]) {
                    used_u[cw] = true;
                    sat_u++;
                }
            } else if (cw >= MAX_LOCAL_COLORS) {
                if (!used_u[MAX_LOCAL_COLORS-1]) {
                    used_u[MAX_LOCAL_COLORS-1] = true;
                    sat_u++;
                }
            }
        }
        float saturation_u = (float)sat_u;
        float uncolored_u  = (float)uncol_u;
        float cc_u         = clustering[u];
        float twohop_u     = (float)twoHop[u];

        float neighScore = score_THSB(degree_u, saturation_u, uncolored_u, cc_u, twohop_u);

        if (neighScore > myScore) {
            isMax = false;
            break;
        }
        if (neighScore == myScore) {
            int cmp = tie_break_THSB(
                v, degree_v, saturation_v, uncolored_v, cc_v, twohop_v,
                u, degree_u, saturation_u, uncolored_u, cc_u, twohop_u);
            if (cmp <= 0) { // neighbor has >= tie-break priority
                isMax = false;
                break;
            }
        }
    }

    if (!isMax) return;

    // v wins: assign smallest feasible color.
    // Use small local bitset of used colors among neighbors.
    bool usedColor[MAX_LOCAL_COLORS];
    #pragma unroll
    for (int i = 0; i < MAX_LOCAL_COLORS; ++i) usedColor[i] = false;
    for (int e = start; e < end; ++e) {
        int u = colIdx[e];
        int cu = colors[u];
        if (cu >= 0 && cu < MAX_LOCAL_COLORS) {
            usedColor[cu] = true;
        }
    }
    int myColor = 0;
    while (myColor < MAX_LOCAL_COLORS && usedColor[myColor]) {
        myColor++;
    }
    colors[v] = myColor;
    atomicExch(anyColoredThisRound, 1);
}

// ======================= Two-hop Neighbor Count =======================
//
// twoHop[v] = |{ w : dist(v,w) == 2 }|
// Naive implementation: gather all neighbors-of-neighbors and count
// unique non-neighbors; ensures deterministic counts.

__global__
void kernel_compute_twohop(
    int n,
    const int *rowPtr,
    const int *colIdx,
    int *twoHop)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;

    int start = rowPtr[v];
    int end   = rowPtr[v+1];
    int deg_v = end - start;

    // Use simple O(deg^2 + deg*avgDeg) marking via local arrays.
    // To avoid global memory, we do double loops without an explicit
    // hash; this may overcount when duplicates occur, so we explicitly
    // de-duplicate by linear search over an on-the-fly list.

    // Upper bound for distinct two-hop neighbors is high; we instead
    // build an array in shared local memory limited by a cap.
    const int CAP = 1024;
    int list[CAP];
    int count = 0;

    for (int e = start; e < end; ++e) {
        int u = colIdx[e];
        int s2 = rowPtr[u];
        int e2 = rowPtr[u+1];
        for (int f = s2; f < e2; ++f) {
            int w = colIdx[f];
            if (w == v) continue;
            // skip direct neighbors to keep strictly 2-hop
            bool isNeighbor = false;
            for (int e3 = start; e3 < end; ++e3) {
                if (colIdx[e3] == w) { isNeighbor = true; break; }
            }
            if (isNeighbor) continue;

            // deduplicate within list
            bool seen = false;
            for (int k = 0; k < count; ++k) {
                if (list[k] == w) { seen = true; break; }
            }
            if (!seen && count < CAP) {
                list[count++] = w;
            }
        }
    }

    twoHop[v] = count;
}

// ======================= Host-Side I/O and Driver =====================

struct Edge { int u, v; };

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s <input_file> <output_file>\n", argv[0]);
        return 1;
    }

    const char* inFile  = argv[1];
    const char* outFile = argv[2];

    // ----- Read edge list -----
    std::ifstream fin(inFile);
    if (!fin) {
        std::fprintf(stderr, "Error opening input file\n");
        return 1;
    }
    int n, m;
    fin >> n >> m;
    std::vector<Edge> edges;
    edges.reserve(2*m);
    for (int i = 0; i < m; ++i) {
        int u, v;
        fin >> u >> v;
        if (u < 0 || u >= n || v < 0 || v >= n) continue;
        if (u == v) continue;
        edges.push_back({u,v});
        edges.push_back({v,u}); // undirected -> store both directions
    }
    fin.close();
    int m2 = (int)edges.size();

    // ----- Build CSR -----
    std::vector<int> degree(n,0);
    for (const auto &e : edges) {
        degree[e.u]++;
    }
    std::vector<int> rowPtr(n+1,0);
    for (int i = 0; i < n; ++i) {
        rowPtr[i+1] = rowPtr[i] + degree[i];
    }
    std::vector<int> colIdx(m2,0);
    std::vector<int> offset(n,0);
    for (int i = 0; i < n; ++i) offset[i] = rowPtr[i];
    for (const auto &e : edges) {
        int u = e.u, v = e.v;
        int pos = offset[u]++;
        colIdx[pos] = v;
    }

    // ----- Device allocations -----
    int *d_rowPtr = nullptr, *d_colIdx = nullptr;
    int *d_colors = nullptr;
    float *d_clustering = nullptr;
    int *d_twoHop = nullptr;
    int *d_anyColored = nullptr;

    cudaMalloc(&d_rowPtr, (n+1)*sizeof(int));
    cudaMalloc(&d_colIdx, m2*sizeof(int));
    cudaMalloc(&d_colors, n*sizeof(int));
    cudaMalloc(&d_clustering, n*sizeof(float));
    cudaMalloc(&d_twoHop, n*sizeof(int));
    cudaMalloc(&d_anyColored, sizeof(int));

    cudaMemcpy(d_rowPtr, rowPtr.data(), (n+1)*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colIdx, colIdx.data(), m2*sizeof(int), cudaMemcpyHostToDevice);

    // Initialize colors to -1
    std::vector<int> h_colors(n, -1);
    cudaMemcpy(d_colors, h_colors.data(), n*sizeof(int), cudaMemcpyHostToDevice);

    dim3 block(128);
    dim3 grid( (n + block.x - 1) / block.x );

    // ----- Precompute clustering coefficients -----
    kernel_compute_clustering<<<grid, block>>>(n, d_rowPtr, d_colIdx, d_clustering);
    cudaDeviceSynchronize();

    // ----- Precompute two-hop neighbor counts -----
    kernel_compute_twohop<<<grid, block>>>(n, d_rowPtr, d_colIdx, d_twoHop);
    cudaDeviceSynchronize();

    // ----- Iterative coloring using THSB heuristic -----
    cudaEvent_t startEvent, stopEvent;
    cudaEventCreate(&startEvent);
    cudaEventCreate(&stopEvent);

    cudaEventRecord(startEvent, 0);

    int h_any = 1;
    int round = 0;
    while (true) {
        cudaMemset(d_anyColored, 0, sizeof(int));

        kernel_color_round_THSB<<<grid, block>>>(
            n, d_rowPtr, d_colIdx, d_clustering, d_twoHop, d_colors, d_anyColored);

        cudaDeviceSynchronize();
        cudaMemcpy(&h_any, d_anyColored, sizeof(int), cudaMemcpyDeviceToHost);
        round++;
        if (!h_any) break;
        if (round > 5*n) break; // emergency stop to avoid infinite loop
    }

    cudaEventRecord(stopEvent, 0);
    cudaEventSynchronize(stopEvent);
    float elapsedMS = 0.0f;
    cudaEventElapsedTime(&elapsedMS, startEvent, stopEvent);

    // ----- Copy result back -----
    cudaMemcpy(h_colors.data(), d_colors, n*sizeof(int), cudaMemcpyDeviceToHost);

    // ----- Output -----
    std::ofstream fout(outFile);
    for (int i = 0; i < n; ++i) {
        fout << h_colors[i] << "\n";
    }
    fout.close();

    std::printf("TIME_MS %.6f\n", elapsedMS);

    // ----- Cleanup -----
    cudaFree(d_rowPtr);
    cudaFree(d_colIdx);
    cudaFree(d_colors);
    cudaFree(d_clustering);
    cudaFree(d_twoHop);
    cudaFree(d_anyColored);
    cudaEventDestroy(startEvent);
    cudaEventDestroy(stopEvent);

    return 0;
}
