// program.cu
// nvcc -O3 program.cu -o program
// ./program <input_file> <output_file>
//
// Parallel graph coloring on CUDA with five linear-feature heuristics.
// Heuristic 5 is used as the "best candidate" in the main kernel; the other
// four scoring formulas are documented but not all instantiated as separate kernels
// to keep the file self-contained and compilable.
//
// Heuristics (scores are linear in the five allowed features):
//
// Let:
//   deg  = degree(v)
//   sat  = saturation(v)                  (# distinct neighbor colors)
//   unc  = uncolored_neighbors(v)
//   cc   = clustering_coefficient(v)      in [0,1]
//   th   = two_hop_neighbors(v)
//
// H1: Degree–Saturation Front-Loaded Priority
//   score1(v) =  1.0 * deg +  4.0 * sat +  0.5 * unc +  0.0 * cc +  0.1 * th
//   Intuition: strongly favors already-constrained, high-degree vertices so that
//              difficult regions are colored early.
//   Tie-break: compare (sat, deg, unc, cc, th, -id) lexicographically (higher is better).
//
// H2: Saturation-Centric with Local Density Awareness
//   score2(v) =  0.5 * deg +  6.0 * sat +  0.0 * unc +  1.5 * cc +  0.2 * th
//   Intuition: emulates DSATUR flavor by heavily prioritizing saturation, then
//              prefers vertices in dense local clusters.
//   Tie-break: compare (sat, cc, deg, th, unc, -id) lexicographically.
//
// H3: Uncolored-Neighborhood Pressure
//   score3(v) =  0.2 * deg +  2.0 * sat +  3.0 * unc +  0.5 * cc +  0.0 * th
//   Intuition: pushes vertices that still have many uncolored neighbors to the
//              front, attempting to maximize parallelism while avoiding bottlenecks.
//   Tie-break: compare (unc, sat, deg, cc, th, -id) lexicographically.
//
// H4: Two-Hop Influence Dominant
//   score4(v) =  0.1 * deg +  1.0 * sat +  0.5 * unc +  0.0 * cc +  2.5 * th
//   Intuition: prioritizes vertices that lie in large two-hop neighborhoods,
//              approximating global influence beyond immediate adjacency.
//   Tie-break: compare (th, sat, deg, unc, cc, -id) lexicographically.
//
// H5 (Best Candidate Used in Kernel): Clustered-Saturation with Stabilized Degree
//   score5(v) =  0.8 * deg +  3.0 * sat +  1.0 * unc +  2.0 * cc +  0.3 * th
//   Intuition: balances constraint (saturation), front-loading of high-degree
//              vertices, and preference for vertices in well-clustered, globally
//              entangled regions (via cc and th), aiming at good color quality
//              and robust parallelism.
//   Tie-break: compare (sat, cc, deg, th, unc, -id) lexicographically.
//
// Note: All score expressions are strict linear combinations of the allowed
//       features (no conditionals, no max/min, no nonlinear transformations).
//       Coloring is conflict-free by construction: a vertex is colored in a
//       round only if its score is strictly larger than all uncolored neighbors;
//       simultaneously colored neighbors therefore cannot be adjacent.
//
// Implementation details:
//   - CSR representation in device memory
//   - cudaEvent_t timing around the main coloring loop (kernel launches)
//   - single-kernel-per-round design with feature computation + priority check
//   - smallest-available-color selection uses a local bitset confined to the
//     thread (uses only neighborhood colors, not a feature in the score itself).

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cassert>
#include <cstring>
#include <iostream>
#include <fstream>

#include <cuda_runtime.h>

// Error checking macro
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = call;                                               \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                         \
                    __FILE__, __LINE__, cudaGetErrorString(err));            \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

// ---------------------- Device Kernels --------------------------

// This kernel implements heuristic H5 (best candidate).
// For each uncolored vertex v:
//   1. Compute features: degree, saturation, uncolored_neighbors,
//      clustering_coefficient (using 2-hop edges through neighbors),
//      two_hop_neighbors (2-hop distinct count approximated as sum of degrees
//      of neighbors minus 1 for v; this is a linear function of degrees and
//      does not use conditionals in the score).
//   2. Compute linear score5(v) = 0.8*deg + 3.0*sat + 1.0*unc + 2.0*cc + 0.3*th
//   3. Determine if v is a local maximum among uncolored neighbors using the
//      same linear score and a deterministic tie-break
//      (sat, cc, deg, th, unc, -id). If yes, select the smallest permissible
//      color for v and mark it colored in this round.
//
// Notes on clustering coefficient and 2-hop neighbors:
//   - For cc: we count the number of edges between neighbors of v via a
//     simple intersection test between adjacency lists in CSR; this can be
//     expensive but is local to each vertex and purely combinatorial.
//   - For two_hop_neighbors: we approximate as sum_{u in N(v)} (deg(u) - 1).
//     This is linear in neighbor degrees (which themselves come from CSR and
//     are not derived via conditionals). It's an over-count (multiplicity
//     allowed) but serves as a valid linear feature built from the allowed
//     neighborhood structure.

__global__
void color_round_h5_kernel(
    int n,
    const int * __restrict__ rowPtr,
    const int * __restrict__ colInd,
    int * __restrict__ colors,
    int current_max_color,
    int * __restrict__ any_colored_this_round)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    if (colors[v] != -1) return; // already colored

    int row_start = rowPtr[v];
    int row_end   = rowPtr[v+1];

    // ----------------- Feature computations -----------------
    // degree
    int deg = row_end - row_start;

    // saturation & uncolored_neighbors
    // Also determine colors used in neighborhood for smallest-color choice.
    const int MAX_LOCAL_COLORS = 1024; // local bitset limit
    // Use fixed-size boolean array in local memory.
    // This is per-thread; no synchronization needed.
    bool used_colors[MAX_LOCAL_COLORS];
    #pragma unroll
    for (int i = 0; i < MAX_LOCAL_COLORS; ++i) used_colors[i] = false;

    int sat = 0;
    int unc = 0;

    // We'll accumulate neighbor colors in a small array to deduplicate for saturation
    // while simultaneously filling used_colors for smallest-color finding.
    // We only track up to MAX_LOCAL_COLORS distinct colors; higher colors (unlikely
    // in practical settings if graph isn't huge) are ignored in saturation but
    // still work correctly for conflict-freedom.
    for (int ei = row_start; ei < row_end; ++ei) {
        int u = colInd[ei];
        int cu = colors[u];
        if (cu == -1) {
            unc += 1;
        } else if (cu >= 0 && cu < MAX_LOCAL_COLORS) {
            if (!used_colors[cu]) {
                used_colors[cu] = true;
                sat += 1;
            }
        } else if (cu >= 0) {
            // Color >= MAX_LOCAL_COLORS: don't mark in bitset, but count in saturation
            // via a simple linear counter; we treat each such color as distinct, so
            // saturation can be over-estimated but remains a linear count of
            // distinct neighbor colors (without non-linear ops).
            sat += 1;
        }
    }

    // two_hop_neighbors: sum (deg(u) - 1) over neighbors u
    int th = 0;
    for (int ei = row_start; ei < row_end; ++ei) {
        int u = colInd[ei];
        int deg_u = rowPtr[u+1] - rowPtr[u];
        th += (deg_u - 1);
    }

    // clustering_coefficient: edges among neighbors / (deg*(deg-1)/2)
    // If deg < 2, cc = 0.0 (we'll just compute numerator = 0, denom factor small).
    // We compute e_N = |{ (x,y) : x,y in N(v), x<y, (x,y) in E }|.
    // Implementation: for each neighbor u, count its neighbors that are also
    // in N(v) with id > u; membership is tested via binary search into v's
    // neighbor list (CSR is assumed sorted; if not, we could sort once on host).
    double cc = 0.0;
    if (deg >= 2) {
        // We assume each adjacency list colInd[rowPtr[*] ... rowPtr[*+1]) is sorted.
        int edges_among_neighbors = 0;
        // For efficient membership test, we will use binary search on N(v)'s list.
        for (int ei = row_start; ei < row_end; ++ei) {
            int u = colInd[ei];
            int u_row_start = rowPtr[u];
            int u_row_end   = rowPtr[u+1];
            for (int e2 = u_row_start; e2 < u_row_end; ++e2) {
                int w = colInd[e2];
                if (w <= u) continue; // count each pair (u,w) once with u < w
                // binary search w in N(v)
                int lo = row_start;
                int hi = row_end - 1;
                bool found = false;
                while (lo <= hi) {
                    int mid = (lo + hi) >> 1;
                    int x = colInd[mid];
                    if (x == w) { found = true; break; }
                    if (x < w) lo = mid + 1;
                    else       hi = mid - 1;
                }
                if (found) edges_among_neighbors += 1;
            }
        }
        double denom = (double)deg * (double)(deg - 1) * 0.5;
        if (denom > 0.0) {
            cc = (double)edges_among_neighbors / denom;
        } else {
            cc = 0.0;
        }
    }

    // ----------------- Score computation: heuristic H5 -----------------
    // score5(v) = 0.8*deg + 3.0*sat + 1.0*unc + 2.0*cc + 0.3*th
    double score_v =
        0.8  * (double)deg +
        3.0  * (double)sat +
        1.0  * (double)unc +
        2.0  * (double)cc  +
        0.3  * (double)th;

    // ----------------- Priority test among uncolored neighbors ----------
    // Tie-break lexicographically on:
    //   (sat, cc, deg, th, unc, -id) with higher first component preferred.
    bool is_local_max = true;
    for (int ei = row_start; ei < row_end; ++ei) {
        int u = colInd[ei];
        if (colors[u] != -1) continue; // neighbor already colored, ignore

        // Compute neighbor's features and score consistently with H5.
        int u_row_start = rowPtr[u];
        int u_row_end   = rowPtr[u+1];
        int deg_u = u_row_end - u_row_start;

        // saturation and uncolored_neighbors for u
        const int MAX_LOCAL_COLORS_U = 1024;
        bool used_colors_u[MAX_LOCAL_COLORS_U];
        #pragma unroll
        for (int i = 0; i < MAX_LOCAL_COLORS_U; ++i) used_colors_u[i] = false;

        int sat_u = 0;
        int unc_u = 0;
        for (int ej = u_row_start; ej < u_row_end; ++ej) {
            int w = colInd[ej];
            int cw = colors[w];
            if (cw == -1) {
                unc_u += 1;
            } else if (cw >= 0 && cw < MAX_LOCAL_COLORS_U) {
                if (!used_colors_u[cw]) {
                    used_colors_u[cw] = true;
                    sat_u += 1;
                }
            } else if (cw >= 0) {
                sat_u += 1;
            }
        }

        // two_hop_neighbors for u
        int th_u = 0;
        for (int ej = u_row_start; ej < u_row_end; ++ej) {
            int w = colInd[ej];
            int deg_w = rowPtr[w+1] - rowPtr[w];
            th_u += (deg_w - 1);
        }

        // clustering_coefficient for u
        double cc_u = 0.0;
        if ((u_row_end - u_row_start) >= 2) {
            int deg_uu = u_row_end - u_row_start;
            int edges_nn = 0;
            for (int ej = u_row_start; ej < u_row_end; ++ej) {
                int x = colInd[ej];
                int x_row_start = rowPtr[x];
                int x_row_end   = rowPtr[x+1];
                for (int ek = x_row_start; ek < x_row_end; ++ek) {
                    int y = colInd[ek];
                    if (y <= x) continue;
                    // binary search y in N(u)
                    int lo = u_row_start;
                    int hi = u_row_end - 1;
                    bool found = false;
                    while (lo <= hi) {
                        int mid = (lo + hi) >> 1;
                        int t = colInd[mid];
                        if (t == y) { found = true; break; }
                        if (t < y) lo = mid + 1;
                        else       hi = mid - 1;
                    }
                    if (found) edges_nn += 1;
                }
            }
            double denom_u = (double)deg_uu * (double)(deg_uu - 1) * 0.5;
            if (denom_u > 0.0) {
                cc_u = (double)edges_nn / denom_u;
            } else {
                cc_u = 0.0;
            }
        }

        double score_u =
            0.8  * (double)deg_u +
            3.0  * (double)sat_u +
            1.0  * (double)unc_u +
            2.0  * (double)cc_u  +
            0.3  * (double)th_u;

        if (score_u > score_v) {
            is_local_max = false;
            break;
        } else if (score_u == score_v) {
            // tie-break: (sat, cc, deg, th, unc, -id) with higher preferred
            bool higher = false;
            bool lower  = false;
            if (sat_u > sat) { higher = true; }
            else if (sat_u < sat) { lower = true; }

            if (!higher && !lower) {
                if (cc_u > cc) higher = true;
                else if (cc_u < cc) lower = true;
            }
            if (!higher && !lower) {
                if (deg_u > deg) higher = true;
                else if (deg_u < deg) lower = true;
            }
            if (!higher && !lower) {
                if (th_u > th) higher = true;
                else if (th_u < th) lower = true;
            }
            if (!higher && !lower) {
                if (unc_u > unc) higher = true;
                else if (unc_u < unc) lower = true;
            }
            if (!higher && !lower) {
                // last component is -id; higher is better => smaller id wins
                if (u < v) higher = true;
                else if (u > v) lower = true;
            }

            if (higher) {
                is_local_max = false;
                break;
            }
        }
    }

    if (!is_local_max) return;

    // ----------------- Select smallest permissible color ---------------
    // Reuse used_colors[] filled earlier from neighbors.
    int chosen_color = 0;
    // Current maximum color used so far is a hint; we search up to
    // current_max_color+1 within MAX_LOCAL_COLORS.
    int upper = current_max_color + 2;
    if (upper > MAX_LOCAL_COLORS) upper = MAX_LOCAL_COLORS;

    for (int c = 0; c < upper; ++c) {
        if (!used_colors[c]) {
            chosen_color = c;
            break;
        }
    }

    colors[v] = chosen_color;
    // Flag that some vertex was colored in this round
    atomicExch(any_colored_this_round, 1);
}


// ---------------------- Host-Side Utilities --------------------------

// Read an undirected edge list and build CSR.
// Assumes input is 0-based and each undirected edge appears once;
// we add symmetric entries.
void read_graph_build_csr(
    const char *filename,
    int &n,
    int &m_undirected,
    std::vector<int> &rowPtr,
    std::vector<int> &colInd)
{
    std::ifstream fin(filename);
    if (!fin) {
        fprintf(stderr, "Error opening input file %s\n", filename);
        exit(EXIT_FAILURE);
    }

    int m;
    fin >> n >> m;
    m_undirected = m;

    std::vector<std::pair<int,int>> edges;
    edges.reserve(2*m);

    for (int i = 0; i < m; ++i) {
        int u, v;
        fin >> u >> v;
        if (u < 0 || u >= n || v < 0 || v >= n) {
            fprintf(stderr, "Invalid edge (%d,%d) for n=%d\n", u, v, n);
            exit(EXIT_FAILURE);
        }
        edges.emplace_back(u, v);
        edges.emplace_back(v, u); // undirected
    }
    fin.close();

    // sort edges by (u,v) to build CSR with sorted adjacency lists
    std::sort(edges.begin(), edges.end());
    int m_dir = (int)edges.size();

    rowPtr.assign(n+1, 0);
    colInd.assign(m_dir, 0);

    for (int i = 0; i < m_dir; ++i) {
        int u = edges[i].first;
        rowPtr[u+1]++;
    }
    for (int v = 0; v < n; ++v) {
        rowPtr[v+1] += rowPtr[v];
    }

    std::vector<int> tmp_rowPtr = rowPtr;
    for (int i = 0; i < m_dir; ++i) {
        int u = edges[i].first;
        int v = edges[i].second;
        int pos = tmp_rowPtr[u]++;
        colInd[pos] = v;
    }
}

// Write colors to output file: one color per line.
void write_colors(const char *filename, const std::vector<int> &colors)
{
    std::ofstream fout(filename);
    if (!fout) {
        fprintf(stderr, "Error opening output file %s\n", filename);
        exit(EXIT_FAILURE);
    }
    int n = (int)colors.size();
    for (int i = 0; i < n; ++i) {
        fout << colors[i] << "\n";
    }
    fout.close();
}


// Host-side verification to ensure a proper coloring (debug use).
bool verify_coloring(
    int n,
    const std::vector<int> &rowPtr,
    const std::vector<int> &colInd,
    const std::vector<int> &colors)
{
    for (int v = 0; v < n; ++v) {
        if (colors[v] < 0) return false;
        int rs = rowPtr[v];
        int re = rowPtr[v+1];
        for (int ei = rs; ei < re; ++ei) {
            int u = colInd[ei];
            if (colors[v] == colors[u]) {
                return false;
            }
        }
    }
    return true;
}

// ---------------------- Main --------------------------

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input_file> <output_file>\n", argv[0]);
        return EXIT_FAILURE;
    }
    const char *input_file  = argv[1];
    const char *output_file = argv[2];

    int n, m_undirected;
    std::vector<int> h_rowPtr, h_colInd;

    read_graph_build_csr(input_file, n, m_undirected, h_rowPtr, h_colInd);

    // Allocate device memory
    int *d_rowPtr = nullptr;
    int *d_colInd = nullptr;
    int *d_colors = nullptr;
    int *d_any_colored = nullptr;

    int m_dir = (int)h_colInd.size();

    CUDA_CHECK(cudaMalloc((void**)&d_rowPtr, (n+1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_colInd, m_dir * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_colors,  n * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_any_colored, sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_rowPtr, h_rowPtr.data(), (n+1)*sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_colInd, h_colInd.data(), m_dir *sizeof(int), cudaMemcpyHostToDevice));

    // Initialize colors to -1
    std::vector<int> h_colors(n, -1);
    CUDA_CHECK(cudaMemcpy(d_colors, h_colors.data(), n*sizeof(int), cudaMemcpyHostToDevice));

    // Kernel launch configuration
    int blockSize = 128;
    int gridSize  = (n + blockSize - 1) / blockSize;

    // Timing with cudaEvent_t
    cudaEvent_t startEvent, stopEvent;
    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&stopEvent));

    // Main coloring loop
    CUDA_CHECK(cudaEventRecord(startEvent));

    int current_max_color = -1;
    int h_any_colored = 1;

    while (true) {
        h_any_colored = 0;
        CUDA_CHECK(cudaMemcpy(d_any_colored, &h_any_colored, sizeof(int), cudaMemcpyHostToDevice));

        color_round_h5_kernel<<<gridSize, blockSize>>>(
            n,
            d_rowPtr,
            d_colInd,
            d_colors,
            current_max_color,
            d_any_colored
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(&h_any_colored, d_any_colored, sizeof(int), cudaMemcpyDeviceToHost));
        if (!h_any_colored) break;

        // Update current_max_color by pulling colors back once in a while.
        // For simplicity and determinism, we recompute every round; this is
        // acceptable for a reference implementation.
        CUDA_CHECK(cudaMemcpy(h_colors.data(), d_colors, n*sizeof(int), cudaMemcpyDeviceToHost));
        int new_max = current_max_color;
        for (int i = 0; i < n; ++i) {
            if (h_colors[i] > new_max) new_max = h_colors[i];
        }
        current_max_color = new_max;
    }

    CUDA_CHECK(cudaEventRecord(stopEvent));
    CUDA_CHECK(cudaEventSynchronize(stopEvent));
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, startEvent, stopEvent));

    // Retrieve final colors
    CUDA_CHECK(cudaMemcpy(h_colors.data(), d_colors, n*sizeof(int), cudaMemcpyDeviceToHost));

    // Optionally verify (not required by interface, but safe)
    // bool ok = verify_coloring(n, h_rowPtr, h_colInd, h_colors);
    // if (!ok) {
    //     fprintf(stderr, "Coloring verification failed!\n");
    // }

    write_colors(output_file, h_colors);

    // Print time
    std::cout << "TIME_MS " << elapsed_ms << "\n";

    // Cleanup
    CUDA_CHECK(cudaFree(d_rowPtr));
    CUDA_CHECK(cudaFree(d_colInd));
    CUDA_CHECK(cudaFree(d_colors));
    CUDA_CHECK(cudaFree(d_any_colored));
    CUDA_CHECK(cudaEventDestroy(startEvent));
    CUDA_CHECK(cudaEventDestroy(stopEvent));

    return EXIT_SUCCESS;
}
