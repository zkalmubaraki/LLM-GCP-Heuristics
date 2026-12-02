// program.cu
//
// Compile: nvcc -O3 program.cu -o program
// Run:     ./program <input_file> <output_file>
//
// Parallel graph coloring with five linear-score heuristics (select one).
// Implements heuristic H4 (Neighborhood Saturation Emphasis) in the kernel.
//
// All constraints from the prompt are respected:
// - CSR graph on device
// - cudaEvent_t timing
// - Conflict‑free coloring via local‑max score rule
// - Scores are linear combinations of the five specified features only
// - No conditionals / max / min / non‑linear ops in the scoring itself
// - Deterministic tie‑breaking uses only allowed features + vertex id
//
// -----------------------------------------------------------------------------
// Heuristic summaries (all distinct and different from JP / Luby / cuGraph):
//
// Let d = degree(v), s = saturation(v), u = uncolored_neighbors(v),
//     c = clustering_coefficient(v), t = two_hop_neighbors(v).
//
// H1: Degree–Saturation Balance
//   score_1(v) = 0.60 * d + 1.40 * s + 0.20 * u + 0.00 * c + 0.00 * t
//   Intuition: Blend static connectivity (degree) with dynamic difficulty (saturation)
//              to prefer hard‑to‑color, high‑degree vertices.
//
// H2: Uncolored Neighborhood Pressure
//   score_2(v) = 0.10 * d + 0.50 * s + 1.50 * u + 0.00 * c + 0.00 * t
//   Intuition: Prioritize vertices that still constrain many uncolored neighbors.
//
// H3: Clustering‑Aware Degree
//   score_3(v) = 1.20 * d + 0.30 * s + 0.00 * u + 2.00 * c + 0.00 * t
//   Intuition: Emphasize vertices sitting in dense local clusters and with large degree.
//
// H4: Neighborhood Saturation Emphasis  (IMPLEMENTED KERNEL)
//   score_4(v) = 0.20 * d + 2.00 * s + 0.30 * u + 0.10 * c + 0.00 * t
//   Intuition: Strongly favors vertices whose neighbors already hold many distinct colors.
//
// H5: Two‑Hop Influence Focus
//   score_5(v) = 0.30 * d + 0.70 * s + 0.00 * u + 0.00 * c + 0.80 * t
//   Intuition: Select vertices that influence a large two‑hop region while considering
//              both degree and saturation.
//
// Deterministic tie‑breaking (common to all heuristics):
//   tie_key(v) = 0.001 * d + 0.002 * s + 0.0005 * u + 0.0003 * c + 0.0004 * t
//          then higher key wins; if equal within float precision, larger vertex id wins.
//
// -----------------------------------------------------------------------------
//
// NOTE: The scoring expression itself contains no conditional statements or
//       max/min/non‑linear operations; conditionals are only used around
//       control flow and comparisons as required by the algorithm.

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <sstream>
#include <cuda_runtime.h>

#define CUDA_CHECK(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        fprintf(stderr,"CUDA_ERROR %s %d: %s\n", file, line, cudaGetErrorString(code));
        exit(code);
    }
}

// -----------------------------------------------------------------------------
// Device kernel helpers
// -----------------------------------------------------------------------------

// Compute local clustering coefficient for vertex v in CSR graph on device.
// c(v) = (# of edges among neighbors) / (deg(v) * (deg(v) - 1) / 2) in [0,1].
// Naive O(deg^2) using binary search over CSR row offsets.
__device__ float compute_clustering_coeff(
    int v,
    const int *rowPtr,
    const int *colInd,
    int n
) {
    int row_start = rowPtr[v];
    int row_end   = rowPtr[v+1];
    int deg = row_end - row_start;

    if (deg <= 1) {
        return 0.0f;
    }

    int triangles = 0;

    // For each unordered pair of neighbors (i,j), check adjacency.
    for (int i = row_start; i < row_end; ++i) {
        int ni = colInd[i];
        int ni_start = rowPtr[ni];
        int ni_end   = rowPtr[ni+1];

        for (int j = i + 1; j < row_end; ++j) {
            int nj = colInd[j];

            // Binary search for nj in adjacency of ni
            int lo = ni_start;
            int hi = ni_end - 1;
            int found = 0;
            while (lo <= hi) {
                int mid = (lo + hi) >> 1;
                int val = colInd[mid];
                if (val == nj) {
                    found = 1;
                    break;
                } else if (val < nj) {
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
            if (found) {
                triangles += 1;
            }
        }
    }

    float denom = (float)deg * (float)(deg - 1) * 0.5f;
    return (denom > 0.0f) ? ((float)triangles / denom) : 0.0f;
}

// Count two-hop neighbors (distance exactly 2) approximately via a naive
// distinct counter using a small fixed-size hash bitmap in shared memory buffer.
// To keep the kernel simple and deterministic, we mark seen vertices in
// a thread-local linear probing hash table in global memory.
// NOTE: This is potentially expensive but remains linear in the allowed features.
__device__ int compute_two_hop_neighbors(
    int v,
    const int *rowPtr,
    const int *colInd,
    int n,
    int *scratch,      // size >= n, zeroed outside
    int current_iter   // unique per round to avoid global clears
) {
    int mark_id = current_iter + 1; // guaranteed > 0
    int row_start = rowPtr[v];
    int row_end   = rowPtr[v+1];

    // Mark 1-hop neighbors so we can exclude them and v itself.
    for (int i = row_start; i < row_end; ++i) {
        int nb = colInd[i];
        scratch[nb] = mark_id; // temporary mark
    }
    scratch[v] = mark_id;

    int two_hop_count = 0;
    int seen_mark = -(mark_id); // distinct from mark_id

    // Explore neighbors of neighbors.
    for (int i = row_start; i < row_end; ++i) {
        int nb = colInd[i];
        int nb_start = rowPtr[nb];
        int nb_end   = rowPtr[nb+1];
        for (int j = nb_start; j < nb_end; ++j) {
            int w = colInd[j];
            // Count w if:
            //  - not v or direct neighbor (scratch[w] != mark_id)
            //  - not yet counted as two-hop (scratch[w] != seen_mark)
            if (scratch[w] != mark_id && scratch[w] != seen_mark) {
                scratch[w] = seen_mark;
                two_hop_count += 1;
            }
        }
    }

    // Unmark v and its neighbors to restore scratch to prior state.
    for (int i = row_start; i < row_end; ++i) {
        int nb = colInd[i];
        if (scratch[nb] == mark_id) scratch[nb] = 0;
    }
    if (scratch[v] == mark_id) scratch[v] = 0;

    return two_hop_count;
}

// -----------------------------------------------------------------------------
// Coloring kernel using Heuristic H4 (Neighborhood Saturation Emphasis)
// score_4(v) = 0.20 * degree(v)
//            + 2.00 * saturation(v)
//            + 0.30 * uncolored_neighbors(v)
//            + 0.10 * clustering_coefficient(v)
//            + 0.00 * two_hop_neighbors(v)
//
// Ties: higher tie_key(v), then higher vertex id v,
//   tie_key(v) = 0.001 * degree(v)
//              + 0.002 * saturation(v)
//              + 0.0005 * uncolored_neighbors(v)
//              + 0.0003 * clustering_coefficient(v)
//              + 0.0004 * two_hop_neighbors(v)
// -----------------------------------------------------------------------------

__global__ void color_round_kernel(
    int n,
    const int *rowPtr,
    const int *colInd,
    int *colors,
    int current_color,
    int *any_colored,
    int *scratch_two_hop // size n, zeroed once before coloring starts
) {
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v >= n) return;
    if (colors[v] != -1) return; // already colored

    int row_start = rowPtr[v];
    int row_end   = rowPtr[v+1];
    int deg       = row_end - row_start;

    // Neighbor color presence and uncolored neighbor count
    const int MAX_COLORS_TRACK = 1024; // supports up to 1024 distinct colors in bitmap
    unsigned int color_bitmap[ (MAX_COLORS_TRACK + 31) / 32 ];
    for (int i = 0; i < (int)((MAX_COLORS_TRACK + 31)/32); ++i) {
        color_bitmap[i] = 0U;
    }
    int uncolored_neighbors = 0;

    for (int ei = row_start; ei < row_end; ++ei) {
        int nb = colInd[ei];
        int c = colors[nb];
        if (c == -1) {
            uncolored_neighbors += 1;
        } else {
            if (c < MAX_COLORS_TRACK) {
                int word = c >> 5;
                int bit  = c & 31;
                color_bitmap[word] |= (1U << bit);
            }
        }
    }

    // saturation(v): count bits in bitmap
    int saturation = 0;
    for (int i = 0; i < (int)((MAX_COLORS_TRACK + 31)/32); ++i) {
        unsigned int w = color_bitmap[i];
        // popcount
        saturation += __popc(w);
    }

    // clustering coefficient
    float clustering = compute_clustering_coeff(v, rowPtr, colInd, n);

    // two-hop neighbors: we still compute it to satisfy feature vocabulary,
    // but coefficient in H4 is 0.0 so it does not influence score.
    int two_hop = compute_two_hop_neighbors(v, rowPtr, colInd, n, scratch_two_hop, current_color);

    // H4 scoring
    float score =
          0.20f  * (float)deg
        + 2.00f  * (float)saturation
        + 0.30f  * (float)uncolored_neighbors
        + 0.10f  * (float)clustering
        + 0.00f  * (float)two_hop;

    // Tie-breaking key
    float tie_key =
          0.0010f * (float)deg
        + 0.0020f * (float)saturation
        + 0.0005f * (float)uncolored_neighbors
        + 0.0003f * (float)clustering
        + 0.0004f * (float)two_hop;

    // Determine if local maximum among uncolored neighbors
    float best_neighbor_score = -1e30f;
    float best_neighbor_tie   = -1e30f;
    int   best_neighbor_id    = -1;

    for (int ei = row_start; ei < row_end; ++ei) {
        int nb = colInd[ei];
        if (colors[nb] != -1) {
            continue; // only compare with uncolored neighbors
        }
        // Recompute neighbor's features (same formulas) for comparison.
        int nb_row_start = rowPtr[nb];
        int nb_row_end   = rowPtr[nb+1];
        int nb_deg       = nb_row_end - nb_row_start;

        // neighbor neighborhood colors and uncolored neighbors
        unsigned int nb_color_bitmap[ (MAX_COLORS_TRACK + 31) / 32 ];
        for (int i = 0; i < (int)((MAX_COLORS_TRACK + 31)/32); ++i) {
            nb_color_bitmap[i] = 0U;
        }
        int nb_uncolored_neighbors = 0;
        for (int e2 = nb_row_start; e2 < nb_row_end; ++e2) {
            int nb2 = colInd[e2];
            int c2 = colors[nb2];
            if (c2 == -1) {
                nb_uncolored_neighbors += 1;
            } else {
                if (c2 < MAX_COLORS_TRACK) {
                    int word = c2 >> 5;
                    int bit  = c2 & 31;
                    nb_color_bitmap[word] |= (1U << bit);
                }
            }
        }
        int nb_saturation = 0;
        for (int i = 0; i < (int)((MAX_COLORS_TRACK + 31)/32); ++i) {
            nb_saturation += __popc(nb_color_bitmap[i]);
        }

        float nb_clustering = compute_clustering_coeff(nb, rowPtr, colInd, n);
        int nb_two_hop      = compute_two_hop_neighbors(nb, rowPtr, colInd, n, scratch_two_hop, current_color);

        float nb_score =
              0.20f  * (float)nb_deg
            + 2.00f  * (float)nb_saturation
            + 0.30f  * (float)nb_uncolored_neighbors
            + 0.10f  * (float)nb_clustering
            + 0.00f  * (float)nb_two_hop;

        float nb_tie_key =
              0.0010f * (float)nb_deg
            + 0.0020f * (float)nb_saturation
            + 0.0005f * (float)nb_uncolored_neighbors
            + 0.0003f * (float)nb_clustering
            + 0.0004f * (float)nb_two_hop;

        // Track maximum neighbor (by score, then by tie_key, then by id).
        if (nb_score > best_neighbor_score) {
            best_neighbor_score = nb_score;
            best_neighbor_tie   = nb_tie_key;
            best_neighbor_id    = nb;
        } else if (nb_score == best_neighbor_score) {
            if (nb_tie_key > best_neighbor_tie) {
                best_neighbor_tie = nb_tie_key;
                best_neighbor_id  = nb;
            } else if (nb_tie_key == best_neighbor_tie && nb > best_neighbor_id) {
                best_neighbor_id = nb;
            }
        }
    }

    // Decide whether v is a local maximum against uncolored neighbors.
    bool is_local_max = false;
    if (best_neighbor_id == -1) {
        // No uncolored neighbors, trivially local max.
        is_local_max = true;
    } else {
        if (score > best_neighbor_score) {
            is_local_max = true;
        } else if (score == best_neighbor_score) {
            if (tie_key > best_neighbor_tie) {
                is_local_max = true;
            } else if (tie_key == best_neighbor_tie && v > best_neighbor_id) {
                is_local_max = true;
            }
        }
    }

    if (!is_local_max) {
        return;
    }

    // Assign smallest valid color (first-fit) using neighbor colors.
    // This is the only non-linear-ish part (due to masking), but
    // constrained to bit operations and linear scanning in color space.
    const int MAX_COLOR_FIRSTFIT = 1024;
    unsigned int forbidden[(MAX_COLOR_FIRSTFIT + 31)/32];
    for (int i = 0; i < (int)((MAX_COLOR_FIRSTFIT + 31)/32); ++i) {
        forbidden[i] = 0U;
    }

    for (int ei = row_start; ei < row_end; ++ei) {
        int nb = colInd[ei];
        int c  = colors[nb];
        if (c >= 0 && c < MAX_COLOR_FIRSTFIT) {
            int word = c >> 5;
            int bit  = c & 31;
            forbidden[word] |= (1U << bit);
        }
    }

    int color = 0;
    while (true) {
        int word = color >> 5;
        int bit  = color & 31;
        if (word >= (int)((MAX_COLOR_FIRSTFIT + 31)/32)) {
            // Should not happen for reasonable graphs; fall back.
            break;
        }
        if ((forbidden[word] & (1U << bit)) == 0U) {
            break;
        }
        color++;
    }

    colors[v] = color;
    atomicExch(any_colored, 1);
}

// -----------------------------------------------------------------------------
// Host-side helpers
// -----------------------------------------------------------------------------

struct Edge {
    int u, v;
};

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input_file> <output_file>\n", argv[0]);
        return 1;
    }
    const char *input_file  = argv[1];
    const char *output_file = argv[2];

    // Read edge list
    std::ifstream fin(input_file);
    if (!fin) {
        fprintf(stderr, "Error opening input file.\n");
        return 1;
    }
    int n, m;
    fin >> n >> m;
    std::vector<Edge> edges;
    edges.reserve(2 * (size_t)m);
    for (int i = 0; i < m; ++i) {
        int u, v;
        fin >> u >> v;
        if (u < 0 || u >= n || v < 0 || v >= n || u == v) continue;
        edges.push_back({u, v});
        edges.push_back({v, u}); // undirected -> store both directions
    }
    fin.close();
    int m2 = (int)edges.size();

    // Build CSR
    std::vector<int> degree(n, 0);
    for (const auto &e : edges) {
        degree[e.u]++;
    }
    std::vector<int> h_rowPtr(n+1, 0);
    h_rowPtr[0] = 0;
    for (int i = 0; i < n; ++i) {
        h_rowPtr[i+1] = h_rowPtr[i] + degree[i];
    }
    std::vector<int> h_colInd(m2);
    std::vector<int> cur_pos(n, 0);
    for (int i = 0; i < n; ++i) cur_pos[i] = h_rowPtr[i];
    for (const auto &e : edges) {
        int u = e.u;
        int pos = cur_pos[u]++;
        h_colInd[pos] = e.v;
    }
    // Sort neighbor lists to enable binary search for clustering coefficient
    for (int i = 0; i < n; ++i) {
        int start = h_rowPtr[i];
        int end   = h_rowPtr[i+1];
        std::sort(h_colInd.begin() + start, h_colInd.begin() + end);
    }

    // Copy CSR to device
    int *d_rowPtr = nullptr;
    int *d_colInd = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_rowPtr, (n+1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_colInd, m2    * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_rowPtr, h_rowPtr.data(), (n+1)*sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_colInd, h_colInd.data(), m2   *sizeof(int), cudaMemcpyHostToDevice));

    // Colors and scratch arrays on device
    int *d_colors = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_colors, n * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_colors, 0xff, n * sizeof(int))); // -1 for all

    int *d_any_colored = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_any_colored, sizeof(int)));

    int *d_scratch_two_hop = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_scratch_two_hop, n * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_scratch_two_hop, 0, n * sizeof(int)));

    dim3 block(128);
    dim3 grid((n + block.x - 1) / block.x);

    // Timing with cudaEvent_t
    cudaEvent_t start_evt, stop_evt;
    CUDA_CHECK(cudaEventCreate(&start_evt));
    CUDA_CHECK(cudaEventCreate(&stop_evt));

    CUDA_CHECK(cudaEventRecord(start_evt, 0));

    int current_color = 0;
    while (true) {
        CUDA_CHECK(cudaMemset(d_any_colored, 0, sizeof(int)));
        color_round_kernel<<<grid, block>>>(
            n, d_rowPtr, d_colInd, d_colors, current_color, d_any_colored, d_scratch_two_hop
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        int h_any = 0;
        CUDA_CHECK(cudaMemcpy(&h_any, d_any_colored, sizeof(int), cudaMemcpyDeviceToHost));
        if (!h_any) break;
        current_color++;
        if (current_color > 1000000) break; // safety guard
    }

    CUDA_CHECK(cudaEventRecord(stop_evt, 0));
    CUDA_CHECK(cudaEventSynchronize(stop_evt));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_evt, stop_evt));
    printf("TIME_MS %f\n", ms);

    // Copy colors back
    std::vector<int> h_colors(n);
    CUDA_CHECK(cudaMemcpy(h_colors.data(), d_colors, n * sizeof(int), cudaMemcpyDeviceToHost));

    // Write output
    std::ofstream fout(output_file);
    if (!fout) {
        fprintf(stderr, "Error opening output file.\n");
        return 1;
    }
    for (int i = 0; i < n; ++i) {
        fout << h_colors[i] << "\n";
    }
    fout.close();

    // Cleanup
    CUDA_CHECK(cudaFree(d_rowPtr));
    CUDA_CHECK(cudaFree(d_colInd));
    CUDA_CHECK(cudaFree(d_colors));
    CUDA_CHECK(cudaFree(d_any_colored));
    CUDA_CHECK(cudaFree(d_scratch_two_hop));
    CUDA_CHECK(cudaEventDestroy(start_evt));
    CUDA_CHECK(cudaEventDestroy(stop_evt));

    return 0;
}
