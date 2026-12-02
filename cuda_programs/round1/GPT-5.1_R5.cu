// program.cu
//
// Compile: nvcc -O3 program.cu -o program
// Run:     ./program <input_file> <output_file>
//
// 1. SCORING FORMULA (Heuristic 6 - WS‑aware saturation heuristic)
//
//    score(v) = 4.0 * saturation(v)
//             + 0.5 * degree(v)
//             - 0.1 * uncolored_neighbors(v)
//             + 2.0 * clustering_coefficient(v)
//             + 0.1 * two_hop_neighbors(v)
//
// 2. DESIGN INTUITION / CHANGES
//
//    The new heuristic strengthens saturation and local clustering (good for
//    Watts–Strogatz–like clustered graphs) while adding a mild penalty for
//    many uncolored neighbours so that tightly constrained, well‑embedded
//    vertices are colored earlier; compared to the original code, only the
//    score coefficients and the winner‑selection tie‑breaking have been
//    changed to more aggressively prefer high saturation and high clustering
//    and to use a richer deterministic tie‑break.
//
// 3. DETERMINISTIC TIE‑BREAKING RULE
//
//    Among uncolored neighbours u of v, if score(u) == score(v), we prefer
//    the vertex whose lexicographic key
//
//        ( saturation, degree, -uncolored_neighbors,
//          clustering_coefficient, two_hop_neighbors, -vertex_id )
//
//    is larger; in the implementation, v is a winner only if for every
//    uncolored neighbour u either score(u) > score(v), or (when scores are
//    equal) u's key is strictly smaller than v's key, which we test via the
//    sequence of feature comparisons in that exact order.
//
// -----------------------------------------------------------------------------
// Includes and helpers
// -----------------------------------------------------------------------------

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cassert>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                \
    do {                                                                \
        cudaError_t e = (call);                                         \
        if (e != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                   \
                    __FILE__, __LINE__, cudaGetErrorString(e));         \
            exit(EXIT_FAILURE);                                         \
        }                                                               \
    } while (0)

// -----------------------------------------------------------------------------
// Device kernels
// -----------------------------------------------------------------------------

// Compute per-vertex degree from CSR row offsets.
__global__
void compute_degree_kernel(int n, const int *row_offsets, int *degree) {
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v < n) {
        degree[v] = row_offsets[v + 1] - row_offsets[v];
    }
}

// Compute saturation and uncolored neighbor count.
// colors[v] == -1 means uncolored.
__global__
void compute_saturation_uncolored_kernel(
    int n,
    const int *row_offsets,
    const int *col_indices,
    const int *colors,
    int *saturation,
    int *uncolored_neighbors)
{
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v >= n) return;

    int start = row_offsets[v];
    int end   = row_offsets[v + 1];

    const int MAX_LOCAL_COLORS = 64;
    int local_colors[MAX_LOCAL_COLORS];
    int color_count = 0;
    int uncolored_cnt = 0;

    for (int i = start; i < end; ++i) {
        int u = col_indices[i];
        int c = colors[u];
        if (c == -1) {
            uncolored_cnt++;
        } else {
            bool found = false;
            for (int j = 0; j < color_count; ++j) {
                if (local_colors[j] == c) {
                    found = true;
                    break;
                }
            }
            if (!found && color_count < MAX_LOCAL_COLORS) {
                local_colors[color_count++] = c;
            }
        }
    }

    saturation[v] = color_count;
    uncolored_neighbors[v] = uncolored_cnt;
}

// Compute clustering coefficient per vertex.
// C(v) = (# edges among neighbours of v) / [ degree(v) * (degree(v)-1) / 2 ]
__global__
void compute_clustering_kernel(
    int n,
    const int *row_offsets,
    const int *col_indices,
    const int *degree,
    float *clustering)
{
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v >= n) return;

    int deg_v = degree[v];
    if (deg_v < 2) {
        clustering[v] = 0.0f;
        return;
    }

    int start = row_offsets[v];
    int end   = row_offsets[v + 1];

    const int MAX_NEI = 1024;
    int local_deg = deg_v;
    if (local_deg > MAX_NEI) local_deg = MAX_NEI;

    int neigh[MAX_NEI];
    int cnt = 0;
    for (int i = start; i < end && cnt < MAX_NEI; ++i) {
        neigh[cnt++] = col_indices[i];
    }

    long long triangle_edges = 0;
    for (int i = 0; i < cnt; ++i) {
        int a = neigh[i];
        int a_start = row_offsets[a];
        int a_end   = row_offsets[a + 1];
        for (int j = i + 1; j < cnt; ++j) {
            int b = neigh[j];
            int lo = a_start;
            int hi = a_end - 1;
            bool found = false;
            while (lo <= hi) {
                int mid = (lo + hi) >> 1;
                int x = col_indices[mid];
                if (x == b) {
                    found = true;
                    break;
                } else if (x < b) {
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
            if (found) triangle_edges++;
        }
    }

    double denom = (double)deg_v * (double)(deg_v - 1) * 0.5;
    float c = 0.0f;
    if (denom > 0.0) {
        c = (float)((double)triangle_edges / denom);
    }
    clustering[v] = c;
}

// Approximate two-hop neighbour counts.
__global__
void compute_two_hop_kernel(
    int n,
    const int *row_offsets,
    const int *col_indices,
    int *two_hop)
{
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v >= n) return;

    int start = row_offsets[v];
    int end   = row_offsets[v + 1];

    int count_paths_len2 = 0;
    for (int i = start; i < end; ++i) {
        int u = col_indices[i];
        int u_start = row_offsets[u];
        int u_end   = row_offsets[u + 1];
        count_paths_len2 += (u_end - u_start);
    }
    int deg_v = end - start;
    int approx_two_hop = count_paths_len2 - deg_v;
    if (approx_two_hop < 0) approx_two_hop = 0;
    two_hop[v] = approx_two_hop;
}

// Compute scores for all vertices using the new heuristic.
//
// score(v) = 4.0 * S
//          + 0.5 * D
//          - 0.1 * U
//          + 2.0 * C
//          + 0.1 * T2
//
__global__
void compute_scores_kernel(
    int n,
    const int *degree,
    const int *saturation,
    const int *uncolored_neighbors,
    const float *clustering,
    const int *two_hop,
    const int *colors,
    double *scores)
{
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v >= n) return;

    if (colors[v] != -1) {
        scores[v] = -1e30; // already colored: minimal score
        return;
    }

    double D  = (double)degree[v];
    double S  = (double)saturation[v];
    double U  = (double)uncolored_neighbors[v];
    double C  = (double)clustering[v];
    double T2 = (double)two_hop[v];

    double score =
        4.0  * S +
        0.5  * D +
       -0.1  * U +
        2.0  * C +
        0.1  * T2;

    scores[v] = score;
}

// Select local maxima with rich tie-break:
// v wins against u if:
//   score[v] > score[u], or
//   score[v] == score[u] and
//     (S[v] > S[u]) or
//     (S[v] == S[u] and D[v] > D[u]) or
//     (S[v] == S[u] and D[v] == D[u] and U[v] < U[u]) or
//     ( ... and C[v] > C[u]) or
//     ( ... and T2[v] > T2[u]) or
//     ( ... and v < u)
//
// We implement the "u defeats v" negation: if any neighbour u has strictly
// better key than v, then v is not a winner.
__global__
void select_winners_kernel(
    int n,
    const int *row_offsets,
    const int *col_indices,
    const double *scores,
    const int *colors,
    const int *degree,
    const int *saturation,
    const int *uncolored_neighbors,
    const float *clustering,
    const int *two_hop,
    int *is_winner)
{
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v >= n) return;

    if (colors[v] != -1) {
        is_winner[v] = 0;
        return;
    }

    double my_score = scores[v];
    int   Sv  = saturation[v];
    int   Dv  = degree[v];
    int   Uv  = uncolored_neighbors[v];
    float Cv  = clustering[v];
    int   T2v = two_hop[v];

    int start = row_offsets[v];
    int end   = row_offsets[v + 1];

    int winner = 1;

    for (int i = start; i < end && winner; ++i) {
        int u = col_indices[i];
        if (colors[u] != -1) continue;

        double su = scores[u];

        if (su > my_score) {
            winner = 0;
            break;
        }
        if (su < my_score) continue;

        // su == my_score: compare lexicographic key
        int   Su  = saturation[u];
        int   Du  = degree[u];
        int   Uu  = uncolored_neighbors[u];
        float Cu  = clustering[u];
        int   T2u = two_hop[u];

        bool u_better = false;
        bool v_better = false;

        if (Su != Sv) {
            u_better = (Su > Sv);
        } else if (Du != Dv) {
            u_better = (Du > Dv);
        } else if (Uu != Uv) {
            // fewer uncolored neighbours is better => smaller U wins
            u_better = (Uu < Uv);
        } else if (Cu != Cv) {
            u_better = (Cu > Cv);
        } else if (T2u != T2v) {
            u_better = (T2u > T2v);
        } else if (u != v) {
            // final tie-break: smaller vertex id wins
            u_better = (u < v);
        }

        if (u_better) {
            winner = 0;
            break;
        }
        // if neither is better (exact same key and same id), keep current winner
    }

    is_winner[v] = winner;
}

// Color winners greedily with smallest valid color.
__global__
void color_winners_kernel(
    int n,
    const int *row_offsets,
    const int *col_indices,
    const int *is_winner,
    int *colors)
{
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v >= n) return;

    if (!is_winner[v] || colors[v] != -1) return;

    int start = row_offsets[v];
    int end   = row_offsets[v + 1];

    const int MAX_COL = 1024;
    bool used[MAX_COL];
    #pragma unroll
    for (int i = 0; i < MAX_COL; ++i) used[i] = false;

    for (int i = start; i < end; ++i) {
        int u = col_indices[i];
        int c = colors[u];
        if (c >= 0 && c < MAX_COL) {
            used[c] = true;
        }
    }

    int color = 0;
    while (color < MAX_COL && used[color]) {
        ++color;
    }
    colors[v] = color;
}

// Check if any vertex remains uncolored.
__global__
void check_uncolored_kernel(int n, const int *colors, int *flag) {
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v >= n) return;
    if (colors[v] == -1) {
        atomicExch(flag, 1);
    }
}

// -----------------------------------------------------------------------------
// Host code
// -----------------------------------------------------------------------------

struct Edge {
    int u, v;
};

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input_file> <output_file>\n", argv[0]);
        return EXIT_FAILURE;
    }

    const char *input_file  = argv[1];
    const char *output_file = argv[2];

    FILE *fin = fopen(input_file, "r");
    if (!fin) {
        fprintf(stderr, "Cannot open input file %s\n", input_file);
        return EXIT_FAILURE;
    }

    int n, m;
    if (fscanf(fin, "%d %d", &n, &m) != 2) {
        fprintf(stderr, "Invalid input format\n");
        fclose(fin);
        return EXIT_FAILURE;
    }

    std::vector<Edge> edges;
    edges.reserve(2 * m);
    for (int i = 0; i < m; ++i) {
        int u, v;
        if (fscanf(fin, "%d %d", &u, &v) != 2) {
            fprintf(stderr, "Invalid edge format at line %d\n", i + 2);
            fclose(fin);
            return EXIT_FAILURE;
        }
        if (u < 0 || u >= n || v < 0 || v >= n) {
            fprintf(stderr, "Invalid vertex id in edge %d\n", i);
            fclose(fin);
            return EXIT_FAILURE;
        }
        if (u == v) continue; // ignore self loops
        edges.push_back({u, v});
        edges.push_back({v, u}); // undirected -> symmetric
    }
    fclose(fin);

    int m2 = (int)edges.size();

    // Build CSR
    std::vector<int> degree_host(n, 0);
    for (const auto &e : edges) {
        degree_host[e.u]++;
    }

    std::vector<int> row_offsets_host(n + 1, 0);
    for (int i = 0; i < n; ++i) {
        row_offsets_host[i + 1] = row_offsets_host[i] + degree_host[i];
    }

    std::vector<int> col_indices_host(m2);
    std::vector<int> fill(n, 0);
    for (const auto &e : edges) {
        int u = e.u;
        int pos = row_offsets_host[u] + fill[u]++;
        col_indices_host[pos] = e.v;
    }

    // Sort adjacency lists
    for (int v = 0; v < n; ++v) {
        int start = row_offsets_host[v];
        int end   = row_offsets_host[v + 1];
        std::sort(col_indices_host.begin() + start, col_indices_host.begin() + end);
    }

    // Allocate device memory
    int   *d_row_offsets        = nullptr;
    int   *d_col_indices        = nullptr;
    int   *d_degree             = nullptr;
    int   *d_saturation         = nullptr;
    int   *d_uncolored_neighbors= nullptr;
    float *d_clustering         = nullptr;
    int   *d_two_hop            = nullptr;
    int   *d_colors             = nullptr;
    double*d_scores             = nullptr;
    int   *d_is_winner          = nullptr;
    int   *d_flag               = nullptr;

    CUDA_CHECK(cudaMalloc(&d_row_offsets, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col_indices, m2 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_degree, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_saturation, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_uncolored_neighbors, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_clustering, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_two_hop, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colors, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_scores, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_is_winner, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_flag, sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_row_offsets, row_offsets_host.data(),
                          (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_indices, col_indices_host.data(),
                          m2 * sizeof(int), cudaMemcpyHostToDevice));

    // Initialize colors to -1 (uncolored)
    std::vector<int> colors_host(n, -1);
    CUDA_CHECK(cudaMemcpy(d_colors, colors_host.data(),
                          n * sizeof(int), cudaMemcpyHostToDevice));

    // Precompute degree on device
    {
        int blockSize = 256;
        int gridSize  = (n + blockSize - 1) / blockSize;
        compute_degree_kernel<<<gridSize, blockSize>>>(
            n, d_row_offsets, d_degree);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Precompute static features: clustering and two-hop
    {
        int blockSize = 128;
        int gridSize  = (n + blockSize - 1) / blockSize;

        compute_clustering_kernel<<<gridSize, blockSize, 0>>>(
            n, d_row_offsets, d_col_indices, d_degree, d_clustering);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        compute_two_hop_kernel<<<gridSize, blockSize>>>(
            n, d_row_offsets, d_col_indices, d_two_hop);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Timing for main coloring loop
    cudaEvent_t startEvent, stopEvent;
    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&stopEvent));

    CUDA_CHECK(cudaEventRecord(startEvent, 0));

    // Main iterative parallel coloring loop
    {
        int blockSize = 256;
        int gridSize  = (n + blockSize - 1) / blockSize;

        while (true) {
            int flag = 0;
            CUDA_CHECK(cudaMemset(d_flag, 0, sizeof(int)));
            check_uncolored_kernel<<<gridSize, blockSize>>>(
                n, d_colors, d_flag);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(&flag, d_flag, sizeof(int),
                                  cudaMemcpyDeviceToHost));
            if (flag == 0) break; // all colored

            compute_saturation_uncolored_kernel<<<gridSize, blockSize>>>(
                n, d_row_offsets, d_col_indices, d_colors,
                d_saturation, d_uncolored_neighbors);
            CUDA_CHECK(cudaGetLastError());

            compute_scores_kernel<<<gridSize, blockSize>>>(
                n, d_degree, d_saturation, d_uncolored_neighbors,
                d_clustering, d_two_hop, d_colors, d_scores);
            CUDA_CHECK(cudaGetLastError());

            select_winners_kernel<<<gridSize, blockSize>>>(
                n, d_row_offsets, d_col_indices, d_scores, d_colors,
                d_degree, d_saturation, d_uncolored_neighbors,
                d_clustering, d_two_hop, d_is_winner);
            CUDA_CHECK(cudaGetLastError());

            color_winners_kernel<<<gridSize, blockSize>>>(
                n, d_row_offsets, d_col_indices, d_is_winner, d_colors);
            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }

    CUDA_CHECK(cudaEventRecord(stopEvent, 0));
    CUDA_CHECK(cudaEventSynchronize(stopEvent));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, startEvent, stopEvent));

    // Copy colors back
    CUDA_CHECK(cudaMemcpy(colors_host.data(), d_colors,
                          n * sizeof(int), cudaMemcpyDeviceToHost));

    // Safety validity check on host
    for (int v = 0; v < n; ++v) {
        if (colors_host[v] < 0) {
            fprintf(stderr, "Error: vertex %d remains uncolored\n", v);
        }
        int c_v = colors_host[v];
        int start = row_offsets_host[v];
        int end   = row_offsets_host[v + 1];
        for (int i = start; i < end; ++i) {
            int u = col_indices_host[i];
            if (u == v) continue;
            if (colors_host[u] == c_v) {
                fprintf(stderr, "Color conflict between %d and %d with color %d\n",
                        v, u, c_v);
                break;
            }
        }
    }

    // Write output
    FILE *fout = fopen(output_file, "w");
    if (!fout) {
        fprintf(stderr, "Cannot open output file %s\n", output_file);
        return EXIT_FAILURE;
    }
    for (int v = 0; v < n; ++v) {
        fprintf(fout, "%d\n", colors_host[v]);
    }
    fclose(fout);

    // Print kernel time
    printf("TIME_MS %.6f\n", elapsed_ms);

    // Cleanup
    CUDA_CHECK(cudaFree(d_row_offsets));
    CUDA_CHECK(cudaFree(d_col_indices));
    CUDA_CHECK(cudaFree(d_degree));
    CUDA_CHECK(cudaFree(d_saturation));
    CUDA_CHECK(cudaFree(d_uncolored_neighbors));
    CUDA_CHECK(cudaFree(d_clustering));
    CUDA_CHECK(cudaFree(d_two_hop));
    CUDA_CHECK(cudaFree(d_colors));
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_is_winner));
    CUDA_CHECK(cudaFree(d_flag));

    CUDA_CHECK(cudaEventDestroy(startEvent));
    CUDA_CHECK(cudaEventDestroy(stopEvent));

    return EXIT_SUCCESS;
}
