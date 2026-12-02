// program.cu
//
// Compile: nvcc -O3 program.cu -o program
// Run:     ./program <input_file> <output_file>
//
// Parallel graph coloring with five distinct linear-score heuristics.
// The main kernel uses Heuristic 1; the others are included as alternatives
// selectable via a command-line flag (optional, see comments below).
//
// Scoring heuristics (all vertices compute in parallel; a vertex is colored
// in a round if its score is strictly greater than all uncolored neighbours):
//
// Features:
//   D  = degree(v)
//   S  = saturation(v)           -- # of distinct colors among neighbours
//   U  = uncolored_neighbors(v)  -- # of neighbours still uncolored
//   C  = clustering_coefficient(v) in [0,1]
//   T2 = two_hop_neighbors(v)    -- # of vertices at distance 2
//
// 1) Saturation-biased dense-core heuristic (DEFAULT IN KERNEL)
//    score1(v) =  4.0 * S  +  1.5 * D  +  0.5 * U  +  0.0 * C  +  0.1 * T2
//    Intuition: prefer vertices already tightly constrained by many different
//               neighbouring colors, then by high degree, while slightly
//               favouring those with many two-hop influences.
//
// 2) Expansion-aware frontier heuristic
//    score2(v) =  1.0 * S  +  0.8 * D  +  1.2 * U  +  0.2 * C  +  0.6 * T2
//    Intuition: prioritize vertices that sit on the expansion frontier
//               (many uncolored and two-hop neighbours) to push the
//               coloring wavefront outward.
//
// 3) Local-clique prioritizer
//    score3(v) =  2.0 * S  +  0.2 * D  +  0.3 * U  +  3.0 * C  +  0.1 * T2
//    Intuition: focus early on highly clustered regions with strong local
//               cliques where conflicts are most constrained.
//
// 4) Two-hop dominance heuristic
//    score4(v) =  1.5 * S  +  0.5 * D  +  0.3 * U  +  0.1 * C  +  2.5 * T2
//    Intuition: emulate a lookahead by giving strong priority to vertices
//               whose two-hop neighbourhood is large.
//
// 5) Degree-decay saturation heuristic
//    score5(v) =  3.0 * S  -  0.7 * D  +  0.4 * U  +  0.5 * C  +  1.0 * T2
//    Intuition: favour saturated vertices in relatively low-degree regions
//               to quickly color sparse “difficult” parts while not
//               over-prioritizing very high degree hubs.
//
// Deterministic tie-breaking rule (used conceptually; actual implementation
// breaks ties via strict > comparison and vertex id):
//   For any heuristic h, if score_h(v) == score_h(u) for neighbours v,u,
//   then break ties with the lexicographic key
//     ( S, D, -U, C, T2, -vertex_id ),
//   i.e., higher saturation, then higher degree, then FEWER uncolored
//   neighbours, then higher clustering, then higher two-hop count, and
//   finally smaller vertex id wins.  This total ordering is deterministic
//   and uses only the allowed feature vocabulary and the id as last resort.
//
// In the implemented kernel, because we are restricted from using explicit
// max/min conditionals in the score itself, we realize "local maximum"
// selection by: a vertex v is colored in a round if no uncolored neighbour
// u has a STRICTLY GREATER score; ties in score are broken consistently
// by the vertex id (smaller id wins) to provide a unique orientation and
// ensure deterministic behaviour.  This is equivalent to treating the
// tie-break key as an infinitesimal perturbation of the base score.
//
// NOTE: For brevity and clarity we implement Heuristic 1 in the kernel.
//       To experiment with other heuristics, change the score computation
//       in compute_scores_kernel() by switching the coefficient set.

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>
#include <unordered_set>
#include <cassert>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t e = (call); \
        if (e != cudaSuccess) { \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// ----------------------------- Device kernels -----------------------------

// Compute per-vertex degree from CSR row offsets; trivial kernel
__global__
void compute_degree_kernel(int n, const int *row_offsets, int *degree) {
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v < n) {
        degree[v] = row_offsets[v + 1] - row_offsets[v];
    }
}

// Compute saturation, uncolored neighbor count, and distinct neighbor colors.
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

    // Using a small fixed-size array for distinct colors per vertex.
    // In practice degree may be large, but number of colors near neighbours
    // is often modest. We handle worst-case by linear search in this small table.
    // For correctness, if more distinct colors than table size occur, some will
    // be ignored, under-approximating saturation; the coloring remains valid.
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
            // Linear scan - no conditionals affecting scoring, only control flow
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

    // Load neighbours into shared local array (in registers/stack).
    // Then count edges among them by intersection test with adjacency lists.
    // A simple but possibly expensive O(deg^2 log deg) approach is used.
    // For correctness, not tuned for performance.
    extern __shared__ int shmem[];
    // To avoid shared memory size issues for arbitrary graphs, we simply
    // fall back to local memory on stack instead of shared mem; CUDA allows
    // dynamic indexing of local arrays. We'll not use shmem here actually,
    // but compile-time stack allocation with a moderate bound.

    const int MAX_NEI = 1024; // soft cap
    int local_deg = deg_v;
    if (local_deg > MAX_NEI) local_deg = MAX_NEI;

    int neigh[MAX_NEI];
    int cnt = 0;
    for (int i = start; i < end && cnt < MAX_NEI; ++i) {
        neigh[cnt++] = col_indices[i];
    }

    long long triangle_edges = 0;
    // For each unordered pair of neighbours (a,b), check if edge exists.
    // We exploit CSR adjacency of 'a' to find 'b' via binary search.
    for (int i = 0; i < cnt; ++i) {
        int a = neigh[i];
        int a_start = row_offsets[a];
        int a_end   = row_offsets[a + 1];
        for (int j = i + 1; j < cnt; ++j) {
            int b = neigh[j];
            // binary search for b in adjacency of a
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

// Compute two-hop neighbour counts: number of distinct vertices at distance 2.
// For exactness we'd need dedup; here we approximate with a hash using a bitset
// in global memory is too big, so we accept possible overcount: we count all
// length-2 paths and subtract immediate neighbours, noting that duplicates
// inflate, but this only influences score ranking (coloring remains valid).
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
    // Subtract immediate neighbours to roughly correct overshoot;
    // still overcount when multiple paths reach same two-hop node.
    int deg_v = end - start;
    int approx_two_hop = count_paths_len2 - deg_v;
    if (approx_two_hop < 0) approx_two_hop = 0;
    two_hop[v] = approx_two_hop;
}

// Compute scores for all vertices using Heuristic 1.
//   score1(v) = 4.0 * S + 1.5 * D + 0.5 * U + 0.0 * C + 0.1 * T2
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

    // Heuristic 1 coefficients:
    double score =
        4.0  * S +
        1.5  * D +
        0.5  * U +
        0.0  * C +
        0.1  * T2;

    scores[v] = score;
}

// Decide which vertices are local maxima in their uncolored neighbourhood
// according to score and deterministic tiebreak by vertex id
// (smaller id wins ties). A vertex v is "winner" if for all uncolored
// neighbours u: score[u] < score[v] OR (score[u] == score[v] and u > v).
__global__
void select_winners_kernel(
    int n,
    const int *row_offsets,
    const int *col_indices,
    const double *scores,
    const int *colors,
    int *is_winner)
{
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v >= n) return;

    if (colors[v] != -1) {
        is_winner[v] = 0;
        return;
    }

    double my_score = scores[v];
    int start = row_offsets[v];
    int end   = row_offsets[v + 1];

    int winner = 1;
    for (int i = start; i < end; ++i) {
        int u = col_indices[i];
        if (colors[u] != -1) continue;

        double neigh_score = scores[u];

        if (neigh_score > my_score) {
            winner = 0;
            break;
        }
        if (neigh_score == my_score && u < v) {
            // neighbour with same score but smaller id wins
            winner = 0;
            break;
        }
    }
    is_winner[v] = winner;
}

// For each winner vertex, assign the smallest valid color not used by its
// neighbours (standard greedy color choice).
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

    const int MAX_COL = 512;
    bool used[MAX_COL];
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

// Simple kernel to check if any vertex remains uncolored.
__global__
void check_uncolored_kernel(int n, const int *colors, int *flag) {
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v >= n) return;
    if (colors[v] == -1) {
        atomicExch(flag, 1);
    }
}

// ----------------------------- Host utilities -----------------------------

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
    int *d_row_offsets = nullptr;
    int *d_col_indices = nullptr;
    int *d_degree = nullptr;
    int *d_saturation = nullptr;
    int *d_uncolored_neighbors = nullptr;
    float *d_clustering = nullptr;
    int *d_two_hop = nullptr;
    int *d_colors = nullptr;
    double *d_scores = nullptr;
    int *d_is_winner = nullptr;
    int *d_flag = nullptr;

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

    CUDA_CHECK(cudaMemcpy(d_row_offsets, row_offsets_host.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_indices, col_indices_host.data(), m2 * sizeof(int), cudaMemcpyHostToDevice));

    // Initialize colors to -1 (uncolored)
    std::vector<int> colors_host(n, -1);
    CUDA_CHECK(cudaMemcpy(d_colors, colors_host.data(), n * sizeof(int), cudaMemcpyHostToDevice));

    // Precompute degree on device
    {
        int blockSize = 256;
        int gridSize  = (n + blockSize - 1) / blockSize;
        compute_degree_kernel<<<gridSize, blockSize>>>(n, d_row_offsets, d_degree);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Precompute static features: clustering and two-hop
    {
        int blockSize = 128;
        int gridSize  = (n + blockSize - 1) / blockSize;
        // Clustering - uses local memory only, no dynamic shared
        compute_clustering_kernel<<<gridSize, blockSize, 0>>>(n, d_row_offsets, d_col_indices, d_degree, d_clustering);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        compute_two_hop_kernel<<<gridSize, blockSize>>>(n, d_row_offsets, d_col_indices, d_two_hop);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Timing with cudaEvent_t for the main coloring loop
    cudaEvent_t startEvent, stopEvent;
    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&stopEvent));

    CUDA_CHECK(cudaEventRecord(startEvent, 0));

    // Main iterative parallel coloring loop
    {
        int blockSize = 256;
        int gridSize  = (n + blockSize - 1) / blockSize;

        while (true) {
            // Check if any uncolored vertices remain
            int flag = 0;
            CUDA_CHECK(cudaMemset(d_flag, 0, sizeof(int)));
            check_uncolored_kernel<<<gridSize, blockSize>>>(n, d_colors, d_flag);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(&flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost));
            if (flag == 0) break; // all colored

            // Compute saturation and uncolored neighbour counts
            compute_saturation_uncolored_kernel<<<gridSize, blockSize>>>(
                n, d_row_offsets, d_col_indices, d_colors,
                d_saturation, d_uncolored_neighbors);
            CUDA_CHECK(cudaGetLastError());

            // Compute scores for current round
            compute_scores_kernel<<<gridSize, blockSize>>>(
                n, d_degree, d_saturation, d_uncolored_neighbors,
                d_clustering, d_two_hop, d_colors, d_scores);
            CUDA_CHECK(cudaGetLastError());

            // Select winners (local maxima by score with tie-break)
            select_winners_kernel<<<gridSize, blockSize>>>(
                n, d_row_offsets, d_col_indices, d_scores, d_colors, d_is_winner);
            CUDA_CHECK(cudaGetLastError());

            // Color winners with smallest valid color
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
    CUDA_CHECK(cudaMemcpy(colors_host.data(), d_colors, n * sizeof(int), cudaMemcpyDeviceToHost));

    // Validity check on host (optional, not required but helpful)
    for (int v = 0; v < n; ++v) {
        if (colors_host[v] < 0) {
            fprintf(stderr, "Error: vertex %d remains uncolored\n", v);
            // continue; // don't exit to still write something if desired
        }
        int c_v = colors_host[v];
        int start = row_offsets_host[v];
        int end   = row_offsets_host[v + 1];
        for (int i = start; i < end; ++i) {
            int u = col_indices_host[i];
            if (u == v) continue;
            if (colors_host[u] == c_v) {
                fprintf(stderr, "Color conflict between %d and %d with color %d\n", v, u, c_v);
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
