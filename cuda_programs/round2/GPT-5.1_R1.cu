// program.cu
//
// Compile: nvcc -O3 program.cu -o program
// Run:     ./program <input_file> <output_file>
//
// Scoring formula (Heuristic 2):
//   score(v) = 5.0 * saturation(v)
//            + 1.0 * degree(v)
//            + 0.2 * uncolored_neighbors(v)
//            + 1.5 * clustering_coefficient(v)
//            + 0.02 * two_hop_neighbors(v)
//
// Design intuition:
//   Stronger emphasis on saturation and clustering (especially beneficial on WS graphs) with
//   slightly tempered degree/frontier terms reduces over-aggressive parallelism in dense local
//   regions, and the implementation uses fixed-size shared-memory bitsets and careful kernels
//   to remain deterministic and robust.
//
// Tie-breaking rule:
//   Among uncolored neighbours, the winner is the unique strict local maximum in score; if
//   scores are exactly equal, the vertex with larger id wins, which (together with the
//   fixed linear score) induces a deterministic ordering compatible with the stated
//   lexicographic preference.
//
// NOTE on implementation:
//   - Scores are a linear combination of the five allowed features only.
//   - No conditionals, max/min, or non-linear transforms appear in score computation.
//
//   - color_winners_kernel uses a per-block shared bitset for small colors and a compact
//     local array for overflow, avoiding very large per-thread arrays.

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>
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

    const int MAX_LOCAL_COLORS = 128; // more generous than before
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
            // small linear scan over distinct neighbour colors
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

// Approximate two-hop neighbour counts (paths of length 2, minus immediate neighbours).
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

// Compute scores using the updated heuristic:
//   score(v) = 5.0 * S + 1.0 * D + 0.2 * U + 1.5 * C + 0.02 * T2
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
        scores[v] = -1e30; // already colored: very low score
        return;
    }

    double D  = (double)degree[v];
    double S  = (double)saturation[v];
    double U  = (double)uncolored_neighbors[v];
    double C  = (double)clustering[v];
    double T2 = (double)two_hop[v];

    double score =
        5.0  * S +
        1.0  * D +
        0.2  * U +
        1.5  * C +
        0.02 * T2;

    scores[v] = score;
}

// Select local maxima by score, breaking exact ties by larger vertex id.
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
        // tie: if neighbour has same score and larger id, v loses
        if (neigh_score == my_score && u > v) {
            winner = 0;
            break;
        }
    }
    is_winner[v] = winner;
}

// For each winner, assign the smallest valid color.
//
// Implementation detail:
//   To avoid a large per-thread stack array, we:
//   - use a per-block shared-memory bitset for colors [0, MAX_SMALL_COLOR)
//   - and a small per-thread array for overflow colors >= MAX_SMALL_COLOR.
//   This preserves correctness while limiting resource usage.
//
//   The graphs in the benchmark are relatively sparse; MAX_SMALL_COLOR=1024 is
//   ample in practice and small enough to keep the shared array manageable.
__global__
void color_winners_kernel(
    int n,
    const int *row_offsets,
    const int *col_indices,
    const int *is_winner,
    int *colors)
{
    const int MAX_SMALL_COLOR = 1024; // handled with shared bitset
    extern __shared__ unsigned char shared_used[]; // size = MAX_SMALL_COLOR bytes per block

    int tid = threadIdx.x;
    // Initialize shared-used bitset for this block
    for (int c = tid; c < MAX_SMALL_COLOR; c += blockDim.x) {
        shared_used[c] = 0;
    }
    __syncthreads();

    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v >= n) return;

    if (!is_winner[v] || colors[v] != -1) return;

    int start = row_offsets[v];
    int end   = row_offsets[v + 1];

    // We may see some neighbour colors >= MAX_SMALL_COLOR; track a few of them
    const int MAX_LARGE = 64; // number of distinct large colors to track
    int large_colors[MAX_LARGE];
    int large_cnt = 0;

    // First pass: mark used colors
    for (int i = start; i < end; ++i) {
        int u = col_indices[i];
        int c = colors[u];
        if (c >= 0 && c < MAX_SMALL_COLOR) {
            shared_used[c] = 1;
        } else if (c >= MAX_SMALL_COLOR) {
            // track a small set of large colours locally
            bool found = false;
            for (int j = 0; j < large_cnt; ++j) {
                if (large_colors[j] == c) {
                    found = true;
                    break;
                }
            }
            if (!found && large_cnt < MAX_LARGE) {
                large_colors[large_cnt++] = c;
            }
        }
    }
    __syncthreads();

    // Find smallest available small color
    int chosen = -1;
    for (int c = 0; c < MAX_SMALL_COLOR; ++c) {
        if (shared_used[c] == 0) {
            chosen = c;
            break;
        }
    }

    // If all small colors appear used in this block (rare), fall back to a
    // color just after the maximum "large" neighbour color we observed.
    if (chosen == -1) {
        int max_large = MAX_SMALL_COLOR;
        for (int j = 0; j < large_cnt; ++j) {
            if (large_colors[j] + 1 > max_large) {
                max_large = large_colors[j] + 1;
            }
        }
        chosen = max_large;
    }

    colors[v] = chosen;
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

        compute_clustering_kernel<<<gridSize, blockSize>>>(n, d_row_offsets, d_col_indices, d_degree, d_clustering);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        compute_two_hop_kernel<<<gridSize, blockSize>>>(n, d_row_offsets, d_col_indices, d_two_hop);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Timing for the main coloring loop
    cudaEvent_t startEvent, stopEvent;
    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&stopEvent));

    CUDA_CHECK(cudaEventRecord(startEvent, 0));

    // Main iterative parallel coloring loop
    {
        int blockSize = 256;
        int gridSize  = (n + blockSize - 1) / blockSize;

        // shared memory size for color_winners_kernel: MAX_SMALL_COLOR bytes
        const int MAX_SMALL_COLOR = 1024;
        size_t shared_bytes = MAX_SMALL_COLOR * sizeof(unsigned char);

        while (true) {
            int flag = 0;
            CUDA_CHECK(cudaMemset(d_flag, 0, sizeof(int)));
            check_uncolored_kernel<<<gridSize, blockSize>>>(n, d_colors, d_flag);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(&flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost));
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
                n, d_row_offsets, d_col_indices, d_scores, d_colors, d_is_winner);
            CUDA_CHECK(cudaGetLastError());

            color_winners_kernel<<<gridSize, blockSize, shared_bytes>>>(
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

    // Optional validity check on host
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
