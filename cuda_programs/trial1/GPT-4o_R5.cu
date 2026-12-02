#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/transform.h>
#include <thrust/reduce.h>
#include <thrust/functional.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error in " << __FILE__ << " at line " << __LINE__ << ": " \
                      << cudaGetErrorString(err) << std::endl; \
            exit(err); \
        } \
    } while(0)

// Heuristic 1: Degree-Saturation Heuristic
// Score: 2 * degree(v) + 3 * saturation(v) + 1 * uncolored_neighbors(v)
// Intuition: Prioritize vertices with high degree and saturation to maximize color spread.
struct DegreeSaturationHeuristic {
    __host__ __device__
    float operator()(int degree, int saturation, int uncolored_neighbors, float clustering_coefficient, int two_hop_neighbors) const {
        return 2.0f * degree + 3.0f * saturation + 1.0f * uncolored_neighbors;
    }
};

// Heuristic 2: Two-Hop Saturation Heuristic
// Score: 1 * saturation(v) + 2 * two_hop_neighbors(v)
// Intuition: Use saturation and two-hop neighbors to prioritize well-connected nodes.
struct TwoHopSaturationHeuristic {
    __host__ __device__
    float operator()(int degree, int saturation, int uncolored_neighbors, float clustering_coefficient, int two_hop_neighbors) const {
        return 1.0f * saturation + 2.0f * two_hop_neighbors;
    }
};

// Heuristic 3: Clustering-Degree Heuristic
// Score: 3 * clustering_coefficient(v) + 2 * degree(v)
// Intuition: Leverage local clustering and degree to influence coloring in dense areas.
struct ClusteringDegreeHeuristic {
    __host__ __device__
    float operator()(int degree, int saturation, int uncolored_neighbors, float clustering_coefficient, int two_hop_neighbors) const {
        return 3.0f * clustering_coefficient + 2.0f * degree;
    }
};

// Heuristic 4: Uncolored-Degree Heuristic
// Score: 4 * uncolored_neighbors(v) + 1 * degree(v)
// Intuition: Prioritize vertices with many uncolored neighbors to propagate colors effectively.
struct UncoloredDegreeHeuristic {
    __host__ __device__
    float operator()(int degree, int saturation, int uncolored_neighbors, float clustering_coefficient, int two_hop_neighbors) const {
        return 4.0f * uncolored_neighbors + 1.0f * degree;
    }
};

// Heuristic 5: Combined Influence Heuristic
// Score: 2 * saturation(v) + 1 * clustering_coefficient(v) + 2 * two_hop_neighbors(v)
// Intuition: Balance saturation, clustering, and two-hop influence for versatile coloring.
struct CombinedInfluenceHeuristic {
    __host__ __device__
    float operator()(int degree, int saturation, int uncolored_neighbors, float clustering_coefficient, int two_hop_neighbors) const {
        return 2.0f * saturation + 1.0f * clustering_coefficient + 2.0f * two_hop_neighbors;
    }
};

// Tiebreaker: Uses a combination of the degree and vertex identifier
struct Tiebreaker {
    __host__ __device__
    int operator()(int degree, int vertex_id) const {
        return degree * 1000000 + vertex_id; // Assuming vertex_id < 1000000
    }
};

// CUDA Kernel for the Degree-Saturation Heuristic
__global__ void graph_coloring_kernel(int n, int *row_ptr, int *col_ind, int *colors, float *scores) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid < n && colors[tid] == -1) {
        // Compute the score for this vertex using the first heuristic
        int degree = row_ptr[tid + 1] - row_ptr[tid];
        int saturation = 0; // Calculate based on neighbor colors
        int uncolored_neighbors = 0; // Calculate based on neighbors
        float clustering_coefficient = 0.0f; // Placeholder, compute if necessary
        int two_hop_neighbors = 0; // Placeholder, compute if necessary
        DegreeSaturationHeuristic heuristic;
        scores[tid] = heuristic(degree, saturation, uncolored_neighbors, clustering_coefficient, two_hop_neighbors);
    }
}

void read_graph(const char* filename, int &n, int &m, std::vector<int> &row_ptr, std::vector<int> &col_ind) {
    std::ifstream infile(filename);
    std::string line;
    std::getline(infile, line);
    std::istringstream ss(line);
    ss >> n >> m;

    std::vector<std::pair<int, int>> edges;
    while (std::getline(infile, line)) {
        int u, v;
        std::istringstream ss(line);
        ss >> u >> v;
        edges.emplace_back(u, v);
    }

    // Convert to CSR format
    std::vector<int> degree(n, 0);
    for (const auto &edge : edges) {
        degree[edge.first]++;
        degree[edge.second]++;
    }

    row_ptr.resize(n + 1);
    col_ind.resize(2 * m);
    row_ptr[0] = 0;
    for (int i = 0; i < n; ++i) {
        row_ptr[i + 1] = row_ptr[i] + degree[i];
    }

    std::vector<int> current_position(n, 0);
    for (const auto &edge : edges) {
        int u = edge.first;
        int v = edge.second;
        col_ind[row_ptr[u] + current_position[u]++] = v;
        col_ind[row_ptr[v] + current_position[v]++] = u;
    }
}

void write_colors(const char* filename, const std::vector<int> &colors) {
    std::ofstream outfile(filename);
    for (int color : colors) {
        outfile << color << std::endl;
    }
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <input_file> <output_file>" << std::endl;
        return 1;
    }

    int n, m;
    std::vector<int> row_ptr, col_ind;
    read_graph(argv[1], n, m, row_ptr, col_ind);

    thrust::host_vector<int> h_colors(n, -1);
    thrust::device_vector<int> d_row_ptr = row_ptr;
    thrust::device_vector<int> d_col_ind = col_ind;
    thrust::device_vector<int> d_colors = h_colors;
    thrust::device_vector<float> d_scores(n, 0.0f);

    int threads_per_block = 256;
    int num_blocks = (n + threads_per_block - 1) / threads_per_block;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    graph_coloring_kernel<<<num_blocks, threads_per_block>>>(n, thrust::raw_pointer_cast(d_row_ptr.data()),
                                                            thrust::raw_pointer_cast(d_col_ind.data()),
                                                            thrust::raw_pointer_cast(d_colors.data()),
                                                            thrust::raw_pointer_cast(d_scores.data()));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    std::cout << "TIME_MS " << milliseconds << std::endl;

    thrust::copy(d_colors.begin(), d_colors.end(), h_colors.begin());
    write_colors(argv[2], h_colors);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return 0;
}
