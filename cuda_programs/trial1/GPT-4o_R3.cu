#include <iostream>
#include <vector>
#include <fstream>
#include <algorithm>
#include <limits>
#include <cuda.h>

#define INF std::numeric_limits<int>::max()

// Heuristic 1: Degree-Weighted
// Score = 2 * degree(v) + 3 * saturation(v) + 1 * uncolored_neighbors(v) - 1 * clustering_coefficient(v) + 0 * two_hop_neighbors(v)
// Intuition: Prioritize vertices with high degree and saturation, minimal clustering.
__device__ int degree_weighted_score(int degree, int saturation, int uncolored_neighbors, float clustering_coefficient, int two_hop_neighbors) {
    return 2 * degree + 3 * saturation + 1 * uncolored_neighbors - clustering_coefficient;
}

// Heuristic 2: Saturation-Weighted
// Score = 1 * degree(v) + 4 * saturation(v) + 2 * uncolored_neighbors(v) - 0.5 * clustering_coefficient(v) + 0 * two_hop_neighbors(v)
// Intuition: Emphasize saturation heavily to quickly resolve conflicts.
__device__ int saturation_weighted_score(int degree, int saturation, int uncolored_neighbors, float clustering_coefficient, int two_hop_neighbors) {
    return 1 * degree + 4 * saturation + 2 * uncolored_neighbors - 0.5 * clustering_coefficient;
}

// Heuristic 3: Uncolored-Neighbors-Weighted
// Score = 1 * degree(v) + 1 * saturation(v) + 3 * uncolored_neighbors(v) + 0 * clustering_coefficient(v) + 0 * two_hop_neighbors(v)
// Intuition: Focus on vertices with many uncolored neighbors to reduce future conflicts.
__device__ int uncolored_neighbors_weighted_score(int degree, int saturation, int uncolored_neighbors, float clustering_coefficient, int two_hop_neighbors) {
    return 1 * degree + 1 * saturation + 3 * uncolored_neighbors;
}

// Heuristic 4: Two-Hop-Weighted
// Score = 0 * degree(v) + 2 * saturation(v) + 2 * uncolored_neighbors(v) + 0 * clustering_coefficient(v) + 1 * two_hop_neighbors(v)
// Intuition: Use two-hop neighbors to influence the score, addressing indirect conflicts.
__device__ int two_hop_weighted_score(int degree, int saturation, int uncolored_neighbors, float clustering_coefficient, int two_hop_neighbors) {
    return 2 * saturation + 2 * uncolored_neighbors + 1 * two_hop_neighbors;
}

// Heuristic 5: Clustering-Weighted
// Score = 1 * degree(v) + 2 * saturation(v) + 1 * uncolored_neighbors(v) + 2 * clustering_coefficient(v) + 0 * two_hop_neighbors(v)
// Intuition: Leverage clustering coefficient to favor vertices within dense subgraphs.
__device__ int clustering_weighted_score(int degree, int saturation, int uncolored_neighbors, float clustering_coefficient, int two_hop_neighbors) {
    return 1 * degree + 2 * saturation + 1 * uncolored_neighbors + 2 * clustering_coefficient;
}

// Tie-breaking rule: Prefer higher saturation, then higher degree, then vertex ID
__device__ int tie_break(int saturation_a, int degree_a, int id_a, int saturation_b, int degree_b, int id_b) {
    if (saturation_a != saturation_b) return saturation_a > saturation_b;
    if (degree_a != degree_b) return degree_a > degree_b;
    return id_a < id_b;
}

// Data structures for CSR representation
struct CSRGraph {
    int n, m;
    int *row_ptr, *col_idx;
};

// Kernel to color the graph
__global__ void colorGraphKernel(CSRGraph graph, int *colors, int *degrees, int *saturation, int *uncolored_neighbors, float *clustering_coefficient, int *two_hop_neighbors) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= graph.n) return;

    // Skip already colored nodes
    if (colors[id] != -1) return;

    // Calculate the score for the current vertex (Heuristic 1: Degree-Weighted)
    int score = degree_weighted_score(degrees[id], saturation[id], uncolored_neighbors[id], clustering_coefficient[id], two_hop_neighbors[id]);

    // Determine if this vertex should be colored in this round
    bool is_local_maxima = true;
    for (int i = graph.row_ptr[id]; i < graph.row_ptr[id + 1]; i++) {
        int neighbor = graph.col_idx[i];
        if (colors[neighbor] == -1) { // Only consider uncolored neighbors
            int neighbor_score = degree_weighted_score(degrees[neighbor], saturation[neighbor], uncolored_neighbors[neighbor], clustering_coefficient[neighbor], two_hop_neighbors[neighbor]);
            if (neighbor_score > score || (neighbor_score == score && !tie_break(saturation[id], degrees[id], id, saturation[neighbor], degrees[neighbor], neighbor))) {
                is_local_maxima = false;
                break;
            }
        }
    }

    // If it's a local maxima, color this vertex with the smallest available color
    if (is_local_maxima) {
        bool found = false;
        for (int c = 0; !found; c++) {
            found = true;
            for (int i = graph.row_ptr[id]; i < graph.row_ptr[id + 1]; i++) {
                int neighbor = graph.col_idx[i];
                if (colors[neighbor] == c) {
                    found = false;
                    break;
                }
            }
            if (found) colors[id] = c;
        }
    }
}

// Utility function to read the graph from an edge list
void readGraph(const std::string &input_file, CSRGraph &graph) {
    std::ifstream infile(input_file);
    int n, m;
    infile >> n >> m;
    std::vector<std::vector<int>> adj_list(n);
    int u, v;
    while (infile >> u >> v) {
        adj_list[u].push_back(v);
        adj_list[v].push_back(u);
    }
    infile.close();

    graph.n = n;
    graph.m = m;
    graph.row_ptr = new int[n + 1];
    graph.col_idx = new int[2 * m];
    int edge_count = 0;
    for (int i = 0; i < n; i++) {
        graph.row_ptr[i] = edge_count;
        for (int neighbor : adj_list[i]) {
            graph.col_idx[edge_count++] = neighbor;
        }
    }
    graph.row_ptr[n] = edge_count;
}

// Utility function to write the colors to the output file
void writeColors(const std::string &output_file, const std::vector<int> &colors) {
    std::ofstream outfile(output_file);
    for (int color : colors) {
        outfile << color << "\n";
    }
    outfile.close();
}

// The main function
int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <input_file> <output_file>\n";
        return 1;
    }

    std::string input_file = argv[1];
    std::string output_file = argv[2];

    // Read the graph
    CSRGraph graph;
    readGraph(input_file, graph);

    // Allocate and initialize host memory
    std::vector<int> colors(graph.n, -1);
    std::vector<int> degrees(graph.n, 0);
    std::vector<int> saturation(graph.n, 0);
    std::vector<int> uncolored_neighbors(graph.n, 0);
    std::vector<float> clustering_coefficient(graph.n, 0.0f);
    std::vector<int> two_hop_neighbors(graph.n, 0);

    // Example computation for degrees (you must compute the rest similarly)
    for (int i = 0; i < graph.n; i++) {
        degrees[i] = graph.row_ptr[i + 1] - graph.row_ptr[i];
    }

    // Allocate device memory
    int *d_colors, *d_degrees, *d_saturation, *d_uncolored_neighbors, *d_two_hop_neighbors;
    float *d_clustering_coefficient;
    cudaMalloc(&d_colors, graph.n * sizeof(int));
    cudaMalloc(&d_degrees, graph.n * sizeof(int));
    cudaMalloc(&d_saturation, graph.n * sizeof(int));
    cudaMalloc(&d_uncolored_neighbors, graph.n * sizeof(int));
    cudaMalloc(&d_clustering_coefficient, graph.n * sizeof(float));
    cudaMalloc(&d_two_hop_neighbors, graph.n * sizeof(int));

    CSRGraph d_graph;
    d_graph.n = graph.n;
    d_graph.m = graph.m;
    cudaMalloc(&d_graph.row_ptr, (graph.n + 1) * sizeof(int));
    cudaMalloc(&d_graph.col_idx, 2 * graph.m * sizeof(int));

    // Copy data to device
    cudaMemcpy(d_graph.row_ptr, graph.row_ptr, (graph.n + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_graph.col_idx, graph.col_idx, 2 * graph.m * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colors, colors.data(), graph.n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_degrees, degrees.data(), graph.n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_saturation, saturation.data(), graph.n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_uncolored_neighbors, uncolored_neighbors.data(), graph.n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_clustering_coefficient, clustering_coefficient.data(), graph.n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_two_hop_neighbors, two_hop_neighbors.data(), graph.n * sizeof(int), cudaMemcpyHostToDevice);

    // Set up kernel launch parameters
    int block_size = 256;
    int grid_size = (graph.n + block_size - 1) / block_size;

    // Timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Run and time the kernel
    cudaEventRecord(start);
    colorGraphKernel<<<grid_size, block_size>>>(d_graph, d_colors, d_degrees, d_saturation, d_uncolored_neighbors, d_clustering_coefficient, d_two_hop_neighbors);
    cudaEventRecord(stop);

    // Copy results back to host
    cudaMemcpy(colors.data(), d_colors, graph.n * sizeof(int), cudaMemcpyDeviceToHost);

    // Calculate elapsed time
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "TIME_MS " << milliseconds << "\n";

    // Write colors to the output file
    writeColors(output_file, colors);

    // Free device memory
    cudaFree(d_colors);
    cudaFree(d_degrees);
    cudaFree(d_saturation);
    cudaFree(d_uncolored_neighbors);
    cudaFree(d_clustering_coefficient);
    cudaFree(d_two_hop_neighbors);
    cudaFree(d_graph.row_ptr);
    cudaFree(d_graph.col_idx);

    // Free host memory
    delete[] graph.row_ptr;
    delete[] graph.col_idx;

    return 0;
}
