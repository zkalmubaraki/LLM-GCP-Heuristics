#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>

// Simplified for brevity, focusing on key aspects
__global__ void graphColoringKernel(int *colors, int *degrees, int *saturation, int *uncolored_neighbors, float *clustering_coefficients, int *two_hop_neighbors, int n, int *row_ptr, int *col_idx) {
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v >= n) return;

    // Compute score
    int score = degrees[v] + saturation[v] + uncolored_neighbors[v] + int(clustering_coefficients[v] * 10) + two_hop_neighbors[v];

    // Check if local maximum
    bool isLocalMax = true;
    for (int i = row_ptr[v]; i < row_ptr[v + 1]; i++) {
        int neighbor = col_idx[i];
        if (colors[neighbor] == -1 && (degrees[neighbor] + saturation[neighbor] + uncolored_neighbors[neighbor] + int(clustering_coefficients[neighbor] * 10) + two_hop_neighbors[neighbor]) >= score) {
            isLocalMax = false;
            break;
        }
    }

    if (isLocalMax) {
        // Assign smallest valid color
        int color = 0;
        while (true) {
            bool valid = true;
            for (int i = row_ptr[v]; i < row_ptr[v + 1]; i++) {
                int neighbor = col_idx[i];
                if (colors[neighbor] == color) {
                    valid = false;
                    break;
                }
            }
            if (valid) {
                colors[v] = color;
                break;
            }
            color++;
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <input_file> <output_file>" << std::endl;
        return 1;
    }

    std::ifstream inputFile(argv[1]);
    if (!inputFile) {
        std::cerr << "Failed to open input file." << std::endl;
        return 1;
    }

    int n, m;
    inputFile >> n >> m;

    // Read edge list
    std::vector<std::pair<int, int>> edges(m);
    for (int i = 0; i < m; i++) {
        inputFile >> edges[i].first >> edges[i].second;
    }

    // Build CSR
    std::vector<int> row_ptr(n + 1, 0);
    std::vector<int> col_idx(m);
    for (const auto &edge : edges) {
        row_ptr[edge.first + 1]++;
        row_ptr[edge.second + 1]++;
    }
    for (int i = 1; i <= n; i++) {
        row_ptr[i] += row_ptr[i - 1];
    }
    for (const auto &edge : edges) {
        col_idx[row_ptr[edge.first]++] = edge.second;
        col_idx[row_ptr[edge.second]++] = edge.first;
    }

    // Initialize device memory
    int *d_row_ptr, *d_col_idx, *d_degrees, *d_saturation, *d_uncolored_neighbors, *d_clustering_coefficients, *d_two_hop_neighbors, *d_colors;
    cudaMalloc((void **)&d_row_ptr, (n + 1) * sizeof(int));
    cudaMalloc((void **)&d_col_idx, m * sizeof(int));
    cudaMalloc((void **)&d_degrees, n * sizeof(int));
    cudaMalloc((void **)&d_saturation, n * sizeof(int));
    cudaMalloc((void **)&d_uncolored_neighbors, n * sizeof(int));
    cudaMalloc((void **)&d_clustering_coefficients, n * sizeof(float));
    cudaMalloc((void **)&d_two_hop_neighbors, n * sizeof(int));
    cudaMalloc((void **)&d_colors, n * sizeof(int));

    // Copy data to device
    cudaMemcpy(d_row_ptr, row_ptr.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_idx, col_idx.data(), m * sizeof(int), cudaMemcpyHostToDevice);
    // Initialize degrees, saturation, uncolored_neighbors, clustering_coefficients, two_hop_neighbors, colors on device

    // Launch kernel
    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    graphColoringKernel<<<numBlocks, blockSize>>>(d_colors, d_degrees, d_saturation, d_uncolored_neighbors, d_clustering_coefficients, d_two_hop_neighbors, n, d_row_ptr, d_col_idx);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    // Copy result back to host
    int *colors = new int[n];
    cudaMemcpy(colors, d_colors, n * sizeof(int), cudaMemcpyDeviceToHost);

    // Write output
    std::ofstream outputFile(argv[2]);
    if (!outputFile) {
        std::cerr << "Failed to open output file." << std::endl;
        return 1;
    }
    for (int i = 0; i < n; i++) {
        outputFile << colors[i] << std::endl;
    }

    std::cout << "TIME_MS " << milliseconds << std::endl;

    // Clean up
    delete[] colors;
    cudaFree(d_row_ptr);
    cudaFree(d_col_idx);
    cudaFree(d_degrees);
    cudaFree(d_saturation);
    cudaFree(d_uncolored_neighbors);
    cudaFree(d_clustering_coefficients);
    cudaFree(d_two_hop_neighbors);
    cudaFree(d_colors);

    return 0;
}
