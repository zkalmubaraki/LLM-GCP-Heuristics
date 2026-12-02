#include <iostream>
#include <fstream>
#include <string>
#include <sstream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

#define NUM_HEURISTICS 5

// Heuristic scoring formulas with explicit numeric coefficients
float heuristic[NUM_HEURISTICS][5] = {
  {1.0, 0.5, 0.2, 0.1, 0.1}, // Heuristic 1: Degree-Saturation based
  {0.8, 0.7, 0.3, 0.1, 0.1}, // Heuristic 2: Saturation-Degree based
  {0.4, 0.3, 0.8, 0.2, 0.3}, // Heuristic 3: Uncolored Neighbors based
  {0.2, 0.5, 0.3, 0.8, 0.2}, // Heuristic 4: Clustering Coefficient based
  {0.1, 0.2, 0.4, 0.3, 0.9}  // Heuristic 5: Two-Hop Neighbors based
};

// One-sentence description of the design intuition
std::string description[NUM_HEURISTICS] = {
  "Prioritizes vertices with high degree and saturation",
  "Prioritizes vertices with high saturation and degree",
  "Prioritizes vertices with many uncolored neighbors",
  "Prioritizes vertices with high clustering coefficient",
  "Prioritizes vertices with many two-hop neighbors"
};

// Deterministic tie-breaking rule
__device__ int tieBreaker(int v, int degree, int saturation, int uncolored_neighbors, float clustering_coefficient, int two_hop_neighbors) {
  if (degree > saturation) return v;
  else if (saturation > uncolored_neighbors) return v;
  else if (uncolored_neighbors > clustering_coefficient * 100) return v;
  else if (clustering_coefficient * 100 > two_hop_neighbors) return v;
  else return two_hop_neighbors > v ? v : two_hop_neighbors;
}

// CUDA kernel for the best candidate heuristic (Heuristic 1: Degree-Saturation based)
__global__ void colorGraph(int *row_ptr, int *col_idx, int *degree, int *saturation, int *uncolored_neighbors, float *clustering_coefficient, int *two_hop_neighbors, int *colors, int n, int m) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;

  float score = heuristic[0][0] * degree[v] + heuristic[0][1] * saturation[v] + heuristic[0][2] * uncolored_neighbors[v] + heuristic[0][3] * clustering_coefficient[v] + heuristic[0][4] * two_hop_neighbors[v];

  if (score > 0) {
    int color = 0;
    for (int i = row_ptr[v]; i < row_ptr[v + 1]; i++) {
      int neighbor = col_idx[i];
      if (colors[neighbor] >= 0 && colors[neighbor] < color) color = colors[neighbor] + 1;
    }
    colors[v] = color;
  }
}

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "Usage: " << argv[0] << " <input_file> <output_file>" << std::endl;
    return 1;
  }

  // Read input file
  std::ifstream input_file(argv[1]);
  if (!input_file.is_open()) {
    std::cerr << "Failed to open input file: " << argv[1] << std::endl;
    return 1;
  }

  int n, m;
  input_file >> n >> m;

  std::vector<int> row_ptr(n + 1), col_idx(m), degree(n), saturation(n), uncolored_neighbors(n);
  float *clustering_coefficient, *two_hop_neighbors;
  cudaMallocManaged(&clustering_coefficient, n * sizeof(float));
  cudaMallocManaged(&two_hop_neighbors, n * sizeof(int));

  // Initialize data structures
  for (int i = 0; i <= n; i++) row_ptr[i] = 0;
  for (int i = 0; i < m; i++) {
    int u, v;
    input_file >> u >> v;
    col_idx[i] = v;
    degree[u]++;
    degree[v]++;
  }
  for (int i = 1; i <= n; i++) row_ptr[i] = row_ptr[i - 1] + degree[i - 1];
  for (int i = 0; i < n; i++) {
    saturation[i] = 0;
    uncolored_neighbors[i] = degree[i];
  }
  for (int i = 0; i < n; i++) clustering_coefficient[i] = 0.0;
  for (int i = 0; i < n; i++) two_hop_neighbors[i] = 0;

  // Compute clustering coefficient and two-hop neighbors
  for (int i = 0; i < n; i++) {
    for (int j = row_ptr[i]; j < row_ptr[i + 1]; j++) {
      int neighbor = col_idx[j];
      for (int k = row_ptr[neighbor]; k < row_ptr[neighbor + 1]; k++) {
        int two_hop_neighbor = col_idx[k];
        if (two_hop_neighbor != i && row_ptr[i] <= row_ptr[i + 1] && row_ptr[two_hop_neighbor] <= row_ptr[two_hop_neighbor + 1]) {
          clustering_coefficient[i]++;
          two_hop_neighbors[i]++;
        }
      }
    }
  }

  // Copy data to device
  int *d_row_ptr, *d_col_idx, *d_degree, *d_saturation, *d_uncolored_neighbors, *d_colors;
  float *d_clustering_coefficient;
  int *d_two_hop_neighbors;
  cudaMalloc((void **)&d_row_ptr, (n + 1) * sizeof(int));
  cudaMalloc((void **)&d_col_idx, m * sizeof(int));
  cudaMalloc((void **)&d_degree, n * sizeof(int));
  cudaMalloc((void **)&d_saturation, n * sizeof(int));
  cudaMalloc((void **)&d_uncolored_neighbors, n * sizeof(int));
  cudaMalloc((void **)&d_colors, n * sizeof(int));
  cudaMalloc((void **)&d_clustering_coefficient, n * sizeof(float));
  cudaMalloc((void **)&d_two_hop_neighbors, n * sizeof(int));
  cudaMemcpy(d_row_ptr, row_ptr.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_col_idx, col_idx.data(), m * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_degree, degree.data(), n * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_saturation, saturation.data(), n * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_uncolored_neighbors, uncolored_neighbors.data(), n * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_clustering_coefficient, clustering_coefficient, n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_two_hop_neighbors, two_hop_neighbors, n * sizeof(int), cudaMemcpyHostToDevice);

  // Launch kernel
  int num_blocks = (n + 255) / 256;
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);
  colorGraph<<<num_blocks, 256>>>(d_row_ptr, d_col_idx, d_degree, d_saturation, d_uncolored_neighbors, d_clustering_coefficient, d_two_hop_neighbors, d_colors, n, m);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float kernel_time;
  cudaEventElapsedTime(&kernel_time, start, stop);
  std::cout << "TIME_MS " << kernel_time << std::endl;

  // Copy result back to host
  int *colors = new int[n];
  cudaMemcpy(colors, d_colors, n * sizeof(int), cudaMemcpyDeviceToHost);

  // Write output file
  std::ofstream output_file(argv[2]);
  if (!output_file.is_open()) {
    std::cerr << "Failed to open output file: " << argv[2] << std::endl;
    return 1;
  }
  for (int i = 0; i < n; i++) output_file << colors[i] << std::endl;

  // Free memory
  delete[] colors;
  cudaFree(d_row_ptr);
  cudaFree(d_col_idx);
  cudaFree(d_degree);
  cudaFree(d_saturation);
  cudaFree(d_uncolored_neighbors);
  cudaFree(d_colors);
  cudaFree(d_clustering_coefficient);
  cudaFree(d_two_hop_neighbors);
  cudaFree(clustering_coefficient);
  cudaFree(two_hop_neighbors);

  return 0;
}
