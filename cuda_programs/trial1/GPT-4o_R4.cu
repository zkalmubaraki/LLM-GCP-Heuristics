#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cuda.h>

#define THREADS_PER_BLOCK 256

__global__ void computeScoresAndColor(int n, int* csrRowPtr, int* csrColIdx, int* colors, float* scores) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int degree = csrRowPtr[idx + 1] - csrRowPtr[idx];
    int saturation = 0;
    int uncolored_neighbors = 0;
    int two_hop_neighbors = 0;

    int colorSet[256] = {0};  // Assuming max 256 colors for simplicity in saturation count

    // Calculate saturation
    for (int i = csrRowPtr[idx]; i < csrRowPtr[idx + 1]; ++i) {
        int neighbor = csrColIdx[i];
        if (colors[neighbor] >= 0 && colors[neighbor] < 256) {
            colorSet[colors[neighbor]] = 1;
        } else if (colors[neighbor] == -1) {
            uncolored_neighbors++;
        }
    }
    for (int i = 0; i < 256; ++i) if (colorSet[i]) saturation++;

    // Calculate two_hop_neighbors
    for (int i = csrRowPtr[idx]; i < csrRowPtr[idx + 1]; ++i) {
        int neighbor = csrColIdx[i];
        for (int j = csrRowPtr[neighbor]; j < csrRowPtr[neighbor + 1]; ++j) {
            int two_hop = csrColIdx[j];
            if (two_hop != idx) {
                two_hop_neighbors++;
            }
        }
    }

    float clustering_coefficient = 0.0f;  // Simplified as this requires more computation
    scores[idx] = 3.0f * degree + 2.0f * saturation + 1.0f * uncolored_neighbors;

    // Determine if idx is a local maximum
    bool is_local_max = true;
    for (int i = csrRowPtr[idx]; i < csrRowPtr[idx + 1]; ++i) {
        int neighbor = csrColIdx[i];
        if (colors[neighbor] == -1 && scores[neighbor] >= scores[idx]) {
            is_local_max = false;
            break;
        }
    }

    if (is_local_max) {
        // Assign the smallest color not in the neighborhood
        bool found = false;
        int smallest_color = 0;
        while (!found) {
            found = true;
            for (int i = csrRowPtr[idx]; i < csrRowPtr[idx + 1]; ++i) {
                int neighbor = csrColIdx[i];
                if (colors[neighbor] == smallest_color) {
                    smallest_color++;
                    found = false;
                    break;
                }
            }
        }
        colors[idx] = smallest_color;
    }
}

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: ./program <input_file> <output_file>\n";
        return 1;
    }

    std::ifstream infile(argv[1]);
    int n, m;
    infile >> n >> m;

    std::vector<int> edges(2 * m);
    for (int i = 0; i < m; ++i) {
        infile >> edges[2 * i] >> edges[2 * i + 1];
    }
    infile.close();

    std::vector<int> csrRowPtr(n + 1, 0);
    std::vector<int> csrColIdx(2 * m);

    // Build CSR representation
    for (int i = 0; i < m; ++i) {
        csrRowPtr[edges[2 * i]]++;
        csrRowPtr[edges[2 * i + 1]]++;
    }
    for (int i = 1; i <= n; ++i) {
        csrRowPtr[i] += csrRowPtr[i - 1];
    }
    std::vector<int> counter = csrRowPtr;
    for (int i = 0; i < m; ++i) {
        int u = edges[2 * i];
        int v = edges[2 * i + 1];
        csrColIdx[counter[u]++] = v;
        csrColIdx[counter[v]++] = u;
    }

    // Allocate device memory
    int *d_csrRowPtr, *d_csrColIdx, *d_colors;
    float *d_scores;

    cudaMalloc(&d_csrRowPtr, (n + 1) * sizeof(int));
    cudaMalloc(&d_csrColIdx, 2 * m * sizeof(int));
    cudaMalloc(&d_colors, n * sizeof(int));
    cudaMalloc(&d_scores, n * sizeof(float));

    cudaMemcpy(d_csrRowPtr, csrRowPtr.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_csrColIdx, csrColIdx.data(), 2 * m * sizeof(int), cudaMemcpyHostToDevice);

    std::vector<int> colors(n, -1);
    cudaMemcpy(d_colors, colors.data(), n * sizeof(int), cudaMemcpyHostToDevice);

    float milliseconds = 0;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    int blocks = (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    bool finished = false;

    while (!finished) {
        finished = true;
        computeScoresAndColor<<<blocks, THREADS_PER_BLOCK>>>(n, d_csrRowPtr, d_csrColIdx, d_colors, d_scores);
        cudaMemcpy(colors.data(), d_colors, n * sizeof(int), cudaMemcpyDeviceToHost);

        for (int i = 0; i < n; ++i) {
            if (colors[i] == -1) {
                finished = false;
                break;
            }
        }

        cudaMemcpy(d_colors, colors.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);

    std::ofstream outfile(argv[2]);
    for (int i = 0; i < n; ++i) {
        outfile << colors[i] << "\n";
    }
    outfile.close();

    std::cout << "TIME_MS " << milliseconds << "\n";

    cudaFree(d_csrRowPtr);
    cudaFree(d_csrColIdx);
    cudaFree(d_colors);
    cudaFree(d_scores);

    return 0;
}
