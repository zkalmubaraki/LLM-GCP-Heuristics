// Shared host code for the baseline programs (same interface as the LLM programs):
//   ./program <input_file> <output_file>
// input: first line "n m", then m lines "u v" (0-based, each undirected edge once)
// output: n lines, line i = color of vertex i; stdout: "TIME_MS <value>"
#pragma once
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(2); } } while (0)

static void read_csr(const char* path, int& n, std::vector<int>& rp, std::vector<int>& ci) {
  FILE* f = fopen(path, "r");
  if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
  long long m;
  if (fscanf(f, "%d %lld", &n, &m) != 2) { fprintf(stderr, "bad header\n"); exit(1); }
  std::vector<int> eu(m), ev(m), deg(n, 0);
  for (long long i = 0; i < m; i++) {
    if (fscanf(f, "%d %d", &eu[i], &ev[i]) != 2) { fprintf(stderr, "bad edge\n"); exit(1); }
    deg[eu[i]]++; deg[ev[i]]++;
  }
  fclose(f);
  rp.assign(n + 1, 0);
  for (int v = 0; v < n; v++) rp[v + 1] = rp[v] + deg[v];
  ci.assign(rp[n], 0);
  std::vector<int> pos(rp.begin(), rp.end() - 1);
  for (long long i = 0; i < m; i++) { ci[pos[eu[i]]++] = ev[i]; ci[pos[ev[i]]++] = eu[i]; }
}

static void write_colors(const char* path, const std::vector<int>& col) {
  FILE* f = fopen(path, "w");
  for (size_t i = 0; i < col.size(); i++) fprintf(f, "%d\n", col[i]);
  fclose(f);
}

// deterministic per-vertex pseudo-random priority (splitmix64), no cuRAND needed
__host__ __device__ inline unsigned long long hash64(unsigned long long x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

// smallest color not used by any colored neighbour (no fixed cap on colors)
__device__ inline int smallest_free(const int* rp, const int* ci, const int* col, int v) {
  int c = 0;
  bool clash = true;
  while (clash) {
    clash = false;
    for (int i = rp[v]; i < rp[v + 1]; i++) if (col[ci[i]] == c) { clash = true; c++; break; }
  }
  return c;
}
