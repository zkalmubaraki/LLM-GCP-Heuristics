// Jones-Plassmann (1993): random priorities; in each round every uncolored vertex
// whose priority beats all uncolored neighbours takes the smallest free color.
#include "common.h"

__global__ void jp_round(const int* rp, const int* ci, const unsigned long long* pri,
                         const int* col_in, int* col_out, int n, int* changed) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  col_out[v] = col_in[v];
  if (col_in[v] != -1) return;
  for (int i = rp[v]; i < rp[v + 1]; i++) {
    int u = ci[i];
    if (col_in[u] == -1 && (pri[u] > pri[v] || (pri[u] == pri[v] && u < v))) return;
  }
  col_out[v] = smallest_free(rp, ci, col_in, v);
  *changed = 1;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s in out\n", argv[0]); return 1; }
  int n; std::vector<int> rp, ci; read_csr(argv[1], n, rp, ci);
  std::vector<unsigned long long> pri(n);
  for (int v = 0; v < n; v++) pri[v] = hash64(42ULL * 1000003ULL + v);
  int *d_rp, *d_ci, *d_a, *d_b, *d_ch; unsigned long long* d_pri;
  CK(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
  CK(cudaMalloc(&d_ci, (ci.size() + 1) * sizeof(int)));
  CK(cudaMalloc(&d_a, n * sizeof(int))); CK(cudaMalloc(&d_b, n * sizeof(int)));
  CK(cudaMalloc(&d_pri, n * sizeof(unsigned long long))); CK(cudaMalloc(&d_ch, sizeof(int)));
  CK(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
  if (!ci.empty()) CK(cudaMemcpy(d_ci, ci.data(), ci.size() * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_pri, pri.data(), n * sizeof(unsigned long long), cudaMemcpyHostToDevice));
  CK(cudaMemset(d_a, 0xFF, n * sizeof(int)));
  cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
  int th = 256, bl = (n + th - 1) / th, h = 1;
  cudaEventRecord(t0);
  while (h) {
    h = 0; CK(cudaMemcpy(d_ch, &h, sizeof(int), cudaMemcpyHostToDevice));
    jp_round<<<bl, th>>>(d_rp, d_ci, d_pri, d_a, d_b, n, d_ch);
    CK(cudaGetLastError());
    CK(cudaMemcpy(&h, d_ch, sizeof(int), cudaMemcpyDeviceToHost));
    int* t = d_a; d_a = d_b; d_b = t;
  }
  cudaEventRecord(t1); cudaEventSynchronize(t1);
  float ms = 0; cudaEventElapsedTime(&ms, t0, t1);
  std::vector<int> col(n); CK(cudaMemcpy(col.data(), d_a, n * sizeof(int), cudaMemcpyDeviceToHost));
  write_colors(argv[2], col);
  printf("TIME_MS %.4f\n", ms);
  return 0;
}
