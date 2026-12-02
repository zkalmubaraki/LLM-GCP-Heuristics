// Luby-style MIS coloring (Luby 1986): color classes are built one at a time; each
// class is a maximal independent set of the still-uncolored vertices, found with
// Luby's randomized rounds (local maxima of fresh random priorities join the set,
// their neighbours are excluded) until no undecided vertex remains.
#include "common.h"

// state: 0 = undecided, 1 = in current set, 2 = excluded for this color; col = -1 uncolored
__global__ void luby_select(const int* rp, const int* ci, const int* col, const int* state,
                            int* join, int n, unsigned long long salt, int* any) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  join[v] = 0;
  if (col[v] != -1 || state[v] != 0) return;
  *any = 1;
  unsigned long long pv = hash64(salt ^ (unsigned long long)v);
  for (int i = rp[v]; i < rp[v + 1]; i++) {
    int u = ci[i];
    if (col[u] != -1 || state[u] != 0) continue;
    unsigned long long pu = hash64(salt ^ (unsigned long long)u);
    if (pu > pv || (pu == pv && u < v)) return;
  }
  join[v] = 1;
}

__global__ void luby_apply(const int* rp, const int* ci, const int* col, int* state, const int* join, int n) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n || col[v] != -1 || state[v] != 0) return;
  if (join[v]) { state[v] = 1; return; }
  for (int i = rp[v]; i < rp[v + 1]; i++) if (join[ci[i]]) { state[v] = 2; return; }
}

__global__ void luby_commit(int* col, int* state, int n, int c, int* left) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  if (col[v] == -1 && state[v] == 1) col[v] = c;
  if (col[v] == -1) *left = 1;
  state[v] = 0;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s in out\n", argv[0]); return 1; }
  int n; std::vector<int> rp, ci; read_csr(argv[1], n, rp, ci);
  int *d_rp, *d_ci, *d_col, *d_state, *d_join, *d_flag;
  CK(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
  CK(cudaMalloc(&d_ci, (ci.size() + 1) * sizeof(int)));
  CK(cudaMalloc(&d_col, n * sizeof(int))); CK(cudaMalloc(&d_state, n * sizeof(int)));
  CK(cudaMalloc(&d_join, n * sizeof(int))); CK(cudaMalloc(&d_flag, sizeof(int)));
  CK(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
  if (!ci.empty()) CK(cudaMemcpy(d_ci, ci.data(), ci.size() * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemset(d_col, 0xFF, n * sizeof(int))); CK(cudaMemset(d_state, 0, n * sizeof(int)));
  cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
  int th = 256, bl = (n + th - 1) / th, c = 0, left = 1;
  unsigned long long round = 0;
  cudaEventRecord(t0);
  while (left) {
    int any = 1;
    while (any) {  // build one maximal independent set
      any = 0; CK(cudaMemcpy(d_flag, &any, sizeof(int), cudaMemcpyHostToDevice));
      luby_select<<<bl, th>>>(d_rp, d_ci, d_col, d_state, d_join, n, hash64(42ULL + round++), d_flag);
      luby_apply<<<bl, th>>>(d_rp, d_ci, d_col, d_state, d_join, n);
      CK(cudaGetLastError());
      CK(cudaMemcpy(&any, d_flag, sizeof(int), cudaMemcpyDeviceToHost));
    }
    left = 0; CK(cudaMemcpy(d_flag, &left, sizeof(int), cudaMemcpyHostToDevice));
    luby_commit<<<bl, th>>>(d_col, d_state, n, c++, d_flag);
    CK(cudaMemcpy(&left, d_flag, sizeof(int), cudaMemcpyDeviceToHost));
  }
  cudaEventRecord(t1); cudaEventSynchronize(t1);
  float ms = 0; cudaEventElapsedTime(&ms, t0, t1);
  std::vector<int> col(n); CK(cudaMemcpy(col.data(), d_col, n * sizeof(int), cudaMemcpyDeviceToHost));
  write_colors(argv[2], col);
  printf("TIME_MS %.4f\n", ms);
  return 0;
}
