// NVIDIA library baseline: cuSPARSE csrcolor (Naumov, Castonguay & Cohen, NVIDIA
// Research NVR-2015-001), the library implementation of parallel graph coloring that
// ships with the CUDA Toolkit. fractionToColor = 1.0 so every vertex is colored by
// the algorithm itself. Same interface as all other programs.
// LINK: -lcusparse
#include "common.h"
#include <cusparse.h>

#define CS(x) do { cusparseStatus_t s = (x); if (s != CUSPARSE_STATUS_SUCCESS) { \
  fprintf(stderr, "cuSPARSE error %d at %s:%d\n", (int)s, __FILE__, __LINE__); exit(3); } } while (0)

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s in out\n", argv[0]); return 1; }
  int n; std::vector<int> rp, ci;
  read_csr(argv[1], n, rp, ci);
  int nnz = rp[n];
  std::vector<int> col(n, 0);
  if (n == 0) { write_colors(argv[2], col); printf("TIME_MS 0\n"); return 0; }
  int *d_rp, *d_ci, *d_col, *d_reo; float* d_val;
  CK(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
  CK(cudaMalloc(&d_ci, (nnz > 0 ? nnz : 1) * sizeof(int)));
  CK(cudaMalloc(&d_val, (nnz > 0 ? nnz : 1) * sizeof(float)));
  CK(cudaMalloc(&d_col, n * sizeof(int)));
  CK(cudaMalloc(&d_reo, n * sizeof(int)));
  std::vector<float> ones(nnz > 0 ? nnz : 1, 1.0f);
  CK(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
  if (nnz) CK(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_val, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice));
  cusparseHandle_t h; CS(cusparseCreate(&h));
  cusparseMatDescr_t descr; CS(cusparseCreateMatDescr(&descr));
  CS(cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL));
  CS(cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO));
  cusparseColorInfo_t info; CS(cusparseCreateColorInfo(&info));
  float frac = 1.0f; int ncolors = 0;
  cudaEvent_t t0, t1; CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
  CK(cudaEventRecord(t0));
  CS(cusparseScsrcolor(h, n, nnz, descr, d_val, d_rp, d_ci, &frac, &ncolors, d_col, d_reo, info));
  CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
  float ms = 0; CK(cudaEventElapsedTime(&ms, t0, t1));
  CK(cudaMemcpy(col.data(), d_col, n * sizeof(int), cudaMemcpyDeviceToHost));
  write_colors(argv[2], col);
  printf("TIME_MS %.4f\n", ms);
  fprintf(stderr, "ncolors reported by cuSPARSE: %d\n", ncolors);
  cusparseDestroyColorInfo(info); cusparseDestroyMatDescr(descr); cusparseDestroy(h);
  return 0;
}
