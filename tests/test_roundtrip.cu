// M1.1 round trip: upload -> kernel through view() -> download, compared bit for bit.
// The kernel only moves data (wdot = Y, Q = T + P); it is not chemistry. Tagged
// values (Y = 1000*s + k) expose any AoS/SoA mix-up, n = 1000 exercises the
// padding states, and one sentinel past each output array catches overruns.
#include "BatchState.cuh"
#include "cuCommon.cuh"
#include <vector>

__global__ void copy_kernel(BatchView b) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= b.ld) // padding states run too, like a real kernel
    return;
  for (int k = 0; k < b.ns; ++k) 
    b.wdot[(size_t)k * b.ld + s] = Yat(b, k, s);

  b.Q[s] = b.T[s] + b.P[s];
}

int check(int n, int ns) {
  std::vector<double> T(n), P(n), Y((size_t)n * ns), w((size_t)n * ns + 1, 7.0), Q(n + 1, 7.0);
  for (int s = 0; s < n; ++s) { 
    T[s] = 300 + s; P[s] = 1e6 * s;
    for (int k = 0; k < ns; ++k) 
      Y[(size_t)s * ns + k] = 1000.0 * s + k; 
  }

  BatchState b(n, ns);
  
  b.upload(T.data(), P.data(), Y.data());
  BatchView v = b.view();

  copy_kernel<<<(v.ld + 127) / 128, 128>>>(v);
  CUDA_CHECK(cudaGetLastError());
  b.download(w.data(), Q.data());

  long bad = (w.back() != 7.0) + (Q.back() != 7.0);
  for (int s = 0; s < n; ++s) {
    bad += Q[s] != T[s] + P[s];
    for (int k = 0; k < ns; ++k) 
      bad += w[(size_t)s * ns + k] != Y[(size_t)s * ns + k];
  }
  std::printf("n=%d ns=%d ld=%d mismatches=%ld\n", n, ns, v.ld, bad);
  return bad != 0;
}

int main() {
  return check(1000, 10) | check(32, 53) | check(1, 621) | check(16384, 621); 
}
