#include "BatchState.cuh"
#include "cuCommon.cuh"
#include <stdexcept>

BatchState::BatchState(int n, int ns) {
  if (n <= 0)
    throw std::invalid_argument("BatchState: number of states must be > 0");
  if (ns <= 0)
    throw std::invalid_argument("BatchState: number of species must be > 0");

  n_ = n;
  ns_ = ns;
  // Multiple of 32: a warp's 32 states share one aligned segment per row, and
  // every row starts 256-byte aligned (32 doubles), like the cudaMalloc base.
  ld_ = ((n + 31)/32)*32;

  // Host buffers first: a constructor that throws never runs its destructor,
  // so a bad_alloc here after cudaMalloc would leak the device allocation.
  // Padding states n..ld-1 get a benign valid state once here (zeros would
  // give log(0) and 1/0 in the kernels); upload() only overwrites the n real states.
  h_in_.assign((2 + (size_t)ns_) * ld_, 1.0 / ns_);   // Y padding = 1/ns
  for (int s = n_; s < ld_; ++s) {
    h_in_[s]       = 1000.0;     // T [K]
    h_in_[ld_ + s] = 101325.0;   // P [Pa]
  }
  h_out_.assign((1 + (size_t)ns_) * ld_, 0.);

  // One allocation: inputs (2+ns rows) followed by outputs (ns+1 rows).
  size_t total = (size_t)ld_ * (3 + 2 * (size_t)ns_);
  CUDA_CHECK(cudaMalloc(&d_base_, total*sizeof(double)));

  T_ = d_base_;
  P_ = T_ + ld_;
  Y_ = P_ + ld_;
  wdot_ = Y_ + (size_t)ns_*ld_;
  Q_ = wdot_ + (size_t)ns_*ld_;
}

BatchState::~BatchState() {
  CUDA_CHECK(cudaFree(d_base_));
}

void BatchState::upload(const double* T, const double* P, const double* Y_aos) {
  double* hT = h_in_.data();
  double* hP = hT + ld_;
  double* hY = hP + ld_;

  for (int s = 0; s < n_; ++s) {
    hT[s] = T[s];
    hP[s] = P[s];
  }

  // AoS -> SoA: Y_aos[s*ns + k] -> hY[k*ld + s]. Reads contiguous, writes strided by ld.
  for (int s = 0; s < n_; ++s) {
    const double* Ys = Y_aos + (size_t)s * ns_;
    for (int k = 0; k < ns_; ++k)
      hY[(size_t)k * ld_ + s] = Ys[k];
  }

  // T_, P_, Y_ are contiguous on the device, so the whole input block is one copy.
  CUDA_CHECK(cudaMemcpy(T_, h_in_.data(), h_in_.size() * sizeof(double),
                        cudaMemcpyHostToDevice));
}

void BatchState::download(double* wdot_aos, double* Q) {
  // wdot_ and Q_ are contiguous on the device, so the whole output block is one copy.
  // cudaMemcpy on the default stream waits for earlier kernels to finish.
  CUDA_CHECK(cudaMemcpy(h_out_.data(), wdot_, h_out_.size() * sizeof(double),
                        cudaMemcpyDeviceToHost));
  double* hW = h_out_.data();
  double* hQ = hW + (size_t)ns_ * ld_;

  // SoA -> AoS for the n real states only: hW[k*ld + s] -> wdot_aos[s*ns + k].
  // Writes contiguous, reads strided by ld.
  for (int s=0; s<n_; s++) {
    Q[s] = hQ[s];
    for (int k=0; k<ns_; k++) {
      wdot_aos[(size_t)s * ns_ + k] = hW[(size_t)k * ld_ + s];
    }
  }
}

BatchView BatchState::view() const {
  BatchView bv;
  bv.n = n_;
  bv.ld = ld_;
  bv.ns = ns_;
  bv.T = T_;
  bv.P = P_;
  bv.Y = Y_;
  bv.wdot = wdot_;
  bv.Q = Q_;
  return bv;
}
