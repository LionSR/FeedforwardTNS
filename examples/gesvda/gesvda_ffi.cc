// XLA FFI handler: batched thin SVD with cuSOLVER gesvdaStridedBatched.
// Input  x : (batch, r, c) row-major with r <= c  (a wide matrix X, e.g. a PEPS boundary block).
// Column-major the same buffer is M = X^T, c x r, tall, which is what gesvda wants (m >= n).
//   M = U S V^T  =>  X = V S U^T
// Outputs: vbuf (batch, r, r) = row-major view of V (so U_X = vbuf^T),
//          s    (batch, r),
//          ubuf (batch, r, c) = row-major view of U (so Vh_X = ubuf),
//          res  (batch,) Frobenius residual estimate per matrix (host value copied back),
//          info (batch,) int32.
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <vector>
#include <string>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

static cusolverDnHandle_t handle_for(cudaStream_t stream) {
  static cusolverDnHandle_t h = nullptr;
  if (!h) cusolverDnCreate(&h);
  cusolverDnSetStream(h, stream);
  return h;
}

template <typename T> struct Api;
template <> struct Api<double> {
  static constexpr auto bufsize = cusolverDnDgesvdaStridedBatched_bufferSize;
  static constexpr auto run = cusolverDnDgesvdaStridedBatched;
};
template <> struct Api<float> {
  static constexpr auto bufsize = cusolverDnSgesvdaStridedBatched_bufferSize;
  static constexpr auto run = cusolverDnSgesvdaStridedBatched;
};

template <typename T, ffi::DataType DT>
ffi::Error Impl(cudaStream_t stream, ffi::Buffer<DT> x,
                ffi::ResultBuffer<DT> vbuf, ffi::ResultBuffer<DT> s, ffi::ResultBuffer<DT> ubuf,
                ffi::ResultBuffer<ffi::F64> res, ffi::ResultBuffer<ffi::S32> info) {
  auto dims = x.dimensions();
  if (dims.size() != 3) return ffi::Error::InvalidArgument("x must be (batch, r, c)");
  int batch = dims[0], r = dims[1], c = dims[2];
  if (r > c) return ffi::Error::InvalidArgument("need r <= c (wide input)");
  int m = c, n = r, rank = r;
  cusolverDnHandle_t h = handle_for(stream);
  const T* A = x.typed_data();
  T* U = ubuf->typed_data();   // col-major m x rank, ldu = m
  T* V = vbuf->typed_data();   // col-major n x rank, ldv = n
  T* S = s->typed_data();
  long long sA = (long long)m * n, sU = (long long)m * rank, sV = (long long)n * rank, sS = rank;
  int lwork = 0;
  auto st = Api<T>::bufsize(h, CUSOLVER_EIG_MODE_VECTOR, rank, m, n, A, m, sA, S, sS, U, m, sU, V, n, sV, &lwork, batch);
  if (st != CUSOLVER_STATUS_SUCCESS) return ffi::Error::Internal("gesvda bufferSize failed " + std::to_string(st));
  T* work = nullptr; int* dinfo = info->typed_data();
  if (cudaMallocAsync(&work, sizeof(T) * (size_t)lwork + 16, stream) != cudaSuccess) return ffi::Error::Internal("cudaMallocAsync failed");
  std::vector<double> hres(batch);
  st = Api<T>::run(h, CUSOLVER_EIG_MODE_VECTOR, rank, m, n, A, m, sA, S, sS, U, m, sU, V, n, sV, work, lwork, dinfo, hres.data(), batch);
  cudaFreeAsync(work, stream);
  if (st != CUSOLVER_STATUS_SUCCESS) return ffi::Error::Internal("gesvdaStridedBatched failed " + std::to_string(st));
  // h_R_nrmF is a host output: the library has synchronized the stream to fill it.
  cudaMemcpyAsync(res->typed_data(), hres.data(), sizeof(double) * batch, cudaMemcpyHostToDevice, stream);
  cudaStreamSynchronize(stream);
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    gesvda_f64, (Impl<double, ffi::F64>),
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::S32>>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    gesvda_f32, (Impl<float, ffi::F32>),
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::S32>>());
