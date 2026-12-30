#ifdef __NLCGLIB__MAGMA
#include "la/magma.hpp"
#include <magma_auxiliary.h>
#include <magma_types.h>
#include <magma_v2.h>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <complex>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

void
check(magma_int_t err, const char* what)
{
  if (err != 0) {
    throw std::runtime_error(std::string(what) + " failed with " + std::to_string(err) + ": " +
                             magma_strerror(err));
  }
}

/// Workspace size as magma_int_t, which has 32 bits unless MAGMA is built with ILP64.
magma_int_t
checked_size(std::int64_t size)
{
  if (size > std::numeric_limits<magma_int_t>::max()) {
    throw std::runtime_error("zheevd_magma: the workspace size overflows magma_int_t");
  }
  return static_cast<magma_int_t>(size);
}

}  // namespace


void
nlcg_init_magma()
{
  // counts its calls, so MAGMA can be used elsewhere in the same process
  check(magma_init(), "magma_init");
}


void
nlcg_finalize_magma()
{
  check(magma_finalize(), "magma_finalize");
}

template <class COMPLEX>
void
zheevd_magma(int n, COMPLEX* dA, int lda, double* w)
{
  // Sizes from the documentation of magma_zheevd_gpu. Only dA is on the device: w and the workspace
  // arrays wA, work, rwork and iwork are passed to LAPACK and have to be host memory.
  const std::int64_t n64 = n;
  const std::int64_t nb = magma_get_zhetrd_nb(n);
  const magma_int_t lwork = checked_size(std::max(n64 + n64 * nb, 2 * n64 + n64 * n64));
  const magma_int_t lrwork = checked_size(1 + 5 * n64 + 2 * n64 * n64);
  const magma_int_t liwork = checked_size(3 + 5 * n64);
  const magma_int_t ldwa = std::max(1, n);

  // not initialized: LAPACK and MAGMA write before they read
  std::unique_ptr<magmaDoubleComplex[]> wA(new magmaDoubleComplex[std::size_t(ldwa) * n]);
  std::unique_ptr<magmaDoubleComplex[]> work(new magmaDoubleComplex[lwork]);
  std::unique_ptr<double[]> rwork(new double[lrwork]);
  std::unique_ptr<magma_int_t[]> iwork(new magma_int_t[liwork]);

  // dA may still be written by kernels on other streams (Kokkos, rocBLAS)
  Kokkos::fence("nlcglib::zheevd_magma");

  magma_int_t info{0};
  // Upper, as the LAPACK version of eigh
  magma_zheevd_gpu(MagmaVec,
                   MagmaUpper,
                   n,
                   reinterpret_cast<magmaDoubleComplex_ptr>(dA),
                   lda,
                   w,
                   wA.get(),
                   ldwa,
                   work.get(),
                   lwork,
                   rwork.get(),
                   lrwork,
                   iwork.get(),
                   liwork,
                   &info);
  check(info, "magma_zheevd_gpu");
}

template void
zheevd_magma(int, Kokkos::complex<double>*, int, double*);
template void
zheevd_magma(int, std::complex<double>*, int, double*);

template <class COMPLEX>
void
zpotrf_magma(int n, COMPLEX* dA, int lda)
{
  Kokkos::fence("nlcglib::zpotrf_magma");
  magma_int_t info{-1};
  magma_zpotrf_gpu(MagmaUpper, n, reinterpret_cast<magmaDoubleComplex_ptr>(dA), lda, &info);
  check(info, "magma_zpotrf_gpu");
}

template void
zpotrf_magma(int, Kokkos::complex<double>*, int);
template void
zpotrf_magma(int, std::complex<double>*, int);


template <class COMPLEX>
void
zpotrs_magma(int n, int nrhs, COMPLEX* dA, int lda, COMPLEX* dB, int ldb)
{
  Kokkos::fence("nlcglib::zpotrs_magma");
  magma_int_t info{-1};
  magma_zpotrs_gpu(MagmaUpper,
                   n,
                   nrhs,
                   reinterpret_cast<magmaDoubleComplex_ptr>(dA),
                   lda,
                   reinterpret_cast<magmaDoubleComplex_ptr>(dB),
                   ldb,
                   &info);
  check(info, "magma_zpotrs_gpu");
}

template void
zpotrs_magma(int, int, Kokkos::complex<double>*, int, Kokkos::complex<double>*, int);
template void
zpotrs_magma(int, int, std::complex<double>*, int, std::complex<double>*, int);

#endif /*__NLCGLIB__MAGMA*/
