#include <gtest/gtest.h>
#include <mpi.h>
#include <Kokkos_Core.hpp>
#include "../local/test_common.hpp"
#include "la/dvector.hpp"
#include "la/lapack.hpp"

using namespace nlcglib;
using namespace nlcglib::test;

template <class T>
class DistributedInner : public ::testing::Test
{
};

TYPED_TEST_SUITE(DistributedInner, KokkosMemTypes, MemSpaceNames);

/// c = a^H b, rows distributed over the ranks. The matrices are large enough that the local gemm on
/// the device is still running when inner() reaches the allreduce, which must wait for it.
TYPED_TEST(DistributedInner, MatchesReference)
{
  Communicator comm(MPI_COMM_WORLD);
  const bool host = std::is_same<TypeParam, Kokkos::HostSpace>::value;
  const int nrows = host ? 2000 : 40000;  // local number of rows
  const int ncols = host ? 40 : 400;

  auto make = [&](int m, int n) {
    return cmatrix_t<TypeParam>(Map<>(comm, SlabLayoutV({{0, 0, m, n}})));
  };
  auto a = make(nrows, ncols);
  auto b = make(nrows, ncols);
  auto c = make(ncols, ncols);

  // a = 1 + rank, b = i  ->  c = i * nrows * sum_r (1 + r)
  Kokkos::deep_copy(a.array(), complex_double(1.0 + comm.rank(), 0));
  Kokkos::deep_copy(b.array(), complex_double(0, 1));
  const double ref = 0.5 * nrows * comm.size() * (comm.size() + 1.0);

  for (int repeat = 0; repeat < 10; ++repeat) {
    Kokkos::deep_copy(c.array(), complex_double(-1, -1));
    inner(c, a, b);
    auto c_host = to_host(c);
    double err = 0;
    for (int j = 0; j < ncols; ++j)
      for (int i = 0; i < ncols; ++i)
        err = std::max(err, Kokkos::abs(c_host(i, j) - complex_double(0, ref)));
    EXPECT_LT(err, 1e-12 * ref) << "repeat " << repeat << ", rank " << comm.rank();
  }
}

int
main(int argc, char* argv[])
{
  ::testing::InitGoogleTest(&argc, argv);
  Communicator::init(argc, argv);
  Kokkos::initialize();
  int result = RUN_ALL_TESTS();
  Kokkos::finalize();
  // fail on all ranks if one of them fails
  MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  Communicator::finalize();
  return result;
}
