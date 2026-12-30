find_package(GTest REQUIRED)

add_executable(
  nlcglib_unit_tests local/test_la_wrappers.cpp local/test_solver_wrappers.cpp
                     local/test_smearing.cpp)
target_link_libraries(nlcglib_unit_tests PRIVATE nlcglib_test_support
                                                 GTest::gtest)
add_test(NAME nlcglib.unit_tests COMMAND nlcglib_unit_tests)

# distributed matrices, 2 ranks
add_executable(nlcglib_unit_tests_distributed distributed/test_inner.cpp)
target_link_libraries(nlcglib_unit_tests_distributed
                      PRIVATE nlcglib_test_support GTest::gtest MPI::MPI_CXX)
add_test(NAME nlcglib.unit_tests_distributed
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                 $<TARGET_FILE:nlcglib_unit_tests_distributed> ${MPIEXEC_POSTFLAGS})
