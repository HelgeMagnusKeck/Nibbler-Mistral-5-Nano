# kern_gdn_tests: the Gated DeltaNet kernels against the FP64 spec reference (fixtures from make_fixture.py), window and
# commit bit-identity with single rows, a CPU twin of the step, then us per layer and state GB/s.
add_executable(kern_gdn_tests kern_gdn_tests.cu)
target_link_libraries(kern_gdn_tests PRIVATE fp4_kern_gdn)
target_compile_options(kern_gdn_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(kern_gdn_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
