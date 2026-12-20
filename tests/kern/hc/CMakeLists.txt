# kern_hc_tests: hyper-connection reads on real checkpoint modules against gen_hc.py's float64 reference, row
# identity across window sizes, speed per read. Fixture: data/hc_cases.bin (python -I tests/kern/hc/gen_hc.py).
add_executable(kern_hc_tests hc_tests.cu ../fixture.h)
target_link_libraries(kern_hc_tests PRIVATE fp4_kern_hc)
target_compile_definitions(kern_hc_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
