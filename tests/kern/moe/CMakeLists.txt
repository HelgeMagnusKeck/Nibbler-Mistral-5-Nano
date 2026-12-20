# kern_moe_tests: fp4_kern_moe on the real weights of layers 0 and 20 against gen_moe.py's numpy reference
# (data/moe_L*.bin), row identity (design A4), a PDL graph, and time per layer against the byte model.
add_executable(kern_moe_tests moe_tests.cu)
target_link_libraries(kern_moe_tests PRIVATE fp4_kern_moe)
target_compile_options(kern_moe_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(kern_moe_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
