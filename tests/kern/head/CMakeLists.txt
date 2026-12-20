# kern_head_tests: fp4_kern_head on the real lm_head: logits against a CPU double sum, selection against a CPU sort,
# the tie rule, row identity, a PDL graph, and time per call against the byte model.
add_executable(kern_head_tests head_tests.cu)
target_link_libraries(kern_head_tests PRIVATE fp4_kern_head)
target_compile_options(kern_head_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(kern_head_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
# kern_head2_tests: the stage-2 head (head2.h): conversion against the host reference, head_screen (screened top-K ==
# full two-plane top-K), logit error against the BF16 head and float64, row identity, fallback rows, speed per pass.
add_executable(kern_head2_tests head2_tests.cu)
target_link_libraries(kern_head2_tests PRIVATE fp4_kern_head fp4_kern_draft)
target_compile_options(kern_head2_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(kern_head2_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
# head2_study: host only, no GPU: survivors of a lighter head screen (NVFP4 / 2-bit) under provable bounds.
add_executable(head2_study head2_study.cu)
target_link_libraries(head2_study PRIVATE fp4_kern_head)
target_compile_definitions(head2_study PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
