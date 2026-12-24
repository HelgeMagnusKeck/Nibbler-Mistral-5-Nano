# kern_dsa_tests: the DSA kernels against an FP64 CPU reference written from docs/nano/03-attention.md (random caches and
# inputs): append formats, scores, exact top-2048 with ties, attention (sparse and dense), decode == prompt bit for bit,
# FP8 KV, the q8 and a4 outputs against kern/prod's W8A8 group and A4 quantizers (hence fp4_kern_prod), then decode
# timings at 32K and 128K context.
add_executable(kern_dsa_tests kern_dsa_tests.cu)
target_link_libraries(kern_dsa_tests PRIVATE fp4_kern_dsa fp4_kern_prod)
target_compile_options(kern_dsa_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
