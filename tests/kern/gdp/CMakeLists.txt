# kern_gdp_tests: the GDP kernel against an FP64 CPU reference written from spec 02 (random inputs), prompt == decode
# bit for bit, batched decode with a row -> state table, input / output formats, the window form (a state after every
# row), the q8 output against kern/prod's W8A8 group quantizer (hence fp4_kern_prod), then the decode and prompt timings.
add_executable(kern_gdp_tests kern_gdp_tests.cu)
target_link_libraries(kern_gdp_tests PRIVATE fp4_kern_gdp fp4_kern_prod)
target_compile_options(kern_gdp_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
