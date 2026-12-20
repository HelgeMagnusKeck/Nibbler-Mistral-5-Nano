# fp4_kern_head: the stage-1 output head of spec 07 (design A15) for 1..32 rows: full BF16 lm_head product through
# fp4_kern_prod, then argmax, log-sum-exp and top-k with log-probabilities per row.
# --fmad=false: the same contraction in every kernel (design A1, "Compiler").
find_package(CUDAToolkit REQUIRED)
add_library(fp4_kern_head STATIC head.cu head.h head2.cu head2.h)
target_link_libraries(fp4_kern_head PUBLIC fp4_kern_prod)
target_compile_options(fp4_kern_head PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
