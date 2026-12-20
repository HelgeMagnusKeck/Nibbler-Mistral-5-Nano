# fp4_kern_moe: the MoE block of spec 04 for 1..32 rows (router, top-8, routed NVFP4 experts, shared expert,
# combine) as six PDL kernels built on fp4_kern_prod's canonical product.
# --fmad=false: every product and epilogue must contract the same way in every kernel (design A1, "Compiler").
find_package(CUDAToolkit REQUIRED)
add_library(fp4_kern_moe STATIC moe.cu moe.h)
target_link_libraries(fp4_kern_moe PUBLIC fp4_kern_prod)
target_compile_options(fp4_kern_moe PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
