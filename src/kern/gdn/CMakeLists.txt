# fp4_kern_gdn: the Gated DeltaNet kernels between a linear-attention layer's input products and out_proj
# (conv, q/k norm, gates, the delta-rule step, gated RMS norm, commit). --fmad=false: the step's bits must not depend
# on how the compiler contracts (design A1/A2); wanted fusions are written as __fmaf_rn.
add_library(fp4_kern_gdn STATIC gdn.cu gdn.h)
target_compile_options(fp4_kern_gdn PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
