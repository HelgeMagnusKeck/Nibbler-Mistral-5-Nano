# fp4_kern_gdp: the GDP (Gated DeltaProduct) mixer core of Mistral 5 Nano between a GDP layer's input projections and
# wo (conv, SiLU, q/k L2 norm, gates, three delta-rule updates per token, gated RMSNorm). --fmad=false: the bits must
# not depend on how the compiler contracts; wanted fusions are written as __fmaf_rn.
add_library(fp4_kern_gdp STATIC gdp.cu gdp.h)
target_compile_options(fp4_kern_gdp PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
