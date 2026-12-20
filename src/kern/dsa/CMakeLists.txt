# fp4_kern_dsa: the DSA (sparse MQA with a lightning indexer) core of Mistral 5 Nano between an attention layer's input
# products and wo: KV + indexer-key caches, FP8 index scores, exact top-2048, attention over the selection, merge.
# --fmad=false (also set by the root): the bits must not depend on how the compiler contracts.
add_library(fp4_kern_dsa STATIC dsa.cu dsa.h)
target_compile_options(fp4_kern_dsa PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
