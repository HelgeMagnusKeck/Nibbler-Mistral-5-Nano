# The QSA kernel family: the full-attention layers' norms, rotation, KV append, indexer (group keys, scores, top-k)
# and attention over the selected cells (spec 03, design A3). CUDA runtime only.
add_library(fp4_kern_qsa STATIC qsa.cu qsa.h)
# A1: no contraction by the compiler; every FMA is an explicit __fmaf_rn, so all paths share one arithmetic.
target_compile_options(fp4_kern_qsa PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
