# fp4_kern_hc: the hyper-connection reads (spec 01 4.4-4.5): one kernel per read with the write folded in, embedding
# rows into the four streams, the final mixer; three paths with the same bits per row: hc.cu (M1, up to 8 rows),
# window.cu (up to 32 rows), chunk.cu (prompt chunks); e4m3.cu: the stage-2 weight format (A6). --fmad=false: every fused multiply-add is written out (A1).
add_library(fp4_kern_hc STATIC hc.cu window.cu chunk.cu e4m3.cu hc.h common.cuh device.cuh)
target_compile_options(fp4_kern_hc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -Xptxas=-v>)
