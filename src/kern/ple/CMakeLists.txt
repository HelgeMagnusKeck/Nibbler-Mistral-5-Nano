# fp4_kern_ple: layer 1's PLE block (spec 06): n-gram gather and the mix kernel (gate, norms, conv over the
# position ring, H'). The key/value products between them are fp4::kern::prod (src/kern/prod).
# Uses src/kern/hc/device.cuh (shared device helpers of the hc and ple families).
add_library(fp4_kern_ple STATIC ple.cu ple.h)
target_compile_options(fp4_kern_ple PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -Xptxas=-v>)
