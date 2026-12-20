# lab/mk - can one persistent kernel per decode step beat a graph of separate kernels with PDL (Nano lever 7)?
add_executable(lab_mk mk.cu)
# cooperative_groups (grid.sync) includes CCCL, which refuses MSVC's traditional preprocessor
target_compile_options(lab_mk PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
