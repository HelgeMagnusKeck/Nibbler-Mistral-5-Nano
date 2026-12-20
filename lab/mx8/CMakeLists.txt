# lab/mx8 - item D3 (docs/research/basalt-0.8-hc-dense.md): the dense prompt products on block-scaled MXFP8 mma.
# fakecheck: the gate emulation's products on random data against the host (a check of the emulation path).
add_executable(mx8_fakecheck fakecheck.cu)
target_link_libraries(mx8_fakecheck PRIVATE fp4_kern_prod)
target_compile_options(mx8_fakecheck PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
