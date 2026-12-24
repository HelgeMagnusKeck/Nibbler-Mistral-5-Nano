# lab/screenrows - src/nano lever 93: the head screen's NVFP4 product (262,144 x 3,072, one K-chain) at 16..264 rows
# in every form that keeps prod()'s bits per row (README.md). Needs src/kern/prod: build.cmd <name> lab/screenrows+src/kern/prod
add_executable(lab_screenrows screenrows.cu)
target_link_libraries(lab_screenrows PRIVATE fp4_kern_prod)
target_compile_options(lab_screenrows PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
