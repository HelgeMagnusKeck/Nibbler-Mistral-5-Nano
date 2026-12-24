# lab/head3 - src/nano lever 91: a 3-bit plane head screen product against today's NVFP4 screen product, and the
# 1-bit plane's refinement reads (README.md). Needs src/kern/prod: build.cmd <name> lab/head3+src/kern/prod
add_executable(lab_head3 head3.cu)
target_link_libraries(lab_head3 PRIVATE fp4_kern_prod)
