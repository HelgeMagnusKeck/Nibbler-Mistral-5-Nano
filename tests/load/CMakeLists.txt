# Load tests (milestone M1): load_placement (design F2/A9), load_tensors (F5), gpu_basics (fp4_gpu's helpers).
# Each loads or runs on the GPU: run through tools\gpu.ps1.
add_executable(load_placement placement.cpp common.h)
target_link_libraries(load_placement PRIVATE fp4_load)

add_executable(load_tensors tensors.cpp common.h)
target_link_libraries(load_tensors PRIVATE fp4_load)
target_compile_definitions(load_tensors PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

add_executable(gpu_basics gpu_basics.cpp gpu_basics_kernels.cu common.h)
target_link_libraries(gpu_basics PRIVATE fp4_load)

# The read queue alone (no GPU unless --pinned): blocks against the mapped file, the end of a file, the Linux fallbacks.
add_executable(load_reader reader.cpp common.h)
target_link_libraries(load_reader PRIVATE fp4_load)
