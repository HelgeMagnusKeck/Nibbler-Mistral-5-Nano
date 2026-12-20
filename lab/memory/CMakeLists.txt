# lab/memory - where the weights and the lookup table live, and how fast the GPU reads each kind of memory.
add_executable(lab_memory memory.cu)
target_link_libraries(lab_memory PRIVATE pdh advapi32)
