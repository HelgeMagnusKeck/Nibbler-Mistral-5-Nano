# lab/cpu - host-only experiments: what the 20 cores are and what CPU-side work costs. No CUDA.
add_executable(cpu_try cpu_try.cpp)
target_link_libraries(cpu_try PRIVATE advapi32 synchronization)
