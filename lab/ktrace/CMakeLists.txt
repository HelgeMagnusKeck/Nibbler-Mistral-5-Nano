# lab/ktrace - kernel trace by CUPTI injection (CUDA_INJECTION64_PATH), for decode step profiles when nsys fails.
add_library(ktrace SHARED ktrace.cpp)
target_link_libraries(ktrace PRIVATE CUDA::cupti)
