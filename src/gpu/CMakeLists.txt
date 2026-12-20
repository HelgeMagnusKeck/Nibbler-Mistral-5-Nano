# The GPU component: device and process start-up, the arena (share block + mapped host memory) with its placement
# check, stream/graph/PDL helpers, the mapped done word. CUDA runtime and Win32 only; on Linux the CUDA runtime, /proc
# and /sys (device_linux.cpp stands for counters.cpp and for the Windows parts of device.cpp).
find_package(CUDAToolkit REQUIRED)
if(WIN32)
    set(fp4_gpu_platform counters.cpp)
else()
    set(fp4_gpu_platform device_linux.cpp device_linux.h)
endif()
add_library(fp4_gpu STATIC
    device.cpp
    ${fp4_gpu_platform}
    arena.cpp
    stream.cpp
    kernels.cu
    result.h
    gpu.h
    held.h
    arena.h
    stream.h
    kernels.h
    kernels.cuh
)
target_link_libraries(fp4_gpu PUBLIC CUDA::cudart_static)
if(WIN32)
    target_link_libraries(fp4_gpu PUBLIC pdh dxgi powrprof advapi32 iphlpapi psapi)
endif()
