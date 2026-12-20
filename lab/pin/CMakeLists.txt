# lab/pin - Linux: how fast the loader can pin ~20 GiB of host memory, and how the GPU then reads it (issues #6/#7).
if(NOT WIN32)
    add_executable(lab_pin pin.cu)
endif()
