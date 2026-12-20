# The loader: safetensors -> device block and mapped host memory, unbuffered overlapped reads, conversion on the GPU
# (routed experts into fragment order). Needs fp4_gpu and fp4_model.
if(WIN32)
    set(fp4_load_reader reader.cpp)
else()
    set(fp4_load_reader reader_linux.cpp)
endif()
add_library(fp4_load STATIC
    plan.cpp
    loader.cpp
    ${fp4_load_reader}
    convert.cu
    loader.h
    reader.h
    convert.h
    fragment.h
)
target_link_libraries(fp4_load PUBLIC fp4_gpu fp4_model)
