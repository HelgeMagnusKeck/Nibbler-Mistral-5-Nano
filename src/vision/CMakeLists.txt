# The vision tower (docs/spec/18-vision-tower.md): the model.visual.* weights from the checkpoint, all steps on our own
# kernels (the products in gemm.cu). Needs fp4_gpu, fp4_model.
add_library(fp4_vision STATIC
    tower.cpp
    kernels.cu
    attention.cu
    gemm.cu
    tower.h
    kernels.h
)
target_link_libraries(fp4_vision PUBLIC fp4_gpu fp4_model)

add_library(fp4_mistral_vision STATIC
    mistral_tower.cpp
    mistral_kernels.cu
    mistral_tower.h
    mistral_kernels.h
)
target_link_libraries(fp4_mistral_vision PUBLIC fp4_vision)
if(TARGET CUDA::cublas_static)
    target_link_libraries(fp4_mistral_vision PUBLIC CUDA::cublas_static)
else()
    target_link_libraries(fp4_mistral_vision PUBLIC CUDA::cublas)
endif()

if(TARGET nibbler)
    target_sources(nibbler PRIVATE "${CMAKE_SOURCE_DIR}/src/server/gpu_tower.cpp")
    target_link_libraries(nibbler PRIVATE fp4_mistral_vision)
    target_compile_definitions(nibbler PRIVATE FP4_WITH_VISION)
endif()
