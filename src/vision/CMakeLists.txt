# The vision tower (docs/spec/18-vision-tower.md): the model.visual.* weights from the checkpoint, all steps on our own
# kernels (the products in gemm.cu). Needs fp4_gpu, fp4_model.
add_library(fp4_vision STATIC
    tower.cpp
    kernels.cu
    attention.cu
    gemm.cu
    pixtral.cpp
    pixtral_kernels.cu
    pixtral.h
    pixtral_kernels.h
    tower.h
    kernels.h
)
target_link_libraries(fp4_vision PUBLIC fp4_gpu fp4_model fp4_json)
