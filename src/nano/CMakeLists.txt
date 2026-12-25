# fp4_nano: the Mistral 5 Nano engine - params.json and the block plan, the loader (BF16 trunk as shipped, routed
# experts MXFP4 -> NVFP4 in kern/prod's fragment order), the residual / attention / MoE kernels, the forward pass.
# generate.cpp: one sequence from prompt to last token (greedy / sampled, MTP rounds) for the tools.
# nano_run: load, prompt, generate (run through tools\gpu.ps1 -TimeoutSec 180).
# Needs src/json, src/text (copy views), src/gpu, src/model, src/load, src/kern/prod, src/kern/gdp, src/kern/dsa.
find_package(CUDAToolkit REQUIRED)
add_library(fp4_nano STATIC
    config.cpp
    vq_gguf.cpp
    vq_load.cpp
    hold.cpp
    weights.cpp
    forward.cpp
    sample.cpp
    sample_dev.cu
    engine.cpp
    kv_pool.cpp
    generate.cpp
    expert.cu
    convert.cu
    kernels.cu
    moe_decode.cu
    moe_prompt.cu
    moe_sparse.cu
    moe_mk.cu
    vq_moe.cu
    a8.cu
    head_screen.cu
    head_reduced.cu
    mx8ref.cu
    config.h
    dims.h
    profile.h
    vq_gguf.h
    vq_load.h
    hold.h
    weights.h
    expert.h
    convert.h
    kernels.h
    moe_decode.h
    moe_prompt.h
    moe_sparse.h
    moe_sparse.cuh
    moe_mk.h
    vq_moe.h
    a8.h
    head_screen.h
    mx8ref.h
    act.cuh
    forward.h
    sample.h
    sample_dev.h
    engine.h
    ctx_fit.h
    kv_pool.h
    generate.h
)
target_link_libraries(fp4_nano PUBLIC fp4_load fp4_kern_prod fp4_kern_gdp fp4_kern_dsa fp4_json fp4_text CUDA::cudart_static CUDA::cuda_driver)
target_compile_options(fp4_nano PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

add_executable(nano_run run.cpp)
target_link_libraries(nano_run PRIVATE fp4_nano)
