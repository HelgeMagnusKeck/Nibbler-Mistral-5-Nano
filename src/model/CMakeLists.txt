# The model description: config.json values, the safetensors tensor index, the layer plan, the matrix description.
# Standard library, Win32 and fp4_json only (src/gpu/result.h is header-only).
add_library(fp4_model STATIC
    config.cpp
    safetensors.cpp
    model.h
)
target_link_libraries(fp4_model PUBLIC fp4_json)
