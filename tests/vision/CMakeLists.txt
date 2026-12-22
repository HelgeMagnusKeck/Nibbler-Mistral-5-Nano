# Vision tower tests: vision_kernels (each own kernel against float64, random data), vision_tower (GPU tower against
# the numpy golden file of tools/vision/vision_ref.py) and vision_bench (ms per image and device memory). All open a
# CUDA context: run them through tools\gpu.ps1.
add_executable(vision_kernels kernels_test.cpp)
target_link_libraries(vision_kernels PRIVATE fp4_vision)

add_executable(vision_tower tower_test.cpp golden.h)
target_link_libraries(vision_tower PRIVATE fp4_vision)
target_compile_definitions(vision_tower PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

add_executable(mistral_vision_tower mistral_tower_test.cpp golden.h)
target_link_libraries(mistral_vision_tower PRIVATE fp4_mistral_vision fp4_media)
target_compile_definitions(mistral_vision_tower PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

add_executable(vision_bench bench.cpp)
target_link_libraries(vision_bench PRIVATE fp4_vision)
