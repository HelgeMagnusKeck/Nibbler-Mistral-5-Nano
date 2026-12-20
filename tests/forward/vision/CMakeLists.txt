# vision_tests: the engine's image path (docs/design/vision.md section 7) - T2 injection identity (a text read through a
# test-form media span gives the plain read's bits), T5 the reference fixtures of tools/ref/vision_fixtures.py (score
# mode with forced routing, decode windows after the image), T6 the conversation cache with images.
# A component of its own, so forward_tests builds while the media API is missing. Not in components.cmake yet:
#   build.cmd <name> src/json+src/text+src/chat+src/gpu+src/model+src/load+src/kern/gdn+src/kern/qsa+src/kern/prod+src/kern/moe+src/kern/head+src/kern/hc+src/kern/ple+src/kern/draft+src/engine+tests/forward/vision
# Loads the model: run through tools\gpu.ps1.
add_executable(vision_tests vision_tests.cpp ../common.h)
target_link_libraries(vision_tests PRIVATE fp4_engine fp4_json fp4_text CUDA::cudart_static)
target_compile_definitions(vision_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
