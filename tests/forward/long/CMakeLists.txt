# prompt_long_tests: prompt tok/s of the chunk path at long contexts (4K .. 128K tokens), for the QSA prompt work (M7).
# Not in components.cmake yet: build.cmd <name> all+tests/forward/long, or list it with src/engine and its parts.
add_executable(prompt_long_tests prompt_long.cpp ../common.h)
target_link_libraries(prompt_long_tests PRIVATE fp4_engine fp4_json fp4_text)
target_compile_definitions(prompt_long_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
