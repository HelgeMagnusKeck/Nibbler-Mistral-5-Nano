# text_tests: the tekken tokenizer against docs/nano/10-tokenizer.md's test strings (tools/nano/tekken_tests.json) and
# the reference's golden file (golden.bin, written by make_golden.py with tools/nano/tekken_ref.py), round trips, the
# UTF-8 stream, random bytes, hostile input and speed.
add_executable(text_tests
    text_tests.cpp
    tekken_goldens.cpp
    reference_goldens.cpp
    properties.cpp
    speed.cpp
    check.h
    mini_json.h
)
target_link_libraries(text_tests PRIVATE fp4_text)
target_compile_definitions(text_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
