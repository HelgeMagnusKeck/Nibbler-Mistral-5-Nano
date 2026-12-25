# chat_tests: the Mistral v15 encoder and the reply parser against the worked examples of docs/nano/11-chat.md, the
# generated cases (cases.json, written by gen_cases.py from tools/nano/chat_ref.py), hand-written rules, hostile output
# and speed.
add_executable(chat_tests
    chat_tests.cpp
    golden.cpp
    encoder_tests.cpp
    cases.cpp
    mend_tests.cpp
    parser_tests.cpp
    speed.cpp
    check.h
)
target_link_libraries(chat_tests PRIVATE fp4_chat)
target_compile_definitions(chat_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
