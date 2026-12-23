# server_tests: the HTTP server with the FakeEngine in Mistral 5 Nano's tokens, driven over real sockets (own client
# and curl.exe; Linux: curl) with Basalt's captured requests (tests/golden/basalt/agent, chat, raw; their answers
# rewritten into Mistral replies) and hand-made ones; text only: pictures and video refused (vision_tests.cpp).
# tool_rules_tests.cpp: how many calls a reply may have (parallel_tool_calls, required, named) and unknown tools.
# fetch_guard_tests.cpp: the addresses picture URLs may lead to, the same file in Nibbler (the fetcher on both systems).
# fetch_tests.cpp (the Qwen server's URL fetcher and tool-result rewrite, no longer built into fp4_server) is kept and
# not built.
add_executable(server_tests
    server_tests.cpp
    golden.cpp
    sections.cpp
    dialect_tests.cpp
    agents_tests.cpp
    dashboard_tests.cpp
    vision_tests.cpp
    tool_rules_tests.cpp
    fetch_guard_tests.cpp
    routes_view_tests.cpp
    client.cpp
    client.h
    check.h
)
if(WIN32)
target_link_libraries(server_tests PRIVATE fp4_server ws2_32)
else()
    target_link_libraries(server_tests PRIVATE fp4_server)
endif()
target_compile_definitions(server_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
