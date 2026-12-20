# forward_tests: the M1 and M2 closing tests of the whole forward pass - ref_match against tools/ref/forward_ref.py's
# fixtures (forced and free routing), golden_safe on tests/golden/basalt, the free greedy run through fp4::Engine, the
# window identity of the decode round and drafted == undrafted output (window_tests.cpp), the prompt path's identity
# and speed (prompt_tests.cpp), the M6 tests of the conversation cache and parallel requests (m6_tests.cpp), the
# engine's own ends of the thinking (think_tests.cpp, M8).
# Loads the model: run through tools\gpu.ps1. Fixtures: tools/ref/forward_ref.py fixtures, tools/forward/routes_fixture.py.
add_executable(forward_tests forward_tests.cpp window_tests.cpp prompt_tests.cpp m6_tests.cpp think_tests.cpp common.h)
target_link_libraries(forward_tests PRIVATE fp4_engine fp4_json fp4_text)
target_compile_definitions(forward_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# tree_tests: the draft tree (src/engine/README "Draft tree") - output with leaves in every drafted round equals
# undrafted output, single and parallel, and the state after a request equals the drafted run without leaves.
add_executable(tree_tests tree_tests.cpp common.h)
target_link_libraries(tree_tests PRIVATE fp4_engine fp4_json fp4_text)
target_compile_definitions(tree_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# spec_tests: speculative sampling (design A14 "rs", src/engine/README "Speculative sampling") - the accept rule's
# token frequencies against the target's distribution on synthetic rows (stat, no model), the drafter's draws against
# its q (draw), the option through Batch with the cache (engine).
add_executable(spec_tests spec_tests.cpp common.h)
target_link_libraries(spec_tests PRIVATE fp4_engine fp4_json fp4_text)
target_compile_definitions(spec_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
