# kern_draft_tests: fp4_kern_draft on the real drafter, lm_head and embedding against tools/ref/drafter_ref.py
# (engine mode) on real target taps (fixture data/draft_cases.bin: python -I -B tools/ref/drafter_ref.py fixture):
# ring cells, h, candidates, selector, drafts; slots batched equal each alone; commit groupings equal; graph = plain
# launches; time per pass against the byte model.
add_executable(kern_draft_tests draft_tests.cu ../fixture.h)
target_link_libraries(kern_draft_tests PRIVATE fp4_kern_draft)
target_compile_options(kern_draft_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(kern_draft_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
# draft_probe: the drafter inside the engine (one-row greedy rounds with the block in every round): drafts kept per
# block and the loop AL of spec 08 4.7, comparable with drafter_ref.py accept. Loads the model: tools\gpu.ps1.
add_executable(draft_probe draft_probe.cpp)
target_link_libraries(draft_probe PRIVATE fp4_engine fp4_json)
target_compile_definitions(draft_probe PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
# think_probe: DFlash 2 drafts while the model thinks (the speed test's "think, then code" prompts, sampled like the
# server): drafts offered / kept and tok/s per phase (gen), or every draft slot tested (all7). Loads the model.
add_executable(think_probe think_probe.cpp)
target_link_libraries(think_probe PRIVATE fp4_engine fp4_text)
# batch_probe: several requests at once through engine::Batch (up to 16): total tok/s, drafts kept, rows per round
# (speed), the round-time table T(slots, rows) of the batch planner (rounds), and decode after a long prompt (long:
# raw/14 of tests/golden); lattice / cutdata: the inputs of tools/treecut (src/engine README "Tree cut after layer 5").
# Loads the model.
add_executable(batch_probe batch_probe.cpp)
target_link_libraries(batch_probe PRIVATE fp4_engine fp4_text fp4_json)
target_compile_definitions(batch_probe PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
# tree_sim: replays think_probe trace files (the drafter's output at every position) under the A13 rule with and
# without a draft tree at the first position; a model of the round time, no GPU.
add_executable(tree_sim tree_sim.cpp)
target_link_libraries(tree_sim PRIVATE fp4_engine)
