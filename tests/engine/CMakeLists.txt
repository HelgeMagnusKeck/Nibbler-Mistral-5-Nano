# engine_mrope_tests: design T3 (docs/design/vision.md 7) - the three-axis positions of src/engine/mrope.cpp against
# tools/ref/mrope_ref.py's reference (mrope_cases.txt), the chunk table, the cache keys. CPU only, no model.
add_executable(engine_mrope_tests mrope_tests.cpp)
target_link_libraries(engine_mrope_tests PRIVATE fp4_engine_mrope)
target_compile_definitions(engine_mrope_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# engine_memplan_tests: the start's memory plan (src/engine/memplan.h) on made-up machines: the auto KV and snapshot
# pools, the pinned-RAM test against the free RAM and the GPU's shared segment, the GPU share advice, the retry rule.
# CPU only, no model.
add_executable(engine_memplan_tests memplan_tests.cpp)
target_link_libraries(engine_memplan_tests PRIVATE fp4_engine_memplan)

# engine_sha256_tests (Linux only): the Linux build's SHA-256 (src/engine/sha256_linux.h) on the standard's example
# messages, every length and split against a plain C++ SHA-256, the speed; with a file name, that file's checksum.
# CPU only, no model.
if(NOT WIN32)
    add_executable(engine_sha256_tests sha256_tests.cpp)
    target_link_libraries(engine_sha256_tests PRIVATE fp4_engine_sha256)
endif()

# engine_routes_tests: the model view's host parts (src/engine/route_rows.h, src/server/routes.h): which window row's
# experts belong to which token, and the route log's since rules, ring and seqlocks. CPU only, no model.
add_executable(engine_routes_tests routes_tests.cpp)

# engine_media_tests: a GPU smoke test of the image path of the Core (design W4): the test form's bit identity, a real
# grid read in pieces, chunks and windows to the same state, the refusals. Loads the model: run through tools\gpu.ps1
# with --model-dir and --w4-file.
find_package(CUDAToolkit REQUIRED)
add_executable(engine_media_tests media_tests.cpp)
target_link_libraries(engine_media_tests PRIVATE fp4_engine CUDA::cudart)

# engine_vision_probe: a measurement, not a test - the engine's sensitivity on a vision fixture (tests/forward/fixtures)
# to its KV cell format and to one-step moves of the image rows (KL per region and cell). Loads the model.
add_executable(engine_vision_probe vision_probe.cpp)
target_link_libraries(engine_vision_probe PRIVATE fp4_engine fp4_json CUDA::cudart)
target_compile_definitions(engine_vision_probe PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# engine_wide_tests: wide copy rounds (src/engine/README "Wide copy rounds") - on a Core with 128-row rounds, every
# request's tokens and the slot's state equal those of the same request in rounds of at most 32 rows, greedy and
# sampled, through Generator::round and engine::Batch. Loads the model: run through tools\gpu.ps1.
add_executable(engine_wide_tests wide_tests.cpp ../forward/common.h)
target_link_libraries(engine_wide_tests PRIVATE fp4_engine fp4_json fp4_text)
target_compile_definitions(engine_wide_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# engine_salt_tests: RequestSpec::cache_salt through fp4::Engine - different salts never share cached cells
# (Finish::cached_tokens 0), the same salt and unsalted repeats do, greedy replies equal cold and cached; and
# RequestSpec::cache_prompt false reads cold and keeps nothing. Loads the model: run through tools\gpu.ps1.
add_executable(engine_salt_tests salt_tests.cpp)
target_link_libraries(engine_salt_tests PRIVATE fp4_engine fp4_text)

# engine_hostcache_tests: the conversation cache's host tier (src/engine/README "Host tier"): copy rates (no model);
# a conversation resumed from pinned Windows RAM gives the same tokens and state as one resumed from the GPU pool;
# time to first token and the decode speed of another request while a restore runs. Loads the model (except copy).
add_executable(engine_hostcache_tests hostcache_tests.cpp ../forward/common.h)
target_link_libraries(engine_hostcache_tests PRIVATE fp4_engine fp4_json fp4_text CUDA::cudart)
target_compile_definitions(engine_hostcache_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
