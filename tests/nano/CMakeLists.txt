# Nano engine tests. The full model loads 59 GB from D: (tools\gpu.ps1 -TimeoutSec 180); --blocks runs a slice.
#   nano_load_check   the load against the files (expert products, fused products, embedding), memory and load time
#   nano_golden       the forward pass block by block against tools/nano/ref's dumps; --timed: decode step times;
#                     --mtp N (--head 1 on a slice): MTP rounds give the tokens of plain decoding, per-round times
#   nano_engine_test  fp4::Engine (src/nano/engine.h, 3 slots) on a truncated model, with a test Sink; --mtp N: the
#                     same tokens as an engine without MTP, also with oracle drafts kept in part
#   nano_long         long contexts (kern/dsa): a 6,000-token prompt on a slice with a DSA layer, prompt path against
#                     decode steps bit for bit; --mtp N: drafts after the long prompt keep the plain tokens;
#                     --engines E: E engines one after the other in one process give the same bits
#   nano_cache_test   the conversation cache: continued, diverging, repeated and salted prompts give the tokens of a
#                     fresh read and report the cached tokens; snapshots at the last chunk and every snap_stride
#   nano_slots        decode steps of several slots at once on the whole model (same / different prompts), the decode
#                     experts grouped and per pair alternating in one process: step times, the same tokens and bits
#   nano_copy_test    copy drafts on the whole model: a rewrite request (a source file, one name renamed) with and without
#                     the option, greedy and sampled: the same tokens; both speeds
#   nano_kl           KL divergence of a configuration against a reference dump (tests/nano/kl.cpp)
#   nano_w2_sparse    moe_sparse's decode w2 kernel forms on synthetic experts or replayed real steps (no model): the
#                     same bits, their speed
#   nano_vision_splice projected image rows copied into all three residual streams during prefill (no model)
#   nano_hess         trunk4 calibration statistics: input Hessians of the block linears over a token-id corpus
#                     (tools/w4cal/nano_corpus.py -> nano_hess -> tools/w4cal/nano_w4cal.py)
find_package(CUDAToolkit REQUIRED)
add_executable(nano_load_check load_check.cpp)
target_link_libraries(nano_load_check PRIVATE fp4_nano)

add_executable(nano_golden golden.cpp)
target_link_libraries(nano_golden PRIVATE fp4_nano)

add_executable(nano_engine_test engine_test.cpp)
target_link_libraries(nano_engine_test PRIVATE fp4_nano)

add_executable(nano_long long_check.cpp)
target_link_libraries(nano_long PRIVATE fp4_nano fp4_text)

add_executable(nano_cache_test cache_test.cpp)
target_link_libraries(nano_cache_test PRIVATE fp4_nano)

# nano_slot_pick_test: the slot choice (src/nano/slot_pick.h) on the CPU, no GPU
add_executable(nano_slot_pick_test slot_pick_test.cpp)

add_executable(nano_slots slots.cpp)
target_link_libraries(nano_slots PRIVATE fp4_nano fp4_text)

add_executable(nano_copy_test copy_test.cpp)
target_link_libraries(nano_copy_test PRIVATE fp4_nano fp4_text)

add_executable(nano_hess hess.cpp hess.cu hess.h)
target_link_libraries(nano_hess PRIVATE fp4_nano)

# nano_kl: KL divergence and top-1 agreement of a configuration against a reference dump (prose, code, thinking)
add_executable(nano_kl kl.cpp)
target_link_libraries(nano_kl PRIVATE fp4_nano fp4_text)

# nano_rows: the parts of a decode step by row count (Forward::profile), the server's options
add_executable(nano_rows rows.cpp)
target_link_libraries(nano_rows PRIVATE fp4_nano fp4_text)

# nano_w2_sparse: moe_sparse's decode w2 forms on synthetic experts (no model): the same bits, their speed by rows
add_executable(nano_w2_sparse w2_sparse.cpp)
target_link_libraries(nano_w2_sparse PRIVATE fp4_nano)

add_executable(nano_vision_splice vision_splice.cpp)
target_link_libraries(nano_vision_splice PRIVATE fp4_nano)
