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
#   nano_pool_test    levers 20 / 33, the caches as one pool shared by all slots (--kv-pool) on blocks 0-3 and the head:
#                     the tokens and logprob bits of the engine without it; in a small pool idle conversations give their
#                     memory back, one request takes more than a fixed split's share, a prompt that does not fit waits,
#                     a writer the full pool leaves no room ends with length
#   nano_ahead_test   lever 53, the read ahead: the replies it reads and their form (CPU), then a dropping client's next
#                     turns from it, stopped by a request and gone on with: the bits of a cold read, the counters
#   nano_diskcache_test lever 65, conversations kept across a restart: an engine closes, the next one goes on from its
#                     files with the tokens, logprob bits, drafts and cached counts of one that never closed; damaged and
#                     foreign files, the size limit, private files
#   nano_ctx_fit_test the start's context fit (src/nano/ctx_fit.h) with made-up figures: free memory on Windows / WSL
#                     and on unified memory (DGX Spark), pinned memory, the context chosen with and without --ctx-strict
#   nano_row_price_test a verify row's price for mtp_auto (src/nano/row_price.h, lever 86) from made-up rounds (no GPU)
#   nano_spec_test    sampled drafts (mtp_sample, lever 18): the texts' distribution against the exact one on a made-up
#                     model (chi-square, no GPU); --engine 1: engines with the option off and on against each other
#   nano_snap_test    Forward::run_snap (snapshots inside a chunk) and copy_rows / copy_snap on blocks 0-3 and the head:
#                     the bytes of a snapshot() between two runs, the logits and drafts of a plain run after a restore
#                     and after a copy into another slot
#   nano_pack_test    lever 78: several slots' prompt pieces in one chunk (Forward::run_packed) against each read alone:
#                     logits, snapshots, kept ends, drafts and the decode steps after it bit for bit (--blocks 40: whole model)
#   nano_slots        decode steps of several slots at once on the whole model (same / different prompts), the decode
#                     experts grouped and per pair alternating in one process: step times, the same tokens and bits
#   nano_copy_test    copy drafts on the whole model: a rewrite request (a source file, one name renamed) with and without
#                     the option, greedy and sampled: the same tokens; both speeds
#   nano_screen_test  the head screen: its rescoring against the full K8 product on a synthetic head (no model), then
#                     the whole model with mtp 2 and copy drafts, screened requests (alone, five at once) against the
#                     full head's tokens, greedy and min-p
#   nano_setup_test   the per-request setup on the CPU (lever 88): a slot's copy index kept from request to request
#                     (copy_index.h start) against one built anew and the index before lever 88, shared_prefix; the
#                     pieces' times at 2K-128K prompt tokens, cold and a next turn, before and after (no GPU)
#   nano_views_test   the copy views on the CPU (levers 83-85, src/nano/copy_views.h): text forms, pieces, the views'
#                     lookup; written answers replayed against the lookup with and without them; their making's time
#   nano_corpus_test  the copy corpus on the CPU (lever 75, src/nano/copy_corpus.h): pieces, halves, the minimum match,
#                     pick_copy with it; a retry, a file written again and a control replayed; lookup and add times
#   nano_kl           KL divergence of a configuration against a reference dump (tests/nano/kl.cpp)
#   nano_argmax_p_test  k::argmax_p (the MTP drafts' probability, lever 56) against k::argmax and a host softmax
#   nano_w2_sparse    moe_sparse's decode w2 kernel forms on synthetic experts or replayed real steps (no model): the
#                     same bits, their speed
#   nano_fuse_test    the decode step's fused small kernels (route_group, moe_combine_parts, the stream reads and writes
#                     as clusters) against the launches they replace (no model): the same bits, their speed
#   nano_w1_a4        prompt_moe4's A4 w1 kernel forms (moe_sparse) on synthetic experts and one chunk's routing (no
#                     model): the same A4 rows of h, their speed
#   nano_s2_test      option expert_s2 (lever 61, 2-bit expert scales) on synthetic experts (no model): the load's
#                     conversion against today's (codes, scale2, every block scale) and the decode kernels on the 2-bit
#                     form against today's form (grouped w1, sparse w2 forms 0 and 1): the same bits, their speed
#   nano_think        lever 87: the [THINK] row after a read, prompt form against decode form (second tokens, costs)
#   nano_hess         trunk4 calibration statistics: input Hessians of the block linears over a token-id corpus
#                     (tools/w4cal/nano_corpus.py -> nano_hess -> tools/w4cal/nano_w4cal.py)
#   nano_host_experts lever 58: the routed-expert kernels with codes in pinned mapped host memory against the share
#                     (synthetic experts, no model): the same bits; decode layers and prompt chunks timed
#   nano_expert_use   lever 58's usage record: which experts the App's prompts choose (tools/nano/expert_rank.py), and
#                     lever 60's trace of every row's choices (tools/nano/expert_cache_sim.py)
#   nano_expert_cache_test  lever 60: the expert cache's look and copy (synthetic experts, no model) checked after every
#                     look; what they cost
#   nano_graph_update_test  cudaGraphExecUpdate with changing cluster sizes, under forward.cpp's rule (no model);
#                     --plain: what this driver does without it
find_package(CUDAToolkit REQUIRED)
add_executable(nano_graph_update_test graph_update_tests.cu)
target_link_libraries(nano_graph_update_test PRIVATE fp4_nano)
add_executable(nano_load_check load_check.cpp)
target_link_libraries(nano_load_check PRIVATE fp4_nano)

add_executable(nano_golden golden.cpp)
target_link_libraries(nano_golden PRIVATE fp4_nano)

add_executable(nano_engine_test engine_test.cpp)
target_link_libraries(nano_engine_test PRIVATE fp4_nano)

add_executable(nano_spec_test spec_test.cpp)
target_link_libraries(nano_spec_test PRIVATE fp4_nano)

add_executable(nano_argmax_p_test argmax_p_test.cpp)
target_link_libraries(nano_argmax_p_test PRIVATE fp4_nano)

add_executable(nano_long long_check.cpp)
target_link_libraries(nano_long PRIVATE fp4_nano fp4_text)

add_executable(nano_cache_test cache_test.cpp)
target_link_libraries(nano_cache_test PRIVATE fp4_nano)

# nano_ahead_test: lever 53, the read ahead (read_ahead.h on the CPU, then engines on a truncated model)
add_executable(nano_ahead_test ahead_test.cpp)
target_link_libraries(nano_ahead_test PRIVATE fp4_nano fp4_text)

# nano_diskcache_test: lever 65, the disk store through restarts of the engine on a truncated model
add_executable(nano_diskcache_test diskcache_test.cpp)
target_link_libraries(nano_diskcache_test PRIVATE fp4_nano fp4_text)

add_executable(nano_snap_test snap_test.cpp)
target_link_libraries(nano_snap_test PRIVATE fp4_nano)

add_executable(nano_pool_test pool_test.cpp)
target_link_libraries(nano_pool_test PRIVATE fp4_nano)

# nano_pack_test: lever 78, Forward::run_packed (several slots' prompt pieces in one chunk) against run_snap of each alone
add_executable(nano_pack_test pack_test.cpp)
target_link_libraries(nano_pack_test PRIVATE fp4_nano)

# nano_expert_cache_test: lever 60's expert cache (src/nano/expert_cache.h) on made-up experts, no model
add_executable(nano_expert_cache_test expert_cache_test.cpp)
target_link_libraries(nano_expert_cache_test PRIVATE fp4_nano)

# nano_slot_pick_test: the slot choice (src/nano/slot_pick.h) on the CPU, no GPU
add_executable(nano_slot_pick_test slot_pick_test.cpp)

# nano_shelf_test: which conversation and slot a request gets and which snapshot goes (src/nano/shelf.h, lever 31) on
# the CPU, no GPU
add_executable(nano_shelf_test shelf_test.cpp)

# nano_setup_test: the per-request setup on the CPU (lever 88): the copy index kept between requests against one built
# anew, shared_prefix; each piece's time at 2K-128K prompt tokens, before and after. No GPU (the tokenizer only)
add_executable(nano_setup_test setup_test.cpp)
target_link_libraries(nano_setup_test PRIVATE fp4_text)

# nano_views_test: the copy views (levers 83-85) on the CPU, no GPU (the tokenizer only)
add_executable(nano_views_test views_test.cpp)
target_link_libraries(nano_views_test PRIVATE fp4_text)

# nano_ctx_fit_test: the context fit (src/nano/ctx_fit.h: free memory, unified or not, --ctx-strict) on the CPU, no GPU
add_executable(nano_ctx_fit_test ctx_fit_test.cpp)

# nano_row_price_test: a verify row's price for mtp_auto (src/nano/row_price.h, lever 86) on the CPU, no GPU
add_executable(nano_row_price_test row_price_test.cpp)

add_executable(nano_slots slots.cpp)
target_link_libraries(nano_slots PRIVATE fp4_nano fp4_text)

add_executable(nano_copy_test copy_test.cpp)
target_link_libraries(nano_copy_test PRIVATE fp4_nano fp4_text)

add_executable(nano_screen_test screen_test.cpp)
target_link_libraries(nano_screen_test PRIVATE fp4_nano fp4_text)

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

# nano_fuse_test: route_group and moe_combine_parts against the kernels they replace (no model): the same bits, speed
add_executable(nano_fuse_test fuse_test.cpp)
target_link_libraries(nano_fuse_test PRIVATE fp4_nano)
# nano_w1_a4: prompt_moe4's A4 w1 with moe_sparse on synthetic experts (no model): every form the same hq bytes, their speed
add_executable(nano_w1_a4 w1_a4.cpp)
target_link_libraries(nano_w1_a4 PRIVATE fp4_nano)

# nano_s2_test: expert_s2's load conversion and decode kernels against today's form (no model): the same bits, speed
add_executable(nano_s2_test s2_test.cpp)
target_link_libraries(nano_s2_test PRIVATE fp4_nano)

# nano_beside: lever 72 (a writers' decode step beside a long prompt chunk: streams of two priorities, or SMs apart);
# --lab 1: two Forward passes on one set of weights, the chunk and the steps alone and at once (the whole model)
add_executable(nano_beside beside.cpp)
target_link_libraries(nano_beside PRIVATE fp4_nano fp4_text)

# nano_think: lever 87 measured (the [THINK] row after a read in the prompt form against the decode form: second
# tokens that differ, what each form costs or saves), the App's fastest options
add_executable(nano_think think.cpp)
target_link_libraries(nano_think PRIVATE fp4_nano fp4_text)

# nano_corpus_test: the copy corpus shared across requests (lever 75, src/nano/copy_corpus.h) on the CPU, no GPU (the
# tokenizer only): pieces, halves, pick_copy with it, replays of a retry, a file written again and a control; timings
add_executable(nano_corpus_test corpus_test.cpp)
target_link_libraries(nano_corpus_test PRIVATE fp4_text)
# nano_host_experts: lever 58, the routed-expert kernels with the codes in pinned mapped host memory against the GPU
# share (synthetic experts, no model): the same bits, time per decode layer and prompt chunk
add_executable(nano_host_experts host_experts.cpp)
target_link_libraries(nano_host_experts PRIVATE fp4_nano)
# nano_expert_use: lever 58's usage record (the router's choices per MoE layer and expert, prompt and written rows, per
# group of prompts) for tools/nano/expert_rank.py
add_executable(nano_expert_use expert_use.cpp)
target_link_libraries(nano_expert_use PRIVATE fp4_nano fp4_text)
