# 00 - Index of the specification set, and what is still missing

Written 2026-12-08 by the completeness critic, after reading files 01 to 15 of this folder (09 was not there). It
says what each file settles, which names mean what, how one token flows through the model with the section to read
for each step, which statements of two files could not both be true and how each was resolved, and what an
implementer still cannot build from these files. Nothing was run on the GPU. Where a contradiction was decided, the
source was opened and read (never run); the line that was wrong was corrected in its file and marked "added by the
critic". Scratch scripts: `<ref>/scratch/00-critic/`.

How to use the set. Files 01 to 08 are specifications: formulas, tensor names, shapes, test vectors. Each has the
same sections (1 what it does, 2 config, 3 tensors, 4 math, 5 decode form, 6 window form, 7 cost, 8 differences in
the other engines, 9 open questions, then its fact checks). Files 10 to 13 and 15 are research notes: findings with
sources, ideas with the experiment that decides each, open questions. File 14 is the list of what the clients need
from the HTTP API. If a spec and a research note disagree about the model, the spec is right; if they disagree
about what Basalt does on this machine, 11 and 12 are right (they read the pack and the log).

## 1. What each file settles

**01-forward.md** - The path from token ids to logits at the top level: embedding row, positions and the rotary
table, the four residual streams (8192 = 4 x 2048 values), the hyper-connection read (per-stream norm, down
projection, gate, mean over streams, inject weights) and write, the order inside a layer (layer 1: n-gram term;
attention read; token mixer; write; MLP read; MoE; write), the final mixer and the head call. It names what crosses
the border to files 02 to 07, gives test vectors and an end-to-end numpy run compared with Basalt, and lists what
each engine rounds. State of its own: only the token count `n_past`.

**02-gated-deltanet.md** - The token mixer of the 30 layers with `l % 4 != 3`: projections, the causal 4-tap
convolution, the gates, the delta-rule update of a state of 32 x 128 x 128 FP32 values per layer, the closing norm
and output projection. It gives the chunk form (many tokens, one triangular solve), the window form (state as old
state plus low-rank terms) and what a commit of the first n rows must do. State: the FP32 matrix and the last three
convolution inputs per layer.

**03-attention-qsa.md** - The token mixer of the 10 layers with `l % 4 == 3`: query, gate, key and value
projections, norms, rotation, the indexer (4 index-query heads, one pooled key per group of 4 tokens, the best 512
groups plus the unfinished tail), attention over the selected cells, the output gate. Selection starts at 2,052
tokens of context. State: K and V per token, one group key per 4 tokens, the raw keys of the open group, counts.

**04-moe.md** - The MLP block of all 40 layers: router, softmax over 256, the best 8 renormalised, routed experts
(gate, up, down, 512 wide), the shared expert and its scalar gate; where the 4-bit weights and the 4-bit
activations enter, the two activation scales per layer (`s_x`, `s_h`), tie rule, check values. No state.

**05-nvfp4.md** - The number formats and their exact decode: E2M1 codes (two per byte, low nibble first), E4M3
block scales per 16 inputs, the FP32 scale per matrix, the activation quantiser behind `input_scale`, the three
product forms (W4A4, W4A8, W4A16), the FP8 n-gram table with its one scale, tested decoders and test vectors.

**06-ple-ngram.md** - The n-gram embedding added in layer 1: the three hash multipliers, 16 table rows per token
from the current and the two previous ids, the cut at token 248044, the projections, grouped norms, the gate, the
dilated convolution (taps at t, t-3, t-6, t-9), the shard layout of the 19.1 GiB table and where it could live.
State: the two previous ids and nine rows of convolution history.

**07-output-head.md** - The final mixer and `lm_head` (248,320 x 2048, not tied to the embedding), the sampler in
the reference order (repetition penalty, temperature, top-k, top-p, min-p) with its defaults, the stop tokens,
acceptance in a window, an analysis of an exact two-step head, and the MTP module that the checkpoint also holds
(one extra layer that drafts; not used by default).

**08-dflash2.md** - The DFlash 2 drafter: how a committed token becomes K and V in the drafter's ring (taps of five
target layers, one projection, one norm), the block pass of 8 rows through 5 layers, candidates from the target's
head, the selector, the walk that gives 7 draft tokens, the verification loop, the rules when sampling, state,
costs, test vectors.

**09** - Not in this folder. `tools/ref/tokenizer_ref.py` names it `docs/spec/09-tokenizer-chat.md` (tokenizer and
chat format, written by another team). Its content exists as code: `src/text` (tokenizer, with `README.md`),
`src/chat` (prompt building), `tools/ref/tokenizer_ref.py` (independent Python tokenizer). The prompt rules are also
in 14, section 2.9.

**10-gpu-instructions.md** - What the Blackwell GPU offers for 4-bit and 8-bit data under `sm_121a`: the
block-scaled FP4 tensor-core product, its operand layout as the manual gives it, how the checkpoint's bytes map
onto it (498 blocks have a scale it cannot take as stored; an exact rewrite exists), mixed widths, loads, compiler
facts, lab hypotheses H1 to H8. Research notes; nothing was run.

**11-basalt-decode.md** - How Basalt 0.7.1 writes tokens on this machine: the formats of the pack it loads, one
round step by step (window graph, acceptance, drafter, commit), where drafts come from and how the window is sized,
sampling, several requests, speeds from its documents and from its log here (a round is 22 to 36 ms), a byte
budget of a round, ideas I1 to I11.

**12-basalt-prefill-cache.md** - How Basalt reads prompts and keeps conversations: chunks, the chunk form of the
recurrence, attention for many queries, quantized products, the n-gram table on the SSD, the conversation cache
and its saved states (63.1 MiB each), K/V formats and bytes per token, the memory plan, several requests, loading.

**13-other-engines.md** - What Strata and llama.cpp do differently (window graphs, formats, drafting, rejected
drafts, lookup drafts, shortcuts), our model in bytes, measurements on our model from other sources, 13 ranked
ideas with their experiments.

**14-api-compat.md** - The HTTP API the clients need: routes, request fields, the stream event by event, tool
calls, `reasoning_effort`, the exact prompt (segment by segment), errors, status and monitor routes, what the
speed test reads.

**15-platform.md** - Windows on Arm, WDDM and CUDA 13.5 on this machine: memory kinds and their read speeds, the
32 GiB share and lent memory, large pages, file loading, CUDA graphs, waiting, the two kinds of CPU cores, power
and the standby crash, a start-up checklist.

**tensors-main.patterns.txt, tensors-main.tsv, tensors-drafter.patterns.txt, tensors-drafter.tsv** - Every tensor
of both files from the headers: one line per kind, and all of them with file and offset.

## 2. Glossary

Names used in more than one file, one line each. The file that defines the name is in brackets.

| Name | Meaning |
| --- | --- |
| stream | one of the 4 parallel residual vectors of 2048 values; a token's residual `R` is 4 streams, 8192 values, flat index `c * 2048 + d` (01) |
| hyper-connection | the module that reads the 4 streams into one 2048-wide block input and tells how the block's output is written back; two per layer (`attn_hyper_connection`, `mlp_hyper_connection`) plus the final `hyper_connection_mixer` (01) |
| read, `mixed`, `xn` | read = norm per stream (`xn`), down projection to 256, gate, mean over streams; `mixed` is its 2048-wide result (01 4.4) |
| write, inject weights `w` | `R[c] += w[c] * y`, with 4 weights per token that the read computed (01 4.5) |
| token mixer | the first block of a layer: `linear_attn` or `self_attn` (01 4.3) |
| GDN, `linear_attn` | Gated DeltaNet, the recurrent token mixer of 30 layers (02) |
| QSA, `self_attn`, full attention | the attention of 10 layers with its indexer (03) |
| indexer | the part of QSA that scores pooled keys and selects which cells a query attends to (03 4.6-4.9) |
| cell | K and V of one token in one attention layer (03, 12) |
| group (03), block (11, 12, 13) | 4 consecutive tokens that share one pooled index key. Not the drafter's block |
| tail | the cells of the unfinished last group; always selected (03 4.9) |
| PLE, n-gram embedding, n-gram table | the hashed table lookup added to `R` in layer 1 (06); the table is 160,003,584 rows x 128 FP8 values in 128 shards |
| MoE, router, routed expert, shared expert | the MLP block: 8 of 256 routed experts per token plus one shared expert (04) |
| NVFP4 | the routed experts' weight format: E2M1 codes, one E4M3 scale per 16 inputs, one FP32 scale per matrix (05) |
| E2M1 | 4-bit float: sign and magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 (05 4.1) |
| E4M3, UE4M3, FP8 | 8-bit float; as block scale it is never negative; also the n-gram table's format (05 4.1) |
| `weight_scale`, `weight_scale_2` | per-block E4M3 scales, and the FP32 scale per matrix; for the n-gram table `weight_scale` is one number, 0.005126953125 (05) |
| `input_scale`, `s_x[L]`, `s_h[L]` | the stored activation scales: one for the expert input, one for the input of the down projection, per layer (04 3.4, 05 4.4) |
| `Qx`, `Qh`, W4A4, W4A8, W4A16 | the 4-bit activation quantisers; weights 4-bit with activations of 4, 8 or 16 bits (04 4.4, 05 4.5) |
| head, `lm_head` | the output matrix 248,320 x 2048 (07) |
| MTP | the extra one-layer drafter stored in the checkpoint under `mtp.*`; unused by default (07 4.3) |
| DFlash 2, drafter | the separate 5-layer model that proposes 7 tokens per pass (08) |
| target | the main model, seen from the drafter (08) |
| tap | the vector the drafter takes from the target for one token and one of five layers: `mixed` of the attention read of layers 20, 24, 28, 32, 36 (08 4.2) |
| anchor | the last accepted token, row 0 of the drafter's block and of the verification window (08 4.7) |
| block (08) | the drafter's 8 rows: anchor plus 7 mask rows. Not the indexer's block |
| mask token | id 248077, the input of the 7 draft rows (08 3.3) |
| selector, walk | the scoring of 16 candidates per row against the previous pick, and the greedy pass that picks one per row (08 4.5, 4.6) |
| window | one pass of the main model over W rows: the anchor plus W - 1 drafts (01 to 08, section 6 each; 11) |
| row | one token position of a window |
| round | one window plus the drafter pass and the commit that follow (11) |
| kept rows `k` (`n` in 02) | how many leading rows of a window become part of the sequence; `k = m + 1` for m accepted drafts (08 6.4) |
| commit | making the state changes of the kept rows permanent; everything from rejected rows is dropped |
| decode form, window form | section 5 and section 6 of files 01 to 08: one new token, and W rows in one pass |
| chunk | a piece of a prompt read in one pass (12); also 16 tokens of the chunked recurrence (02 4.4) |
| `n_past`, position `p` | tokens already processed; positions are 0-based, `pos = n_past + t` (01 4.2) |
| eos set | 248046 (`<\|im_end\|>`) and 248044 (`<\|endoftext\|>`); only 248044 cuts the n-gram context (06, 07) |
| running state | everything of a sequence that cannot be rebuilt from K/V: GDN states and histories, n-gram history, open groups (12 2.7; section 4 below) |
| checkpoint | (a) the model files; (b) in 12 and 13 also a saved running state of a conversation. This index says "saved state" for (b) |
| pack | Basalt's own model file; "published pack" is the one Basalt distributes, "this machine's pack" was converted from our checkpoint and differs (11 2.1) |
| root | Basalt's saved state at the end of the system prompt (12 2.7) |
| slot | one conversation the server keeps (11, 12, 14) |
| segment, scaffolding, data | pieces of the prompt that are tokenized on their own; control tokens are recognised only in scaffolding (14 2.9) |
| effort | `reasoning_effort`: off, low, high, xhigh; it changes the first system turn and the end of the prompt (14 2.8) |
| GPU share, carve-out | the 32 GiB of memory the GPU owns; CUDA reports 106.8 GiB including memory Windows lends (15 2.2) |
| KLD, top-1 | mean KL divergence of the next-token distribution against a reference, and how often both pick the same token (11 2.10) |

**The same letter, different meanings.** Every file defines its letters in its section 2 or 4; they are not global.

| Letter | Meanings |
| --- | --- |
| H | 8192, the streams' width (01); 2048, hidden size (04, 07); 16 query heads (03) |
| C | 4 streams (01); 8192 convolution channels (02); 16 candidates (08) |
| D | 128, head width (02, 08); 256, head width (03); 8192 (07) |
| R | the residual streams (01); the routed sum (04); 4 tokens per group (03); rank 256 (07, 08) |
| N | 2048 (01, 08); number of rows (04); the normalised gated value (06) |
| S | the recurrent state (02); 512, shared expert width (04); 4 streams (07); the selected set (03) |
| K | 8 experts per token (04); the key vector (06); the key cache (03, 08) |
| W | window rows (section 6 everywhere); also weight matrices (`W_down`, `Wqkv`, ...) |
| T | tokens in a pass (01 to 07); the list of tap layers [19, 23, 27, 31, 35] (08) |
| k | kept rows (01, 03, 06, 08); tap index 0..4 (08 4.2); block exponent of the quantiser (04 4.4) |

## 3. One token through the model

Token `id` at 0-based position `p`. Shapes in brackets. Read the named section for the formulas.

| # | Step | Result | Read |
| --- | --- | --- | --- |
| 0 | Text to ids: render the request, tokenize segment by segment | `id` | 14 2.8, 2.9; `src/text/README.md`; `tools/ref/tokenizer_ref.py` |
| 1 | Embedding row | `e` [2048] | 01 4.2 step 1 |
| 2 | Rotary cos and sin for `p` (used only in step 6c) | [64] each | 01 4.2 step 3; 03 4.2 |
| 3 | Four copies | `R` [4][2048] | 01 4.2 step 4 |
| 4 | Layers l = 0..39, steps 5 to 9 | | 01 4.3 |
| 5 | Only l = 1: hash (`id`, the two ids before, cut at 248044), 16 table rows, projections, norms, gate, dilated convolution; `R += P` | `P` [8192] | 06 4.1, 4.2, 4.3; table decode 05 4.6; state 06 5 |
| 6a | Attention read. For l = 20, 24, 28, 32, 36 its `mixed` is also the drafter's tap | `x` [2048], `w` [4] | 01 4.4; 08 4.2 step C0 |
| 6b | l % 4 != 3: Gated DeltaNet | `y` [2048] | 02 4.1 (steps), 5.2 (one token against the state) |
| 6c | l % 4 == 3: attention. Projections, norms, rotation; append K, V and the raw index key; close a group every 4th token; from 2,052 tokens of context score the groups and select; attend; gate; output projection | `y` [2048] | 03 4.4 to 4.11, 5.2 |
| 7 | Write | `R` | 01 4.5 |
| 8 | MLP read (sees the streams after step 7) | `x` [2048], `w` [4] | 01 4.4 |
| 9 | MoE: router, best 8, experts, shared expert; then write | `R` | 04 4.1; weights 05 4.2; activations 04 4.4 and 05 4.4, 4.5 |
| 10 | Final mixer (a read without inject weights) | `h` [2048] | 01 4.2 step 6; 07 4.1 A1 to A8 |
| 11 | Head | logits [248320] | 07 4.1 A9, A10 |
| 12 | Sampler: penalties, temperature, top-k, top-p, min-p, draw; stop at 248046 or 248044 | next id | 07 4.2, 5.2 |

With the drafter, per round:

| # | Step | Read |
| --- | --- | --- |
| D1 | Every committed token: its 5 taps, one projection and norm, K and V for the 5 drafter layers into the ring (window of 2,048 positions) | 08 4.2, 5.1, 5.2 |
| D2 | Block pass: anchor `a` at position p plus 7 mask rows at p+1..p+7 through the 5 layers | 08 4.3, 4.9 |
| D3 | Candidates: the target's head on rows 1..7, the 16 best per row | 08 4.4 |
| D4 | Selector scores and the walk: 7 draft tokens | 08 4.5, 4.6 |
| D5 | Window: the target runs the rows [a, d1..d7] at p..p+7 (steps 1 to 12 for 8 rows in one pass) | section 6 of 01 to 07; 08 4.7 |
| D6 | Acceptance: row j's own token against draft j+1; m drafts accepted, k = m + 1 rows kept, the token of row m is the next anchor | 07 6; 08 4.7, 4.8 |
| D7 | Commit k rows, drop the rest: recurrence 02 6.2, 6.3; attention 03 6.3; n-gram 06 6; sampler 07 6; drafter ring 08 6.4 | as named |

## 4. The state of one sequence, in one place

No single file lists it; this table collects it (added by the critic; every size is from the named file).

| Part | State | Size | Can it be cut back? | File |
| --- | --- | --- | --- | --- |
| top level | `n_past` | one count | yes | 01 5 |
| GDN, 30 layers | `S` [32][128][128] FP32 and the last 3 convolution inputs [3][8192] FP32 | 2,097,152 + 98,304 bytes per layer; 65,863,680 in all | no: only by a saved copy, or by not committing (window form) | 02 5.1 |
| attention, 10 layers | K and V [n][2][256] each; one group key [128] per 4 tokens; the raw keys of the open group (at most 3); n; the first position | 2,048 bytes per token and layer at 16 bits (1,056 in Basalt's int8 form), plus 512 bytes per 4 tokens for an FP32 group key | yes, at any token; the open group's raw keys must be kept to do it | 03 5.1, 5.3; 12 2.8 |
| n-gram block | the two previous token ids; 9 rows of history [9][8192] FP32 | 294,912 bytes | only within the history that is kept (ring of 9 + W rows) | 06 5, 6 |
| sampler | the token history for penalties; seed and absolute token index | small | yes | 07 5.2, 6 |
| drafter | K and V rings of the 5 layers, 5,120 bytes per position, 2,048 positions in use (2,064 cells with a window of 16); position, lower edge, anchor | about 10.6 MB | yes: positions are independent | 08 5.1, 5.4 |

The part that cannot be rewound (GDN, n-gram history, open groups) is what Basalt saves as one block of
66,179,112 bytes, 63.1 MiB (12 2.7): 65,863,680 + 294,912 + 10 x 2,052. The numbers of 02, 06 and 12 agree.

## 5. Contradictions found, and how each was resolved

"Corrected" and "annotated" mean the file was changed and the change is marked "added by the critic".

1. **Rotary angles in Basalt.** 01 (8.1 row "step 3", the paragraph under it, question 7) said Basalt takes the
   angles from a table computed in float64. 03 (8.2) says Basalt 0.7.1 builds that table and never reads it.
   Checked in the source: the function that hands the table to the kernels returns an empty one
   (`<basalt>-0.7.1/src/models/qwen4exp/kernels/native_rope.cu:97-98`), the kernels that index a table
   have no caller, and the kernels in use compute a float32 angle. 03 is right. 01 corrected in three places. So no
   engine that runs this model uses exact angles; which arithmetic ours uses is still to be decided (6.1 item 3).
2. **Is the inner sum of an FP4 x FP4 block exact?** 05 (4.5) said "exact in any float"; 04 (4.4) says exact in
   FP32 and in a 16-bit integer, not in FP16 or BF16. Arithmetic: 16 products of two E2M1 values sum to at most
   2,304 quarters, 12 significant bits; FP16 has 11. 04 is right. 05 corrected.
3. **Which vector is a drafter tap, and at which layer.** 01 (question 1, 8.2) and 13 (K7, question 4) leave it
   open between the plain mean of the streams and the `mixed` row, and 01 said llama.cpp reads the input of layer
   t. 08 (4.2 step C0) specifies `mixed` of the attention read of layer t + 1 and measured it in numpy on real
   taps: 5.26 against 4.08 drafts kept per block of 7 on code, 1.24 against 0.85 on prose. llama.cpp's converter
   stores the configured ids plus one (checked:
   `<ref>/web/llama-cpp-ggml/conversion_qwen.py:986-992`), so all engines agree on the layer and
   differ only in the vector. 08 decides. 01 and 13 annotated. The drafter's training code is not public, so this
   rests on the measurement.
4. **The MTP norm in the reference.** 13 (K7) says the transformers class cannot be the reference for the MTP
   layer and takes vLLM's form, one RMS over all 8192 values. 07 (4.3, rows M3 and M3e) found the layer in the
   transformers library: one RMS per stream. Checked:
   `<ref>/web/transformers-mtp-07verify/modeling_layers.py:343-346`. 07 is right; 13 annotated.
   Which form drafts better on our model is unmeasured, and the MTP is not needed for the first engine.
5. **Basalt's head on this machine.** 07 (section 8, Basalt) says this model's pack holds an int8 head with one
   scale per row that is read whole, without the two-stage screen. 11 (2.1, 2.6) read the pack this machine loads:
   no int8 head section, a Q8_0 head as bit planes, screened in two stages (413 MB per window). Both are true, for
   two packs: 07 describes the published pack. 07 annotated. For speeds measured here, 11 counts.
6. **How many rows may a window have?** 03 (section 6) wrote "W <= 16"; 07 (section 6) says neither the model nor
   the reference limits W and gives 16 as the limit of Basalt's kernels; 11 says Basalt's windows are capped at 8
   rows; 08's loop has 8 rows. Resolution: the model has no limit. 8 is what one DFlash 2 block yields and what
   Basalt's verify graphs allow, 16 is the limit of Basalt's recurrence kernels and the planning figure of 02 to 06
   (history rings, snapshot counts). Our largest W is a design decision (6.2 item 9). 03 annotated.
7. **How few rows can be kept?** 01 (section 6) says 1 <= k <= W; 02, 03 and 06 allow 0. In the drafting loop
   k = m + 1 is at least 1 (08 6.4), because row 0 is the accepted anchor. k = 0 happens only when a pass is
   thrown away as a whole (a cancelled request, a window whose first row is itself a guess). 02 and 03 can do it;
   06's snapshot scheme cannot (06 section 6 says so). An engine that wants k = 0 must keep the n-gram history of
   before the pass. Not changed in any file.
8. **Acceptance when the request samples.** 07 (section 6) specifies acceptance by token match with random numbers
   keyed on (seed, absolute token index). 08 (4.8, question 4) leaves three rules open, and 11 (I8) proposes the
   speculative-sampling rule. These are a specification and two proposals, not two facts; but an implementer of the
   loop finds two answers. Resolution proposed here: token match with keyed random numbers is the baseline, because
   it is the only rule under which the output does not depend on drafting and tests can compare with plain
   decoding; the other rules are options to measure. Not changed in any file; see 6.2 item 6.
9. **llama.cpp's chunk kernel.** 02 (11.4) says that 13 denies the chunked GDN kernel of llama.cpp. 13 no longer
   does: its fact check corrected it (V11, finding K6). 02's note was out of date; annotated.
10. **Cells an attention row reads.** 13 (L6) and 11 (question 8) say at most 2,048; 03 (4.9) and 12 (2.4, 2.8) say
    2,048 plus the open group's cells, up to 2,051. 03 is right; the two others round. Not changed (0.15%).
11. **Basalt's expert blob.** 11 (2.1) gives 1,769,488 bytes, 05 (section 8) 1,769,616. Both follow from one rule
    in Basalt's source (`src/kernels/cuda/moe_ffn.cu:176-180`): 1,769,472 bytes of blocks plus a tail of 16 is
    1,769,488, and the stride is that rounded up to a multiple of 144, 1,769,616. Not changed.

Checked and found consistent across files: the running state (65,863,680 bytes for the recurrence in 02, 12 and
13; 63.1 MiB in all), the bytes read per token (4.84 GiB in `AGENTS.md`, 01 and 13), the head (0.95 GiB), the
drafter's weights (0.46 GiB), the n-gram table (19.1 GiB FP8) and its scale, the cut token of the n-gram hash, the
stop tokens, the sampler defaults (top-k 20, top-p 0.95, temperature 1.0), the selection threshold of 2,052 tokens,
the mask token, the drafter's window of 2,048 positions, and the row layout of a window (row 0 is the last accepted
token).

## 6. What an implementer still has to look up or guess

### 6.1 For a numpy reference that gives next-token logits for a text prompt

Files 01 to 07 are enough to write it, and 01 4.10 shows that such a program exists and agrees with Basalt on
decided positions. What it still needs:

1. **A reference to compare with.** No number in this set comes from the PyTorch model: there is no torch on this
   machine. Every check is numpy against numpy, or against Basalt, which runs other weight formats. A reading that
   all three engines share and that is wrong would not be seen (01 question 2, 02 10.4, 08 section 9). Needed
   once, from a machine with PyTorch: logits and a few inner values for fixed token ids.
2. **Which activations go into the routed experts.** The checkpoint was calibrated with 4-bit activations and
   stores their scales; running without them moves the block's output by 11 to 15% (04 4.4, question 1). The
   reference model must name one form as "the model". Not decidable from the sources: the checkpoint's own runtime
   uses either, depending on the GPU.
3. **Which rounding is "the model".** The PyTorch code rounds to BF16 after most operations; float32 or float64
   throughout is the cleaner definition and differs by 0.009 nats at a decided position and 0.14 at an undecided
   one (01 4.10, question 3). The same question for the n-gram product (05 4.6) and the rotary angles (03 section
   9; contradiction 1).
4. **Prompt to ids.** Spec 09 is missing here; the code is there (`tools/ref/tokenizer_ref.py`), and 14 2.9 gives
   the segments. Open decisions: system messages after position 0 (14 question 9), the tool order memory.
5. **More than 2,051 tokens.** The selection of the indexer was checked on synthetic data only; the tie rule among
   equal group scores is a proposal (lower group index); no end-to-end value exists for a long prompt (03 section 9).
6. **Value ranges on long inputs** are unknown (single values of R reached 200 after 29 tokens; 01 question 5).
   Not needed for float64 numpy, needed before any fixed-scale format is chosen.
7. **Images.** The checkpoint holds a vision tower (`model.visual.*`, 27 blocks) and the positions have three axes
   for images; no file specifies that path. The clients declare image input (14 question 5).

### 6.2 For a GPU engine that decodes with a verification window and DFlash 2

1. **The FP4 instruction as it really behaves.** Operand layout, the scale vector and the blocks with scales the
   instruction cannot take as stored are known from the manual only (10 section 4, H1 to H8). The expert kernel
   waits for those lab programs. Also open: whether the expert products use it at all for 1 to 8 rows, or plain
   dot products (13 D1 to D3, idea 7).
2. **One arithmetic for prompt path, window and single token.** Token-match acceptance is only independent of
   drafting if a row has the same bits whatever the window width, and a conversation continued from the cache must
   equal the same conversation read afresh. The low-rank window form of 02 6.2 is not bit-identical to the
   token-by-token update (02 question 4); Basalt's two chains differ from each other (01 8.1; 12 question 3). The
   decision "equal bits required: yes or no, and between which paths" is not taken.
3. **Formats of the weights that are not 4-bit.** 4.31 of the 4.84 GiB read per token are BF16. Whether they may
   be stored in 8 bits (one copy, so the rule of `AGENTS.md` holds), in which format, and against which quality
   gate, is open (13 question 1, 01 question 4). It is the largest lever on speed.
4. **Where the memory lives.** As shipped: 24.5 GiB of weights, 19.1 GiB of n-gram table, K/V at 11 to 22 KB per
   token; the GPU share is 32 GiB. Where the table lives (06 7.3, options A to D), how fast the GPU reads lent
   memory, and which segment an allocation lands in are unmeasured (12 3.3, question 5; 15 questions 1, 2).
5. **The order of commits.** Each file gives its own commit (02 6.3, 03 6.3, 06 6, 08 6.4); no file gives the order
   of a whole round: what the next window and the next drafter pass may read while a commit is still running, and
   what happens to a late commit when the request is cancelled (08 section 9, the commit race; 13 idea 6).
6. **Acceptance and random numbers when sampling** (contradiction 8). Also unspecified: the random generator
   itself, how one uniform number picks the token, and the order of equal values in top-p (07 section 9).
7. **The head.** Full BF16 head per row, or the exact two-step screen of 07 7.2: its fall-back rate on real hidden
   states is unmeasured. For the drafter's candidates a short list of rows would save 0.5 GB per round; its
   coverage on real traffic is unmeasured (11 I2, 13 idea 3).
8. **The prompt path.** Only Basalt's is described (12). Ours has no specification: chunk size, the chunked
   recurrence (02 4.4 gives the math, no kernel design), attention for many queries, expert products when all
   experts are used, how short appended reads avoid the slow path (12 fact 1, 14 fact 5).
9. **Window policy.** Largest W, when to add a row (cost rule against a survival threshold), lookup drafts
   (11 I1, I11; 13 idea 4). The key number is unmeasured: how many distinct experts the rows of one window use.
10. **The conversation cache.** Which states to save and how many (63.1 MiB each), how a re-rendered reply is
    matched when the model wrote other token pieces than the tokenizer gives, what bounds the memory of idle
    conversations (12 2.7, questions 8, 9, 13).
11. **Several requests in one window.** Layout, fairness against a long prompt read, per-request drafter cost
    (11 2.8, 12 2.10, 13 idea 8). Not specified.
12. **The launch loop on this driver.** Whether queued work is held until the next driver call, conditional graph
    nodes, the waiting mode, the gate against the standby crash: all unmeasured (15 section 4, checklist section 5).
13. **K/V format.** 16-bit, int8 with block scales, or 4-bit: only Basalt's quality numbers on its own pack exist
    (12 2.8).

## 7. Which files are complete enough to implement from

- **01 to 06: yes**, for a reference model and as the definition an engine is tested against, with the decisions of
  6.1 (items 2 and 3) still to be taken by the project.
- **07: yes** for the final mixer, the head and the sampler. Its MTP part has an open choice (norm per stream or
  over all values; position c or c + 1) and is not needed by default.
- **08: yes.** The tap rests on a measurement, not on the drafter's training code.
- **14: yes** for the routes, fields, events and the prompt; ten decisions are listed in its section 4.
- **10, 11, 12, 13, 15: no, by design.** They are research notes. Each idea in them names the experiment that
  decides it; none of those experiments has run on the GPU.
- **09: missing.**
