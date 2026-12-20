# tools/kld - Nibbler against the original BF16 model on a third-party engine

How far Nibbler's output is from Qwen's original BF16 model, in the measures llama.cpp's `llama-perplexity
--kl-divergence` reports: mean and percentile KL divergence, how often the most likely token is the same, perplexity
and the change in the probability of the true next token. The reference is computed by llama.cpp, not by Nibbler, so
an error Nibbler shares with its own tests cannot hide in it. The quality gate (`tests/gate`) measures each of
Nibbler's shortcuts against Nibbler's own unshortened engine instead.

## Steps

1. **The reference.** Qwen's BF16 checkpoint converted to GGUF with llama.cpp's converter, then the full output
   distribution of every scored position saved (8 chunks of 4,096 tokens; llama.cpp scores the second half of each
   chunk, 16,376 positions per text, about 8 GB per text):

   ```
   llama-perplexity -m <bf16.gguf> -f <text> -c 4096 --chunks 8 -fa on --kl-divergence-base <bf16-text.kld>
   ```

2. **Nibbler reads the same tokens.** `kld.py ref` turns the base file into a gate reference (the token ids, the 256
   most likely ids of each scored position); `gate_run` with a set name that is not one of G's takes its documents from
   that file and gathers its own log-probabilities of those ids:

   ```
   python -I tools/kld/kld.py ref <bf16-text.kld> <ref dir> <text>
   pwsh -File tools\gpu.ps1 build\<b>\bin\gate_run.exe <out dir> --set <text> --ref <ref dir> --stage <groups>
   ```

   `--stage 1` is the unshortened engine. The server's own set (`kStageServe` in `src/engine/core.h`) is
   `--stage gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y,dense_a8,moe_a8,dense_w4` (add `kv8` for `--kv8`);
   `--stage 2` is every group the engine can convert, which is not what the server runs. `NIBBLER_SCORE_FORM=prompt`
   computes every position the way long prompts are read instead of the way decoding does. `NIBBLER_MODEL_DIR` picks
   the checkpoint, `NIBBLER_MODELS` the dense side file (`w4\dense-nvfp4.safetensors`).

3. **Other llama.cpp models** (NVFP4 as GGUF, Q6_K, Q4_K, ...): step 1 with that model writes their own base file.

4. **The numbers:**

   ```
   python -I tools/kld/kld.py stats <bf16-text.kld> <out dir>\<text>.bin <other.kld> ... [--json <file>]
   ```

   A llama.cpp candidate is compared on the full vocabulary, as llama.cpp does: only the reference's tokens with log p
   above -16 count. A gate_run candidate is compared on the partition {the reference's 256 most likely ids, the rest}.
   For llama.cpp candidates the script prints that estimate too, to show how little it misses.

## Texts

- `wiki`: wikitext-2-raw `wiki.test.raw`, the text most published KL-divergence tables use.
- `code`: Nibbler's own C++ and CUDA sources (`src/`, files in path order up to about 460 KB), written in December
  2026, after the model was released, so it cannot have seen them in training.
