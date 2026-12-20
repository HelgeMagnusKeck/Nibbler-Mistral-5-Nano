<h1><img src="docs/readme/mark.svg" height="26" alt=""> Nibbler for Mistral 5 Nano</h1>

**Work in progress.** This is [Nibbler](https://github.com/HelgeMagnusKeck/Nibbler), the Qwen4 server, running
**Mistral 5 Nano** instead.

Nibbler is a small inference server written from scratch in C++ and CUDA for the **NVIDIA RTX / DGX Spark** (one chip:
the N1X in RTX Spark laptops, the GB10 in the DGX Spark). It runs one model on that chip as fast as the memory can
deliver its weights. This fork keeps everything around the model as it is: the OpenAI and Anthropic APIs, the
conversation cache, copy and MTP drafts, several requests at once, the dashboard and the
[Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App). It adds an engine for Mistral 5 Nano 95B-A7B
(`src/nano`): 95.2B weights, 6.7B active per token, routed experts in MXFP4, text in and text out.

<p align="center"><img src="docs/readme/stats.svg" width="100%" alt="Nibbler for Mistral 5 Nano, work in progress, measured 2026-12-20 with start-nano.ps1 -Best on an RTX Spark laptop with a 64 GB GPU share: rewriting a C++ file 290 tok/s, editing a file 180, new code with one request 107, 8 requests at once 328 in total, prefill 5,587 tok/s at 8K tokens (4,501 at 128K), mean of 15 writing tests 138 (prose 119). KL against the BF16 reference 0.0098 nats, same top token 96.5 %. Context 143,360 tokens for each of 8 slots."></p>

## Status

- The model is a **preview**, and so is this server. It is tested on Windows only (an RTX Spark laptop with a 64 GB
  GPU share). The Linux build compiles, but it has not been run on a DGX Spark.
- No release and no installer yet. Build it from source.
- The numbers above come from the Nibbler App's speed test on 2026-12-20 with every option that measured faster
  (`tools/nano/start-nano.ps1 -Best`). Every run so far is listed in [src/nano/README.md](src/nano/README.md).
- What is still planned, and what was tried and dropped: [src/nano/LEVERS.md](src/nano/LEVERS.md).

## Running it

You need the checkpoint, [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(4 safetensors shards, 63 GB, with `params.json` and `tekken.json`), and a 64 GB GPU share set in the NVIDIA app.

```
build.cmd nano all
pwsh -File tools\nano\start-nano.ps1 -Models <checkpoint folder> -Slots 8 -Ctx 262144 -Trunk8 -Head8 -HeadScreen `
    -PromptA8 -PromptA8Form 2 -PromptMoe4 -MoeSparse -Kv8 -Mtp 1 -MtpHot 32768 -Copy 32 -PromptBudget 1024 `
    -Snapshots 3 -SnapStride 8192
```

The server then answers on `http://127.0.0.1:8085`, the same as Nibbler's. The engine fits the context to the free
GPU memory (143,360 per slot at 8 slots with `-Best`, less with the 8-bit trunk). The header of `start-nano.ps1` lists every option.

This is `-Best` without its 4-bit trunk. `-Best` also stores most of the block linears in NVFP4 with calibrated values
from a side file, which is made by `tools/w4cal/nano_w4cal.py` and not published. Without the side file the trunk
stays 8-bit: closer to the BF16 model, slower at writing. (`-Trunk4` without the file rounds the weights at load:
KL 0.030 instead of 0.014 with every group in 4 bits.)

For everything that is not specific to the model (APIs, settings, the app, the dashboard), see
[Nibbler's README](https://github.com/HelgeMagnusKeck/Nibbler).

## License

The code and documentation are under the [MIT License](LICENSE). The model is not part of this repository. It is
downloaded separately and keeps its own license, the Mistral 5 Ecosystem Open-Weight License.
