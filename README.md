<h1><img src="docs/readme/title.svg" width="797" height="56" alt="Nibbler, NVFP4 LLM inference engine for NVIDIA Blackwell · RTX Spark and DGX Spark · mistralai/NemoChonk-Nano-95B-A7B"></h1>

> [!IMPORTANT]
> **This server has moved: please switch to the new [Nibbler server](https://github.com/HelgeMagnusKeck/Nibbler).** Mistral 5 Nano now runs there, together with the
> other models, and all further work happens there. This repository gets no more updates and will be taken down later.
>
> - **Get it:** [download the Nibbler server](https://github.com/HelgeMagnusKeck/Nibbler/releases/latest), or let the
>   [Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App/releases/latest) install it for you.
> - **Your settings are taken over** at the first installation, and your model files are used where they are. So keep the
>   old folder if your models are in it. Saved conversations are not taken over.
> - **Stop this server** before you start the new one: both use the same port.
> - **It is faster:** on our RTX Spark laptop it reads a prompt of 8K tokens about 40 % faster than
>   this one, and one of 128K tokens about 50 % faster.
> - **Questions and problems:** the [new server's issues](https://github.com/HelgeMagnusKeck/Nibbler/issues), or
>   [those of the Mistral 5 Nano kernel](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-Nvidia-NemoChonk-Nano-95B-A7B/issues).

**Streams 4-bit weights at memory speed.** · Also: [Nibbler for Qwen4-35B-A3B](https://github.com/HelgeMagnusKeck/Nibbler)

Nibbler is an inference engine for NVFP4 models on NVIDIA Blackwell, written from scratch in C++ and CUDA, kernel by
kernel for the chip, with an engine core for each model it runs. Today it runs on the Blackwell chip with unified
memory, the **NVIDIA RTX / DGX Spark** (the N1X in RTX Spark laptops, the GB10 in the DGX Spark); other Blackwell
GPUs, such as the RTX 5090, are not supported yet. This branch keeps everything around the model as it is: the OpenAI
and Anthropic APIs, the conversation cache, copy and MTP drafts, several requests at once, the dashboard and the
[Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App). It adds the core for Mistral 5 Nano 95B-A7B
(`src/nano`): 95.2B weights, 6.7B active per token, routed experts in MXFP4, text and pictures in (the Pixtral encoder, `src/vision/pixtral.h`), text out.

<p align="center"><img src="docs/readme/stats.svg" width="100%" alt="Nibbler for Mistral 5 Nano, the best of servers 0.4.14 and 0.4.17 with the Nibbler App's fastest options, on an RTX Spark laptop with a 64 GB GPU share: rewriting a C++ file 479 tok/s, editing a file 245, new code with one request 134, 32 requests at once 615 in total (361 with 8), prefill 6,966 tok/s at 8K tokens (5,640 at 128K), mean of 15 writing tests 186 (prose 145). KL against the BF16 reference 0.0098 nats, same top token 96.5 %. Context 221,184 tokens for each of 8 slots."><br><sub>All figures with Ultra mode off (quality gate on).</sub></p>

## Status

- We test the server on Windows (an RTX Spark laptop with a 64 GB GPU share). The Linux build runs on a DGX Spark in
  a user's tests ([issue #8](https://github.com/HelgeMagnusKeck/Nibbler-Mistral-5-Nano/issues/8)); we have not run it
  on one.
- **Releases** are on the [releases page](https://github.com/HelgeMagnusKeck/Nibbler-Mistral-5-Nano/releases):
  `Nibbler-Mistral-<version>-win-arm64.zip` (and a Linux build for the DGX Spark). The
  [Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App) (0.3.8 or newer) installs the server and the model:
  choose Mistral 5 Nano, or both models, in its setup. By hand, the package's `INSTALL.txt` says how.
- **Pictures** (since 0.4.12, contributed by [@WhiteWh](https://github.com/WhiteWh)): Mistral 5's own image encoder
  (Pixtral, 30 layers, with its patch merger and adapter) on Nibbler's kernels, in user messages and tool results of
  all three APIs. Its weights sit in host memory and are copied to the GPU a layer at a time, so pictures cost the
  context little: 114,688 tokens a slot at 8 slots in a 64 GiB share, 135,168 with `--no-vision` (the App's Images
  switch off). JPEG, PNG, BMP and GIF are read by the server itself; WebP and other formats need FFmpeg (`ffmpeg`
  and `ffprobe`) on the PATH. Pictures sent as http(s) URLs are downloaded by the server from public addresses only: not from the
  machine itself, the local network or a cloud's metadata address, also not by way of a name or a redirect that
  leads there, unless it is started with `--image-fetch-private`; `--no-image-fetch` turns downloads off. This
  machine's own networks count as local too (its interfaces' prefixes, routes without a gateway, the /64 around each
  IPv6 address); an internal network with global addresses behind a router is not recognised. Through a proxy a name
  must resolve on this machine, to public addresses only, and the proxy is given the checked address; on Windows an
  https request through a proxy names the host, so the proxy should refuse private destinations itself, as should a
  proxy with split-horizon DNS or a local agent proxy on 127.0.0.1 that opens a company network. Your router's
  public (WAN) address cannot be told from any other public address: a client learns it from a first fetch of a
  server of its own, and many routers answer their admin pages on it, so with untrusted clients turn off the
  router's admin access on the WAN side or run with `--no-image-fetch`. On Windows certificate checking fetches no
  certificate URLs (AIA): a site that leaves out its intermediate certificate fails unless Windows has it, as on
  Linux.
- The numbers above are the best of the Nibbler App's speed tests of servers 0.4.14 and 0.4.17, one run each, with the
  App's fastest options (the 4-bit trunk with its published side file, 3 MTP drafts as they pay, wide copy rounds) and
  the shared KV pool:
  - **0.4.17**, with its new options on as well (`--prompt-gdpc`, `--prompt-dsa8`, `--router8`, `--mtp-sample`), on a
    server with 8 slots and one with 32: new code 123-132 tok/s, rewriting a file 269-479, editing 160-219, mean of the
    15 writing tests 184, prose 138, prefill 6,193-6,966 tok/s up to 64K tokens, 5,640 at 128K, 5,091 at 192K and 4,605
    at 256K, 1 / 2 / 4 / 8 / 16 / 32 requests at once 142 / 206 / 294 / 361 / 472 / 615 in total.
  - **0.4.14**, 7 slots: new code 129-134 tok/s, rewriting a file 282-452, editing 172-245, mean of the 15 writing tests
    186, prose 145, prefill 5,005-6,168 tok/s up to 64K tokens, 5,102 at 128K, 4,485 at 192K and 4,470 at 256K,
    1 / 2 / 4 / 7 requests at once 117 / 149 / 261 / 316.
  - With the App's default options, which need no side file (0.4.13): new code 87-90 tok/s, rewriting a file 212-391,
    editing 116-208, mean of the 15 writing tests 143, prose 107, prefill 5,285-5,832 tok/s up to 64K tokens and 4,992
    at 128K; on a server with 32 slots 1 / 2 / 4 / 8 / 16 / 32 at once 89 / 144 / 224 / 323 / 426 / 531 in total.
- The KL figure is the 4-bit trunk's, without 0.4.17's new options. Each of those alone moved the KL by less than 0.0005
  with the App's default options (`--mtp-sample` keeps the distribution); all of them together were not measured.

## Running it from source

You need the checkpoint, [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(4 safetensors shards, 63 GB, with `params.json` and `tekken.json`), and a 64 GB GPU share set in the NVIDIA app.

```
build.cmd nano all
pwsh -File tools\nano\start-nano.ps1 -Models <checkpoint folder> -Slots 8 -Ctx 262144 -Trunk8 -Head8 -HeadScreen `
    -PromptA8 -PromptA8Form 2 -PromptMoe4 -MoeSparse -Kv8 -Mtp 1 -MtpHot 32768 -Copy 32 -PromptBudget 1024 `
    -Snapshots 3 -SnapStride 8192
```

The server then answers on `http://127.0.0.1:8085`, the same as Nibbler's. The engine fits the context to the free
GPU memory (about 200K tokens per slot at 8 slots with these options, 221,184 with the 4-bit trunk; fewer slots
leave more). On Linux with unified memory (the
DGX Spark) the free memory is MemAvailable (the page cache counts as free, as in Nibbler for Qwen) less the pinned
host memory, and 4 GiB more is kept free. `--ctx-strict` (`-CtxStrict`) stops the start with an error instead of a
smaller context. The header
of `start-nano.ps1` lists every option.

This is `-Best` without its 4-bit trunk. `-Best` also stores most of the block linears in NVFP4 with calibrated values
from a side file, made by `tools/w4cal/nano_w4cal.py` and published on Hugging Face:
[HelgeKeck/Mistral-5-Nano-95B-A7B-Nibbler](https://huggingface.co/HelgeKeck/Mistral-5-Nano-95B-A7B-Nibbler)
(`trunk-nvfp4.safetensors`, 1.87 GB; give it with `-Trunk4File`, or let the Nibbler App download it where the 4-bit
trunk is chosen). Without the side file the trunk
stays 8-bit: closer to the BF16 model, slower at writing. (`-Trunk4` without the file rounds the weights at load:
KL 0.030 instead of 0.014 with every group in 4 bits.)

For everything that is not specific to the model (APIs, settings, the app, the dashboard), see
[Nibbler's README](https://github.com/HelgeMagnusKeck/Nibbler).

## License

The code and documentation are under the [MIT License](LICENSE). The model is not part of this repository. It is
downloaded separately and keeps its own license, the Mistral 5 Ecosystem Open-Weight License.
