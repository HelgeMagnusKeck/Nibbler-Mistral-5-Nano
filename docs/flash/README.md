# Mistral 5 Flash 422B-A24B on one DGX Spark

The Mistral 5 core (`src/nano`) can be built for Flash (NemoChonk-Flash) instead of Nano:

```
cmake -S . -B build/flash -G Ninja -DCMAKE_BUILD_TYPE=Release -DFP4_COMPONENTS=all -DNIBBLER_FLASH=ON
```

Without `NIBBLER_FLASH` nothing changes: the build is Nano's. `src/nano/profile.h` holds every size and the details in
which the two models differ. The kernels are compiled for one model, and `config.cpp` refuses the other's `params.json`.

## What Flash adds

- **Experts in the release's vector-quantized form (hVQ).** Two GGUF parts per layer hold codebook indices, gains and
  an optional residual stage. `vq_gguf.*` reads the headers, `vq_load.*` places the matrices, `vq_moe.*` multiplies with
  them directly: there is no unpacked copy.
- **The head screen in fewer dimensions** (`--head-basis`, `head_reduced.cu`; the file comes from `tools/head_basis.py`).
  Not exact: an id that matters can be missed. Off without the option.
- **MTP depth by what each draft is worth** (`draft_depth.h`), and copied words behind the head's drafts. The target
  checks every draft.
- **Weights that outlive the server** (`hold.h`, Linux, for development): `nano_hold` keeps them in GPU memory, and a
  server started with `NIBBLER_NANO_HOLD` maps them.

## Files and options

| Option | Meaning |
|---|---|
| `--models DIR` | the trunk: BF16 safetensors with `params.json` and `tekken.json` |
| `--vq DIR` | the hVQ expert parts (GGUF) |
| `--vq-r13` | leave out the residuals (less memory; changes the numbers) |
| `--vq-hot FILE` | residuals only for the experts the file marks (`tools/flash/hot_experts.py`) |
| `--prompt-moe8` | prompt chunks' expert rows in E4M3 (faster reading; changes the numbers slightly) |
| `--keep-free-gib G` | memory the context fit leaves free |

## Limits

- Nearly all of a DGX Spark's memory is in use, so Flash runs with `--vq-r13`, `--trunk8 --head8` and `--trunk4`.
- `--moe-sparse`, `--prompt-moe4`, `--experts-host-gib` and `--prompt-a8` are for Nano and refused here.
- Built and run on Linux (DGX Spark) only. Windows is not tested.
- The reading and writing speeds are in the pull request that added this.
