# src/model - what the engine knows about the checkpoint before reading a weight

Library target `fp4_model` (standard library, Win32, `fp4_json`; uses the header-only `src/gpu/result.h`). In M1 it
holds what loading needs: the config values, the tensor index from the safetensors headers, the layer plan and the
matrix description. Tests: through `tests/load/tensors` (every tensor of `docs/spec/tensors-*.tsv` against the index).

## Interface (`src/model/model.h`, namespace `fp4::model`)

| What | Meaning |
|---|---|
| `TensorIndex::open(dir)` | Every tensor of every `*.safetensors` in `dir` (files sorted by name), from the headers only (8-byte length + JSON). Each entry is checked: known dtype (BF16, F16, F32, U8, F8_E4M3, I64), bytes = elements x dtype size, data inside the file, no two tensors overlapping, no name twice. Main checkpoint: 124,267 tensors in 11 files, ~0.08 s. Move-only. |
| `tensors()`, `find(name)`, `files()`, `file_size(i)`, `total_bytes()` | `TensorInfo{name, dtype, ndim, shape[6], bytes, file, offset}`; `offset` is absolute in the file; `shape_text()` gives the tsv form ("248320x2048", "scalar"). |
| `load_text_config(config.json)` | `TextConfig`: the `text_config` values the specs use (sizes, heads, GDN/QSA/indexer/PLE/n-gram values, `rms_eps`), `layer_kind[40]` (`gdn` for linear_attention, `qsa` for full_attention), `ple_layer` = `ple_layer_ids[0] - 1` (= 1: the PLE tensors are `layers.1.ple.*`, S05 2). A missing key is an error. |
| `load_drafter_config(config.json)` | `DrafterConfig`: sizes, `block_size` 8, `mask_token` 248077, `selector_rank` 256, `selector_top_k` 16, `conv_kernel` 2, `target_layers` {19, 23, 27, 31, 35}. |
| `paths.h` (header-only) | Where the model files are: `find_models(ModelFlags, exe_dir)` (`--models` root, else `<exe dir>\..\models` if it exists, else this machine's folders `kDevModelDir`, `kDevDrafterDir`, `kDevW4File`; `--model-dir`, `--drafter-dir`, `--w4-file` override single paths), `describe_models` (the start line), `missing_model_file` (the first missing file as a plain message naming the folder, `--models` and the installer). |
| `Format`, `MatrixDesc{fmt, rows, cols, w, scale, scale2}` | One matrix for a product kernel: `bf16` (row-major as shipped, K0) or `nvfp4_frag` (codes in fragment order, scales in K3 order, `weight_scale_2`; see `src/load/fragment.h`). `fp4::load::Weights::matrix(name)` fills it. |

## Not done here

- The K-plan of design A1 (`KPlan`, part of `MatrixDesc`) belongs to M2 and is not in the struct yet.
- No other layer-plan detail than `layer_kind` and `ple_layer` (which layers feed the drafter is `DrafterConfig::target_layers`).
