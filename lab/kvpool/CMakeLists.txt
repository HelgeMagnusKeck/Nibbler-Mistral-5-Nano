# lab/kvpool - a KV pool shared by the Nano engine's slots: page-table reads against contiguous ones, and on-demand
# mapped per-slot ranges (CUDA virtual memory management) under WDDM.
add_executable(lab_kvpool kvpool.cu)
