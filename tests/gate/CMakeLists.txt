# The quality gate of design A7 and the stage-2 kernel tests.
# k8_tests: K8 (src/kern/prod/k8.h) on real checkpoint matrices - quantization, bit identity against K0 on the
# expanded weights, many-row paths, speed. Reads the checkpoint directly (tests/kern/prod/kt.h).
add_executable(k8_tests k8_tests.cu)
target_link_libraries(k8_tests PRIVATE fp4_kern_prod)
target_compile_options(k8_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(k8_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
# gate_run: the engine in score mode over the text set G (design A7) -> a score file for tools/gate/compare.py.
# Loads the model: run through tools\gpu.ps1.
add_executable(gate_run gate_run.cpp)
target_link_libraries(gate_run PRIVATE fp4_engine fp4_json)
target_compile_definitions(gate_run PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
# gate_probe: checks of the gate's tooling (score mode == decode path, fresh state per document) and traces of the
# decode path (free or forced routing) behind the gate's bounds (README "Audit"). Loads the model: tools\gpu.ps1.
add_executable(gate_probe gate_probe.cpp)
target_link_libraries(gate_probe PRIVATE fp4_engine fp4_json)
target_compile_definitions(gate_probe PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
# moe8_tests: the MoE block with the shared expert as K8 (stage 2 kStageShared) on layer 0: exact scale path,
# row identity in moe() and moe_prompt(), error against BF16, speed. Reads the checkpoint directly (kt.h).
add_executable(moe8_tests moe8_tests.cu)
target_link_libraries(moe8_tests PRIVATE fp4_kern_moe fp4_kern_prod)
target_compile_options(moe8_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(moe8_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
# w4_calib: dense_w4 calibration statistics (debug, engine NIBBLER_W4_HESS): a text corpus through the prompt chunks,
# then the input Hessians of every dense_w4 matrix to a folder (tools/w4cal/w4cal.py solves them). tools\gpu.ps1.
add_executable(w4_calib w4_calib.cpp)
target_link_libraries(w4_calib PRIVATE fp4_engine fp4_text)
