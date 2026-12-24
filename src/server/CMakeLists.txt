# The server component: the HTTP API of S14 on fp4_net and fp4_chat for Mistral 5 Nano, the engine interface
# (engine_api.h), the FakeEngine, images (vision.cpp on fp4_media; http(s) URLs fetched with WinHTTP in fetch.cpp, on
# Linux with the system's libcurl in fetch_linux.cpp, from public addresses only unless --image-fetch-private
# (fetch_guard.cpp, both systems); the GPU image encoder in gpu_tower.cpp, nibbler only), the
# dashboard page and nibbler.exe (Linux: nibbler).

# The dashboard page (GET /, /dashboard) is compiled in: embed.cmake writes its bytes into a generated header.
set(FP4_DASHBOARD_H "${CMAKE_CURRENT_BINARY_DIR}/generated/dashboard_html.h")
add_custom_command(
    OUTPUT "${FP4_DASHBOARD_H}"
    COMMAND "${CMAKE_COMMAND}" "-DIN=${CMAKE_CURRENT_SOURCE_DIR}/dashboard.html" "-DOUT=${FP4_DASHBOARD_H}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/embed.cmake"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/dashboard.html" "${CMAKE_CURRENT_SOURCE_DIR}/embed.cmake"
    COMMENT "Embedding the dashboard page"
    VERBATIM)

add_library(fp4_server STATIC
    server.cpp
    generate.cpp
    monitor.cpp
    agents.cpp
    fake_engine.cpp
    vision.cpp
    fetch.cpp
    fetch_guard.cpp
    tool_images.cpp
    vision.h
    fetch.h
    fetch_guard.h
    tool_images.h
    util.cpp
    dialects.cpp
    tool_order.cpp
    writers.cpp
    dialects.h
    tool_order.h
    writers.h
    server.h
    api.h
    job.h
    monitor.h
    agents.h
    util.h
    engine_api.h
    fake_engine.h
    dashboard.html
    "${FP4_DASHBOARD_H}"
)
target_include_directories(fp4_server PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(WIN32)
# iphlpapi: this machine's interface addresses (fetch_guard.cpp); normaliz: IdnToAscii for international host names
target_link_libraries(fp4_server PUBLIC fp4_net fp4_chat fp4_json fp4_text fp4_media bcrypt synchronization winhttp
                                        iphlpapi normaliz)
else()
    # The download of fetch.cpp: libcurl as the system has it (libcurl4-openssl-dev to build), linked dynamically.
    find_package(CURL REQUIRED)
    target_sources(fp4_server PRIVATE fetch_linux.cpp fetch_linux.h)
    target_link_libraries(fp4_server PUBLIC fp4_net fp4_chat fp4_json fp4_text fp4_media CURL::libcurl)
endif()

# nibbler.exe: the Mistral 5 Nano engine when src/nano is part of the build (a generator expression: it is added after
# this folder), else --fake only. --plan takes the Qwen plan's machine rules (src/engine's fp4_engine_memplan, host
# code: a running server counted as stopped, the GPU share advice).
add_executable(nibbler main.cpp $<$<TARGET_EXISTS:fp4_vision>:${CMAKE_CURRENT_SOURCE_DIR}/gpu_tower.cpp> gpu_tower.h)
target_link_libraries(nibbler PRIVATE fp4_server $<TARGET_NAME_IF_EXISTS:fp4_nano> $<TARGET_NAME_IF_EXISTS:fp4_vision>
                                      $<$<TARGET_EXISTS:fp4_nano>:fp4_engine_memplan>)
target_compile_definitions(nibbler PRIVATE $<$<TARGET_EXISTS:fp4_nano>:FP4_WITH_NANO>
                                           $<$<TARGET_EXISTS:fp4_vision>:FP4_WITH_VISION>)
