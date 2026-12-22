# The server component: the HTTP API of S14 on fp4_net and fp4_chat for Mistral 5 Nano, its image path, the engine
# interface (engine_api.h), the FakeEngine, the dashboard page and nibbler.exe (Linux: nibbler).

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
    util.cpp
    dialects.cpp
    tool_order.cpp
    writers.cpp
    vision.cpp
    fetch.cpp
    tool_images.cpp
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
    target_link_libraries(fp4_server PUBLIC fp4_media)
if(WIN32)
    target_link_libraries(fp4_server PUBLIC fp4_net fp4_chat fp4_json fp4_text bcrypt synchronization winhttp)
else()
    find_package(CURL REQUIRED)
    target_sources(fp4_server PRIVATE fetch_linux.cpp)
    target_link_libraries(fp4_server PUBLIC fp4_net fp4_chat fp4_json fp4_text CURL::libcurl)
endif()

# nibbler.exe: the Mistral 5 Nano engine when src/nano is part of the build (a generator expression: it is added after
# this folder), else --fake only.
add_executable(nibbler main.cpp)
target_link_libraries(nibbler PRIVATE fp4_server $<TARGET_NAME_IF_EXISTS:fp4_nano>)
target_compile_definitions(nibbler PRIVATE $<$<TARGET_EXISTS:fp4_nano>:FP4_WITH_NANO>)
