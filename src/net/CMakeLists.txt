add_library(fp4_net STATIC server.cpp parse.cpp)
if(WIN32)
    target_link_libraries(fp4_net PUBLIC ws2_32)
endif()
