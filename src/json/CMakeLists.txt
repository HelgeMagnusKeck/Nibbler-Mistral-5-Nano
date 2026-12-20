# The JSON component: the reader (a tree in one arena), the printer (Python's json.dumps byte for byte) and the
# writer for streaming events. Standard library only.
add_library(fp4_json STATIC
    json.cpp
    parse.cpp
    dump.cpp
    writer.cpp
    utf8.cpp
    json.h
    writer.h
    simd.h
    utf8.h
)
