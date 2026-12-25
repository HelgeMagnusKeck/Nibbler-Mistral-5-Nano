# The chat component: Mistral 5 Nano's chat format, tekken v15 (a chat request to prompt token ids, segment by segment)
# and the reader of the model's reply (reasoning, answer and tool calls, token by token). Standard library only.
add_library(fp4_chat STATIC
    encoder.cpp
    mend.cpp
    parser.cpp
    media.cpp
    chat.h
    media.h
    mend.h
    parser.h
    pytext.h
    hash.h
)
target_link_libraries(fp4_chat PUBLIC fp4_json fp4_text)
