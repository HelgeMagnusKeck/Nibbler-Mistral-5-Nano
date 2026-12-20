# The tokenizer component: Mistral 5 Nano's tekken byte-pair encoding (tekken.json ranks, the pre-split pattern,
# 1,000 special tokens), decoding and a UTF-8 stream for generated tokens. Standard library, Win32 and fp4_json (the
# reader of tekken.json).
add_library(fp4_text STATIC
    tokenizer.cpp
    bpe.cpp
    utf8.cpp
    tokenizer.h
    split.h
    utf8.h
    hash.h
    unicode_tables.inc
)
target_link_libraries(fp4_text PUBLIC fp4_json)
