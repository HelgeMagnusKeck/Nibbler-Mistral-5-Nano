# media_tests: base64 and data: URLs, decoding (stb_image and the ffmpeg fallback), EXIF orientation, the size and
# sampling rules, resize and patch rows against tools/media/media_ref.py's golden data (data/), and Qwen and Mistral
# video preprocessing through ffprobe and ffmpeg. CPU only.
add_executable(media_tests
    media_tests.cpp
)
target_link_libraries(media_tests PRIVATE fp4_media)
target_compile_definitions(media_tests PRIVATE FP4_MEDIA_TEST_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
