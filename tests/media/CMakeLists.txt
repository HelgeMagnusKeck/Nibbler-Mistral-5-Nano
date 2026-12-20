# media_tests: base64 and data: URLs, decoding (stb_image and the ffmpeg fallback), EXIF orientation, the size and
# sampling rules, the resize and the patch rows against tools/media/media_ref.py's golden data (data/), a video
# through ffprobe and ffmpeg, and the time per picture. CPU only.
add_executable(media_tests
    media_tests.cpp
)
target_link_libraries(media_tests PRIVATE fp4_media)
target_compile_definitions(media_tests PRIVATE FP4_MEDIA_TEST_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
