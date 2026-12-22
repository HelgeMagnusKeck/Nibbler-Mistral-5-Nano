# The media component: pictures and videos in, the vision tower's patch rows out (docs/spec/17-media-input.md).
# stb_image decodes JPEG, PNG, BMP and GIF (third_party/stb, compiled in stb_image.cpp only); ffmpeg.exe / ffprobe.exe
# from PATH, run as child processes, read everything else and all videos. CPU only.
add_library(fp4_media STATIC
    stb_image.cpp
    base64.cpp
    decode.cpp
    resize.cpp
    preprocess.cpp
    mistral_preprocess.cpp
    process.cpp
    video.cpp
    media.h
    internal.h
    stb.h
)
# Linux: ffmpeg / ffprobe (no .exe) from PATH; the child process, the PATH lookup and the temporary files of
# process.cpp have their Linux side in a file of its own.
if(NOT WIN32)
    target_sources(fp4_media PRIVATE process_linux.cpp)
endif()
