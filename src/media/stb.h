// stb.h - stb_image as the media component uses it: memory input only, JPEG, PNG, BMP and GIF (the rest goes to
// ffmpeg, whose probing is stricter than stb's TGA guess). Include this, never stb_image.h directly.
#pragma once

#define STBI_NO_STDIO
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_MAX_DIMENSIONS 65536

#pragma warning(push, 0)
#include "third_party/stb/stb_image.h"
#pragma warning(pop)
