// Single translation unit for the stb_rect_pack and stb_truetype implementations, compiled
// without project warnings (third-party code). stb_truetype packs glyphs with stb_rect_pack
// when it is included first.
#define STB_RECT_PACK_IMPLEMENTATION
#include <stb_rect_pack.h>
#define STB_TRUETYPE_IMPLEMENTATION
#include <stb_truetype.h>
