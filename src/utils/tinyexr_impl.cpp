// Single translation unit that provides the tinyexr implementation.
// No other file should define TINYEXR_IMPLEMENTATION.
// Use system zlib rather than the bundled miniz header.
#define TINYEXR_USE_MINIZ 0
#include <zlib.h>
#define TINYEXR_IMPLEMENTATION
#include "tinyexr.h"
