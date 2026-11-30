/* wubu_wall.h -- the monotonic clock, one owner.
 *
 * This existed as `double in2_wall_now(void) { return in2_now(); }` inside src/wubu_inkling2_fwd.c, a 5 MB engine
 * translation unit. Every module that wanted a timestamp -- gguf_reader.c for its load logging, the fullseq and
 * timing paths -- therefore needed the whole engine on its link line, which is why `make test_quantized_matmul`
 * could not link (undefined in2_wall_now) even though it touches nothing engine-shaped.
 *
 * A clock is a leaf: no allocation, no state, no dependencies. Modules that need one should link this, not the engine.
 */
#ifndef WUBU_WALL_H
#define WUBU_WALL_H

/* Monotonic seconds. Never goes backwards under NTP steps, so it is safe for measuring durations and never for
 * deriving wall-clock dates. */
double wubu_wall_now(void);

#endif
