#ifndef VINANO_TRIT_H
#define VINANO_TRIT_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define VN_TRIT_ABI 1
/* Row-major global VNN1 packing; no per-row padding. Buffers must not overlap.
 * Return 0 success, 1 invalid dimensions/length, 2 invalid packed bytes/padding,
 * 3 invalid scales. No heap allocation; caller owns all buffers. */
int vn_trit_validate(const uint8_t *p, size_t bytes, const float *scale,
                     size_t scales, size_t m, size_t k);
int vn_trit_matmul(const float *x, size_t nx, const uint8_t *p, size_t bytes,
                   const float *scale, size_t scales, float *y, size_t ny,
                   size_t batch, size_t m, size_t k);
#ifdef __cplusplus
}
#endif
#endif
