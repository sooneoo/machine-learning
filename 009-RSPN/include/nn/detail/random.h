/** @file random.h
 *  @brief Deterministic random stream for model initialization and samples.
 */
#ifndef NN_DETAIL_RANDOM_H
#define NN_DETAIL_RANDOM_H

#include <stdint.h>

/**
 * @brief Advance and mix a caller-owned SplitMix64 state.
 * @param state Live, initialized state. Unsigned arithmetic wraps by design.
 * @return Mixed 64-bit draw.
 */
static inline uint64_t nn_random_next(uint64_t *state) {
    *state += UINT64_C(0x9e3779b97f4a7c15);
    uint64_t value = *state;
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

#endif
