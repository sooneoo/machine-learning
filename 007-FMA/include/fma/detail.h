/** @file detail.h @brief Internal operand access for a validated graph. */
#ifndef FMA_DETAIL_H
#define FMA_DETAIL_H

#include "fma/fma_network.h"

/** @brief Resolve either a terminal or a previously evaluated node by ID. */
static inline float fma_read(const Fma_Graph *g, const float *x, const float *p,
        const float *values, const uint8_t *slots, uint8_t id) {
    if (id < FMA_P) {
        return x[id];
    }

    if (id < FMA_C) {
        return p[id - FMA_P];
    }

    if (id < FMA_N) {
        return g->constants[id - FMA_C];
    }

    return values[slots == NULL ? id - FMA_N : slots[id - FMA_N]];
}

#endif
