/** @file fma_optimizer.h @brief Reverse differentiation of a validated DAG. */
#ifndef FMA_OPTIMIZER_H
#define FMA_OPTIMIZER_H

#include "fma/fma_network.h"

/** @brief Initialize all learned FP32 parameters from a local seeded stream. */
void fma_initialize(const Fma_Graph *graph, float *p, uint64_t seed);

/** @brief Accumulate a sample gradient into caller-owned parameter storage. */
void fma_backward(const Fma_Graph *graph, const Fma_Plan *plan, const float *x,
        const float *p, const float *values, const float *dlogit,
        float *gradient, float *input_gradient);

#endif
