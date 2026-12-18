/** @file models.h @brief Adapters for the proposed graph and reference heads. */
#ifndef FMA_MODELS_H
#define FMA_MODELS_H

#include "benchmark/benchmark.h"
#include "fma/fma_network.h"

/** @brief Train and benchmark the named FMA graph with fresh data. */
bool run_graph(const Condition *condition, const Fma_Candidate *candidate,
        uint64_t seed, Dataset *data);

/** @brief Train the independent reduced-input/output FFN control. */
bool run_small_ff(const Condition *condition, unsigned int mask, size_t width,
        size_t heads, uint64_t seed, Dataset *data);

#endif
