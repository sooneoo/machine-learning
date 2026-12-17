/** @file ff_grid.h
 *  @brief Topologies of the original 005-BNN FFN grid.
 */
#ifndef FMA_FF_GRID_H
#define FMA_FF_GRID_H

#include "benchmark/benchmark.h"

#define FF_GRID(X) \
    X(1, 0) X(2, 0) X(3, 0) X(4, 0) \
    X(1, 1) X(2, 1) X(3, 1) X(4, 1) \
    X(1, 2) X(2, 2) X(3, 2) X(4, 2) \
    X(1, 4) X(2, 4) X(3, 4) X(4, 4) X(6, 4) X(8, 4) X(12, 4) X(16, 4)

#define FF_DECLARE(w, d) \
    bool run_ff_##w##_##d(const Condition *, uint64_t, Dataset *);
FF_GRID(FF_DECLARE)
#undef FF_DECLARE

#endif
