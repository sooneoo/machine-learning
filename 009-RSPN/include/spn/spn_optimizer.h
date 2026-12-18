/** @file spn_optimizer.h @brief Parameter training and value-copy snapshots. */
#ifndef SPN_OPTIMIZER_H
#define SPN_OPTIMIZER_H

#include "spn/spn_network.h"
#include "benchmark/benchmark.h"

/** @brief Each parameter has an independent Adam age and moments. */
typedef struct {
    float first, second, beta1, beta2;
} Spn_Adam;

/** @brief A complete mutable training snapshot without persistent pointers. */
typedef struct {
    Spn_Network network;
    Spn_Adam adam[SPN_PARAMS];
} Spn_Optimizer;

typedef struct {
    size_t samples, updates, forward_fma, backward_nodes;
    size_t work_limit;
    bool limit_work;
    double seconds, activation, gradient, norm;
    size_t failure_epoch, failure_batch;
    const char *failure;
} Spn_Cost;

typedef struct {
    double loss;
    size_t correct;
} Spn_Score;

/** @brief Construct the bias-only or full two-head affine initial graph. */
bool spn_init(Spn_Optimizer *self, bool affine, uint64_t seed);

/** @brief Remove dead values, preserving optimizer state by stable ID. */
bool spn_compact(Spn_Optimizer *self, size_t limit);

/** @brief Train one complete epoch, recording actual work including failure. */
bool spn_epoch(Spn_Optimizer *self, Dataset *data, Spn_Cost *cost,
        size_t epoch);

/** @brief Evaluate a fixed split. */
Spn_Score spn_score(const Spn_Network *self, const Dataset *data,
        size_t start, size_t count);

/** @brief Save and restore topology, values, initializers and Adam state. */
bool spn_save(const Spn_Optimizer *self, const char *path);
bool spn_load(Spn_Optimizer *self, const char *path);

#endif
