/** @file spn_r2.h @brief R2 diagnostic transaction and runtime policy. */
#ifndef SPN_R2_H
#define SPN_R2_H

#include "spn/spn_simplify.h"

/** @brief Diagnostic resources, independent of gradient training counters. */
typedef struct {
    bool simplify, functional;
    Spn_Diagnostic_Work sensitivity, rewrite, quality;
    size_t probes, attempts, accepted, rejected, removed_nodes, removed_params;
    size_t training_forward_fma, training_backward_nodes;
} R2_Context;

/** @brief Masks measured on the graph actually used for the next operation. */
typedef struct {
    unsigned raw_mask, clean_mask, train_mask, val_mask;
    bool finite, changed;
} R2_Observation;

/** @brief Measure raw and simplified masks; optionally commit verified cleanup. */
R2_Observation r2_observe(R2_Context *context, Spn_Optimizer *model,
        const Dataset *data, size_t limit, size_t cp, size_t attempt,
        const char *point, bool apply, bool perturb);

/** @brief Add a diagnostic pass count and elapsed time. */
void r2_work_add(Spn_Diagnostic_Work *sum, Spn_Diagnostic_Work work);

/** @brief Check the additional functional gate when enabled. */
bool r2_functional(const R2_Context *context, R2_Observation observation);

/** @brief Emit total diagnostic work, independent of training updates. */
void r2_totals(const R2_Context *context);

/** @brief Prepare a locked topology using original stable-ID initializers. */
bool r2_locked(Spn_Optimizer *self, const char *original, const char *target,
        uint64_t seed);

/** @brief Post-hoc cleanup of an existing snapshot, without training. */
bool r2_inspect_file(const char *path, const char *directory, Dataset *data);

#endif
