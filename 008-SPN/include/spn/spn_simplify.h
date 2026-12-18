/** @file spn_simplify.h @brief Transactional exact-rule graph simplification. */
#ifndef SPN_SIMPLIFY_H
#define SPN_SIMPLIFY_H

#include "spn/spn_optimizer.h"
#include "spn/spn_sensitivity.h"

typedef enum {
    SPN_ZERO_PRODUCT, SPN_IDENTITY, SPN_CONSTANT_FOLD, SPN_DUPLICATE
} Spn_Rewrite_Kind;

/** @brief Stable IDs and sizes at one proposed algebraic rewrite. */
typedef struct {
    Spn_Rewrite_Kind kind;
    Spn_Id removed, replacement;
    size_t nodes_removed, parameters_removed;
} Spn_Rewrite;

/** @brief Numerical equivalence and exact-rule provenance. */
typedef struct {
    Spn_Rewrite rewrites[SPN_NODES];
    size_t count, probes;
    bool accepted;
    const char *reason;
    double logit_gap, contrast_gap, ce_gap, gradient_gap;
    Spn_Diagnostic_Work work;
} Spn_Simplify_Report;

const char *spn_rewrite_name(Spn_Rewrite_Kind kind);

/** @brief Try legal rewrites on a copy; commit only after verification. */
Spn_Simplify_Report spn_simplify(Spn_Optimizer *self, const Dataset *data,
        size_t limit);

#endif
