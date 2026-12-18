/** @file spn_r1.h @brief R1 phase policy and interpreter-only search. */
#ifndef SPN_R1_H
#define SPN_R1_H

#include "spn/spn_structure.h"
#ifdef SPN_R2
#include "spn/spn_r2.h"
#endif

enum { R1_INTERVAL = 40, R1_CHECKPOINTS = 25, R1_FINE = 10,
    R1_MAX_SAMPLES = 180000, R1_MAX_UPDATES = 12000 };

typedef enum { R1_GROW, R1_STABILIZE, R1_COMPRESS, R1_FIXED } R1_Phase;
typedef enum {
    R1_PHASED, R1_ADAPTIVE, R1_NO_STABILIZE, R1_GROWTH_ONLY
} R1_Mode;

/** @brief Small deterministic schedule state, independent of model ownership. */
typedef struct {
    R1_Mode mode;
    R1_Phase phase;
    size_t consecutive, stabilize_end;
    bool late;
} R1_State;

/** @brief Evaluated validation score and logical inference resources. */
typedef struct {
    size_t parameters, nodes, memory, mask, correct;
    double loss;
} R1_Quality;

/** @brief Immutable run settings; directory is borrowed for the run. */
typedef struct {
    R1_Mode mode;
    size_t limit;
    uint64_t seed;
    double tolerance;
    bool require_full, gradual;
    unsigned steps;
    bool recurrence;
    const char *directory;
#ifdef SPN_R2
    R2_Context *r2;
    const char *locked_original, *locked_target;
#endif
} R1_Config;

/** @brief Advance the schedule after a completed checkpoint. */
R1_Phase r1_advance(R1_State *state, size_t checkpoint, bool quality);

/** @brief Check the primary or reduced quality gate. */
bool r1_quality(R1_Quality q, bool require_full);

/** @brief Check quality relative to a fixed stabilized anchor. */
bool r1_admissible(R1_Quality q, R1_Quality anchor, double tolerance,
        bool require_full);

/** @brief Cost-only objective of the conservative compression rule. */
double r1_cost(R1_Quality q);

/** @brief True when all compression gates including componentwise cost hold. */
bool r1_reduction(R1_Quality q, R1_Quality control, R1_Quality anchor,
        double tolerance, bool require_full);

/** @brief Check a complete next interval against the work budget. */
bool r1_budget(size_t samples, size_t updates, size_t epochs);

/** @brief Phase-specific operation whitelist. */
bool r1_operation(R1_Phase phase, Spn_Mutation mutation);

/** @brief Run R1 in caller-created directory using an initialized Dataset. */
bool spn_r1_search(const R1_Config *config, Dataset *data);

#endif
