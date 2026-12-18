/** @file fma_network.h
 *  @brief Compact FMA graph and caller-owned prepared schedule.
 */
#ifndef FMA_NETWORK_H
#define FMA_NETWORK_H

#include "dataset/dataset.h"

enum {
    FMA_PARAMETERS = 32, FMA_CONSTANTS = 8, FMA_NODES = 96,
    FMA_P = NN_INPUT_COUNT, FMA_C = FMA_P + FMA_PARAMETERS,
    FMA_N = FMA_C + FMA_CONSTANTS, FMA_VALUES = FMA_N + FMA_NODES
};

/** @brief IDs in the input, parameter, constant and node table. */
typedef struct {
    uint8_t a, b, c;
} Fma_Node;

/** @brief Borrowed graph and read-only initialization data. */
typedef struct {
    const Fma_Node *nodes;
    const float *constants;
    const float (*initial)[2];
    uint8_t outputs[NN_CLASSES];
    uint8_t node_count, const_count, param_count;
    const uint8_t *delay;
    uint8_t steps;
} Fma_Graph;

/** @brief Caller owns order and slot arrays of at least node_count elements. */
typedef struct {
    uint8_t *order;
    uint8_t *slot;
    size_t slots, depth, peak_live, parameter_uses, constant_uses;
    unsigned int features;
} Fma_Plan;

/** @brief Direct generated inference for one fixed graph. */
typedef void (*Fma_Direct)(const float *, const float *, float *);

/** @brief Embedded graph and corresponding generated inference. */
typedef struct {
    const char *name;
    const char *family;
    const char *base;
    unsigned int mask, heads;
    Fma_Graph graph;
    Fma_Direct direct;
} Fma_Candidate;

extern const Fma_Candidate fma_candidates[];
extern const size_t fma_candidate_count;

/** @brief Validate a bounded graph and prepare its live-slot schedule. */
bool fma_prepare(const Fma_Graph *graph, Fma_Plan *plan);

/** @brief Evaluate with live slots; logits and input must be disjoint. */
void fma_logits(const Fma_Graph *graph, const Fma_Plan *plan,
        const float *x, const float *p, float *logits);

/** @brief Store one result per node for backward evaluation. */
void fma_trace(const Fma_Graph *graph, const Fma_Plan *plan, const float *x,
        const float *p, float *values, float *logits);

#endif
