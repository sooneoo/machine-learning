/** @file rrn_network.h
 *  @brief Affine recurrence and deterministic per-sample hard routing.
 */
#ifndef RRN_NETWORK_H
#define RRN_NETWORK_H

#include "dataset/dataset.h"

enum {
    RRN_MAX_STEPS = 8,
    RRN_AFFINE_PARAMETERS = 24,
    RRN_ROUTER_PARAMETERS = 4,
    RRN_PARAMETERS = RRN_AFFINE_PARAMETERS + RRN_ROUTER_PARAMETERS
};

/** @brief A shared classifier, followed by optional router coefficients. */
typedef struct {
    float wx[NN_CLASSES * NN_INPUT_COUNT];
    float wh[NN_CLASSES * NN_CLASSES];
    float b[NN_CLASSES];
} RRN_Network;

/** @brief An affine score; zero selects stop on a discretionary step. */
typedef struct {
    float w[NN_CLASSES];
    float b;
} RRN_Router;

/** @brief Caller-owned terminal state and facts about the executed path. */
typedef struct {
    float logits[NN_CLASSES];
    size_t steps;
    size_t router_calls;
    bool stopped_by_router;
} RRN_Result;

/** @brief Initialize a classifier and optional router using a local seed. */
void rrn_network_init(RRN_Network *network, RRN_Router *router, uint64_t seed);

/**
 * @brief Apply one shared affine transform to disjoint output storage.
 * @param previous Previous logits, or NULL to represent the known zero state.
 */
void rrn_step(const RRN_Network *network, const float x[NN_INPUT_COUNT],
        const float previous[NN_CLASSES], float output[NN_CLASSES]);

/** @brief Score a finite state with an initialized router. */
float rrn_score(const RRN_Router *router, const float logits[NN_CLASSES]);

/**
 * @brief Infer one sample with a local reset and no training state.
 * @param network Initialized classifier.
 * @param router Initialized router, or NULL to take the fixed path.
 * @param input Borrowed, finite input.
 * @param limit Validated budget from 1 through RRN_MAX_STEPS.
 */
RRN_Result rrn_infer(const RRN_Network *network, const RRN_Router *router,
        const float input[NN_INPUT_COUNT], size_t limit);

#endif
