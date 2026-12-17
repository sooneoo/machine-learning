/** @file rrn_optimizer.h
 *  @brief Expected loss, BPTT and minibatch Adam for the RRN classifier.
 */
#ifndef RRN_OPTIMIZER_H
#define RRN_OPTIMIZER_H

#include "rrn/rrn_network.h"

/** @brief One sample's training trace, owned by its caller. */
typedef struct {
    float h[RRN_MAX_STEPS][NN_CLASSES];
    float probabilities[RRN_MAX_STEPS][NN_CLASSES];
    float loss[RRN_MAX_STEPS];
    float score[RRN_MAX_STEPS];
    float stop[RRN_MAX_STEPS];
    float continuation[RRN_MAX_STEPS];
    float survival[RRN_MAX_STEPS];
    float mass[RRN_MAX_STEPS];
    float expected_loss;
    float objective;
    float expected_steps;
} RRN_Trace;

/** @brief Separate storage so fixed variants need no router or router state. */
typedef struct {
    RRN_Router model;
    RRN_Router gradient;
    RRN_Router first;
    RRN_Router second;
} RRN_RouterOptimizer;

/** @brief Owns classifier parameters, summed gradients and Adam history. */
typedef struct {
    RRN_Network model;
    RRN_Network gradient;
    RRN_Network first;
    RRN_Network second;
    float first_power;
    float second_power;
} RRN_Optimizer;

/**
 * @brief Fill a differentiable trace from one valid record.
 * @param network Initialized, borrowed classifier.
 * @param router Optional initialized router. NULL scores only the last state.
 * @param record Borrowed, finite features and one-hot target.
 * @param steps Validated budget between 1 and RRN_MAX_STEPS.
 * @param penalty Nonnegative finite weight; zero for a fixed path or one step.
 * @param trace Caller-owned destination. Only entries below steps are valid.
 */
void rrn_training_trace(const RRN_Network *network, const RRN_Router *router,
        const Dataset_Record *record, size_t steps, float penalty,
        RRN_Trace *trace);

/** @brief Add BPTT gradients to live, initialized accumulators. */
void rrn_accumulate(const RRN_Network *network, const RRN_Router *router,
        const Dataset_Record *record, size_t steps, float penalty,
        const RRN_Trace *trace, RRN_Network *sum, RRN_Router *router_sum);

/** @brief Initialize caller-owned classifier and optional router optimizer. */
void rrn_optimizer_init(RRN_Optimizer *optimizer,
        RRN_RouterOptimizer *router, uint64_t seed);

/** @brief Apply Adam once to the gradients summed over a positive count. */
void rrn_optimizer_update(RRN_Optimizer *optimizer,
        RRN_RouterOptimizer *router, size_t steps, size_t count, float rate);

#endif
