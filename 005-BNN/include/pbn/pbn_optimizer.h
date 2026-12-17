/** @file pbn_optimizer.h
 *  @brief Batch differentiation, Adam state, and pure polynomial diagnostics.
 */
#ifndef PBN_OPTIMIZER_H
#define PBN_OPTIMIZER_H

#include "pbn/pbn_network.h"

/** @brief Owns model, batch sums, and Adam moments. */
typedef struct {
    PBN_Network model;
    PBN_Network gradient;
    PBN_Network first;
    PBN_Network second;
    float first_power;
    float second_power;
    size_t count;
} PBN_Optimizer;

/** @brief Observed extrema and sum of absolute incoming gradients. */
typedef struct {
    float minimum_affine;
    float maximum_affine;
    float minimum_state;
    float maximum_state;
    double absolute_gradient;
} PBN_Observation;

/** @brief Initialize optimizer in live caller-owned storage. */
void pbn_optimizer_init(PBN_Optimizer *self, uint64_t seed, bool mild_cubic);

/** @brief Consume count positive remaining records, returning mean loss. */
double pbn_optimizer_backward(PBN_Optimizer *self, Dataset *dataset,
        size_t count);

/** @brief Accumulate a fixed, nonempty batch. */
double pbn_optimizer_fixed(PBN_Optimizer *self, const Dataset_Record *records,
        size_t count);

/** @brief Apply one Adam step using a finite prepared batch. */
void pbn_optimizer_update(PBN_Optimizer *self, float rate);

/** @brief Observe a fixed batch with frozen model and caller-owned scratch. */
double pbn_optimizer_observe(const PBN_Network *model,
        const Dataset_Record *records, size_t count, PBN_Network *sum,
        PBN_Observation observations[NN_ACTIVATIONS]);

/** @brief Differentiate the loss for a single record with respect to input. */
void pbn_optimizer_input_gradient(const PBN_Network *model,
        const Dataset_Record *record, float input_gradient[NN_INPUT_COUNT]);

#endif
