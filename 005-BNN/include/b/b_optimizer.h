/** @file b_optimizer.h
 *  @brief Bézier batch gradients, observation and Adam state.
 */
#ifndef B_OPTIMIZER_H
#define B_OPTIMIZER_H

#include "b/b_network.h"

/** @brief Owns model, current gradient sums and moments. */
typedef struct {
    B_Network model;
    B_Network gradient;
    B_Network first;
    B_Network second;
    float first_power;
    float second_power;
    size_t count;
} B_Optimizer;

/** @brief Caller-owned sums and extrema for one observed neuron. */
typedef struct {
    float minimum_affine;
    float maximum_affine;
    float minimum_state;
    float maximum_state;
    double absolute_gradient;
    size_t saturated;
} B_Observation;

/** @brief Initialize paired weights, Bézier coefficients and empty moments. */
void b_optimizer_init(B_Optimizer *self, uint64_t seed);

/** @brief Consume count positive, remaining training records. */
double b_optimizer_backward(B_Optimizer *self, Dataset *dataset, size_t count);

/** @brief Evaluate and accumulate gradients for a nonempty fixed batch. */
double b_optimizer_fixed(B_Optimizer *self, const Dataset_Record *records,
        size_t count);

/** @brief Apply Adam once to a prepared batch, optionally freezing c. */
void b_optimizer_update(B_Optimizer *self, float rate, bool freeze);

/**
 * @brief Observe a fixed batch with frozen model parameters.
 * @param model Live network.
 * @param records Nonempty input array of length count.
 * @param count Number of records.
 * @param sum Caller-owned scratch gradient sum.
 * @param observations Caller-owned NN_ACTIVATIONS observations, reset here.
 * @return Mean categorical cross-entropy.
 */
double b_optimizer_observe(const B_Network *model,
        const Dataset_Record *records, size_t count, B_Network *sum,
        B_Observation *observations);

/** @brief Diagnostic derivative of loss with respect to the encoded input. */
void b_optimizer_input_gradient(const B_Network *model,
        const Dataset_Record *record, float input_gradient[NN_INPUT_COUNT]);

#endif
