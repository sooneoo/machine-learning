/** @file optimizer.h
 *  @brief Batch gradient descent for the fixed dense network.
 */

#ifndef DENSE_OPTIMIZER_H
#define DENSE_OPTIMIZER_H

#include <stddef.h>

#include "dense/dense_model.h"

/** @brief One gradient for each weight and bias in DenseModel. */
typedef struct {
    float hidden_weights[DENSE_HIDDEN_COUNT][DENSE_INPUT_COUNT];
    float hidden_biases[DENSE_HIDDEN_COUNT];
    float output_weights[DENSE_OUTPUT_COUNT][DENSE_HIDDEN_COUNT];
    float output_biases[DENSE_OUTPUT_COUNT];
} DenseGradients;

/** @brief Owned model and the most recently stored batch gradients. */
typedef struct {
    DenseModel model;
    DenseGradients gradients;
} Optimizer;

/**
 * @brief Create an optimizer with its own model and zero gradients.
 * @param model Initial model copied into the optimizer.
 * @return Optimizer value.
 */
Optimizer optimizer(DenseModel model);

/**
 * @brief Evaluate a batch and replace all stored mean gradients.
 * @param self Live optimizer with finite model parameters.
 * @param inputs Array of count input rows, each with two finite values.
 * @param targets Array of count finite target values in input row order.
 * @param count Positive number of rows.
 * @return Half the mean squared error before any parameter update.
 */
float optimizer_backward(Optimizer *self,
        const float inputs[][DENSE_INPUT_COUNT], const float targets[],
        size_t count);

/**
 * @brief Apply one descent step to all parameters of the owned model.
 * @param self Live optimizer holding the batch gradients.
 * @param lr Finite learning rate.
 */
void optimizer_update(Optimizer *self, float lr);

#endif
