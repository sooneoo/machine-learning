/** @file depth_trial.h
 *  @brief Compare one and two sigmoid hidden layers on XOR with BCE.
 */

#ifndef DENSE_DEPTH_TRIAL_H
#define DENSE_DEPTH_TRIAL_H

#include <stdbool.h>
#include <stddef.h>

#include "dense/dense_model.h"

/** @brief Shared parameters and the optional second hidden layer. */
typedef struct {
    DenseModel shared;
    float second_weights[DENSE_HIDDEN_COUNT][DENSE_HIDDEN_COUNT];
    float second_biases[DENSE_HIDDEN_COUNT];
} DepthParameters;

/** @brief Owned parameters and the last batch gradient. */
typedef struct {
    DepthParameters model;
    DepthParameters gradient;
    bool use_second_layer;
} DepthOptimizer;

/** @brief Both batch metrics evaluated on the same predictions. */
typedef struct {
    float bce;
    float half_mse;
} DepthLoss;

/**
 * @brief Initialize the original nine parameters, then draw the six new ones.
 * @return Parameters in [0, 1] from the current C random stream.
 * @note Call srand() in the runner to reproduce a particular initialization.
 */
DepthParameters depth_parameters(void);

/**
 * @brief Create an optimizer with a value copy and zero batch gradients.
 * @param model Parameters drawn once and shared between comparison runs.
 * @param use_second_layer Whether to insert the second sigmoid hidden layer.
 * @return Optimizer value for the selected depth.
 */
DepthOptimizer depth_optimizer(DepthParameters model, bool use_second_layer);

/**
 * @brief Predict one sample with the selected sigmoid network.
 * @param self Optimizer with valid, finite model parameters.
 * @param x Two finite input values.
 * @return One sigmoid prediction.
 */
float depth_forward(const DepthOptimizer *self,
        const float x[DENSE_INPUT_COUNT]);

/**
 * @brief Replace the stored gradient with the mean BCE gradient of the batch.
 * @param self Optimizer with valid, finite model parameters.
 * @param inputs Array of count input rows, each with two finite values.
 * @param targets Array of count binary targets in input row order.
 * @param count Positive number of rows.
 * @return Mean BCE and half MSE before any parameter update.
 */
DepthLoss depth_backward(DepthOptimizer *self,
        const float inputs[][DENSE_INPUT_COUNT], const float targets[],
        size_t count);

/**
 * @brief Apply one descent step using the last stored gradient.
 * @param self Optimizer with current batch gradients.
 * @param lr Finite learning rate.
 */
void depth_update(DepthOptimizer *self, float lr);

#endif
