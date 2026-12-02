/** @file neurons.h
 *  @brief Internal neuron calculations shared by inference and training.
 */

#ifndef DENSE_DETAIL_NEURONS_H
#define DENSE_DETAIL_NEURONS_H

#include <stddef.h>

#include "dense/dense_model.h"

static inline float dense_relu(float value) {
    return value > 0.0f ? value : 0.0f;
}


static inline float dense_hidden_forward(const DenseModel *self,
        const float x[DENSE_INPUT_COUNT], size_t neuron) {
    const float *weights = self->hidden_weights[neuron];
    float sum = weights[0] * x[0] + weights[1] * x[1];
    return dense_relu(sum + self->hidden_biases[neuron]);
}

#endif
