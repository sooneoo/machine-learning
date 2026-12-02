/** @file dense_model.c
 *  @brief Model initialization and inference.
 */

#include <stdlib.h>

#include "dense/dense_model.h"
#include "dense/detail/neurons.h"

static float random_parameter(void) {
    return (float) rand() / (float) RAND_MAX;
}


DenseModel dense_model(void) {
    DenseModel model = {0};

    /* Keep draws in a fixed order so a seed is reproducible in one runtime. */
    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        for (size_t i = 0; i < DENSE_INPUT_COUNT; i++) {
            model.hidden_weights[j][i] = random_parameter();
        }

        model.hidden_biases[j] = random_parameter();
    }

    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        model.output_weights[0][j] = random_parameter();
    }

    model.output_biases[0] = random_parameter();
    return model;
}


float dense_model_forward(const DenseModel *self,
        const float x[DENSE_INPUT_COUNT]) {
    float sum = 0.0f;

    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        float h = dense_hidden_forward(self, x, j);
        sum += self->output_weights[0][j] * h;
    }

    return dense_relu(sum + self->output_biases[0]);
}
