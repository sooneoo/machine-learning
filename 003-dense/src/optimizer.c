/** @file optimizer.c
 *  @brief Training forward pass, mean gradients, and parameter updates.
 */

#include "dense/detail/neurons.h"
#include "dense/optimizer.h"

/** @brief Forward values needed for a single sample's gradient. */
typedef struct {
    float h[DENSE_HIDDEN_COUNT];
    float prediction;
} DenseTrainingForward;

/** @brief Retain the hidden values for one sample's backward pass. */
static DenseTrainingForward dense_model_forward_training(
        const DenseModel *model, const float x[DENSE_INPUT_COUNT]) {
    DenseTrainingForward result;
    float sum = 0.0f;

    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        result.h[j] = dense_hidden_forward(model, x, j);
        sum += model->output_weights[0][j] * result.h[j];
    }

    result.prediction = dense_relu(sum + model->output_biases[0]);
    return result;
}


Optimizer optimizer(DenseModel model) {
    return (Optimizer) {.model = model};
}


float optimizer_backward(Optimizer *self,
        const float inputs[][DENSE_INPUT_COUNT], const float targets[],
        size_t count) {
    const DenseModel *model = &self->model;
    DenseGradients gradients = {0};
    float squared_error = 0.0f;

    for (size_t k = 0; k < count; k++) {
        const float *x = inputs[k];
        DenseTrainingForward forward = dense_model_forward_training(model, x);
        float residual = forward.prediction - targets[k];

        /* Positive ReLU output is equivalent to a positive preactivation. */
        float delta_output = forward.prediction > 0.0f ? residual : 0.0f;
        squared_error += residual * residual;
        gradients.output_biases[0] += delta_output;

        for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
            float h = forward.h[j];
            float delta_hidden = h > 0.0f
                    ? delta_output * model->output_weights[0][j] : 0.0f;

            gradients.output_weights[0][j] += delta_output * h;
            gradients.hidden_biases[j] += delta_hidden;

            for (size_t i = 0; i < DENSE_INPUT_COUNT; i++) {
                gradients.hidden_weights[j][i] += delta_hidden * x[i];
            }
        }
    }

    float inverse_count = 1.0f / (float) count;

    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        for (size_t i = 0; i < DENSE_INPUT_COUNT; i++) {
            gradients.hidden_weights[j][i] *= inverse_count;
        }

        gradients.hidden_biases[j] *= inverse_count;
        gradients.output_weights[0][j] *= inverse_count;
    }

    gradients.output_biases[0] *= inverse_count;
    self->gradients = gradients;
    return 0.5f * squared_error * inverse_count;
}


void optimizer_update(Optimizer *self, float lr) {
    DenseModel *model = &self->model;
    const DenseGradients *gradients = &self->gradients;

    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        for (size_t i = 0; i < DENSE_INPUT_COUNT; i++) {
            model->hidden_weights[j][i] -= lr * gradients->hidden_weights[j][i];
        }

        model->hidden_biases[j] -= lr * gradients->hidden_biases[j];
        model->output_weights[0][j] -= lr * gradients->output_weights[0][j];
    }

    model->output_biases[0] -= lr * gradients->output_biases[0];
}
