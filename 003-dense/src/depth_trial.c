/** @file depth_trial.c
 *  @brief Fixed-size forward and backward passes for the depth comparison.
 */

#include <math.h>
#include <stdlib.h>

#include "dense/depth_trial.h"
#include "dense/detail/neurons.h"

/** @brief Values used by BCE and backpropagation for one sample. */
typedef struct {
    float first[DENSE_HIDDEN_COUNT];
    float second[DENSE_HIDDEN_COUNT];
    float logit;
    float prediction;
} DepthForward;

static const float leaky_slope = 0.01f;


static float sigmoid(float z) {
    return 1.0f / (1.0f + expf(-z));
}


static float hidden_forward(HiddenActivation activation, float z) {
    if (activation == HIDDEN_RELU) {
        return dense_relu(z);
    }

    if (activation == HIDDEN_LEAKY_RELU) {
        return z > 0.0f ? z : leaky_slope * z;
    }

    return sigmoid(z);
}


static float hidden_gradient(HiddenActivation activation, float output) {
    if (activation == HIDDEN_RELU) {
        return output > 0.0f ? 1.0f : 0.0f;
    }

    if (activation == HIDDEN_LEAKY_RELU) {
        /* The positive slope preserves the sign. Use the left slope at zero. */
        return output > 0.0f ? 1.0f : leaky_slope;
    }

    return output * (1.0f - output);
}


static float bce_from_logit(float logit, float target) {
    return fmaxf(logit, 0.0f) - target * logit + log1pf(expf(-fabsf(logit)));
}


static DepthForward forward_sample(const DepthOptimizer *self,
        const float x[DENSE_INPUT_COUNT]) {
    const DepthParameters *model = &self->model;
    DepthForward state = {0};

    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        const float *row = model->shared.hidden_weights[j];
        float sum = row[0] * x[0] + row[1] * x[1];
        state.first[j] = hidden_forward(self->activation,
                sum + model->shared.hidden_biases[j]);
    }

    if (self->use_second_layer) {
        for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
            const float *row = model->second_weights[j];
            float sum = row[0] * state.first[0] + row[1] * state.first[1];
            state.second[j] = hidden_forward(self->activation,
                    sum + model->second_biases[j]);
        }
    }

    const float *last = self->use_second_layer ? state.second : state.first;
    float sum = 0.0f;

    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        sum += model->shared.output_weights[0][j] * last[j];
    }

    state.logit = sum + model->shared.output_biases[0];
    state.prediction = sigmoid(state.logit);
    return state;
}


static void accumulate_gradient(DepthParameters *sum,
        const DepthOptimizer *self, const DepthForward *state,
        const float x[DENSE_INPUT_COUNT], float residual) {
    const DepthParameters *model = &self->model;
    const float *last = self->use_second_layer ? state->second : state->first;
    float delta_last[DENSE_HIDDEN_COUNT];

    sum->shared.output_biases[0] += residual;

    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        sum->shared.output_weights[0][j] += residual * last[j];
        delta_last[j] = residual * model->shared.output_weights[0][j]
                * hidden_gradient(self->activation, last[j]);
    }

    if (self->use_second_layer) {
        for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
            sum->second_biases[j] += delta_last[j];

            for (size_t i = 0; i < DENSE_HIDDEN_COUNT; i++) {
                sum->second_weights[j][i] += delta_last[j] * state->first[i];
            }
        }
    }

    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        float delta_first = delta_last[j];

        if (self->use_second_layer) {
            float upstream = 0.0f;

            for (size_t k = 0; k < DENSE_HIDDEN_COUNT; k++) {
                upstream += model->second_weights[k][j] * delta_last[k];
            }

            delta_first = upstream
                    * hidden_gradient(self->activation, state->first[j]);
        }

        sum->shared.hidden_biases[j] += delta_first;

        for (size_t i = 0; i < DENSE_INPUT_COUNT; i++) {
            sum->shared.hidden_weights[j][i] += delta_first * x[i];
        }
    }
}


DepthParameters depth_parameters(void) {
    DepthParameters model = {.shared = dense_model()};

    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        for (size_t i = 0; i < DENSE_HIDDEN_COUNT; i++) {
            model.second_weights[j][i] = (float) rand() / (float) RAND_MAX;
        }

        model.second_biases[j] = (float) rand() / (float) RAND_MAX;
    }

    return model;
}


DepthOptimizer depth_optimizer(DepthParameters model, bool use_second_layer,
        HiddenActivation activation) {
    return (DepthOptimizer) {
        .model = model,
        .use_second_layer = use_second_layer,
        .activation = activation
    };
}


float depth_forward(const DepthOptimizer *self,
        const float x[DENSE_INPUT_COUNT]) {
    return forward_sample(self, x).prediction;
}


DepthLoss depth_backward(DepthOptimizer *self,
        const float inputs[][DENSE_INPUT_COUNT], const float targets[],
        size_t count) {
    DepthParameters sum = {0};
    DepthLoss loss = {0};

    for (size_t k = 0; k < count; k++) {
        DepthForward state = forward_sample(self, inputs[k]);
        float residual = state.prediction - targets[k];

        loss.bce += bce_from_logit(state.logit, targets[k]);
        loss.half_mse += 0.5f * residual * residual;
        accumulate_gradient(&sum, self, &state, inputs[k], residual);
    }

    float inverse_count = 1.0f / (float) count;

    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        for (size_t i = 0; i < DENSE_INPUT_COUNT; i++) {
            sum.shared.hidden_weights[j][i] *= inverse_count;
        }

        for (size_t i = 0; i < DENSE_HIDDEN_COUNT; i++) {
            sum.second_weights[j][i] *= inverse_count;
        }

        sum.shared.hidden_biases[j] *= inverse_count;
        sum.shared.output_weights[0][j] *= inverse_count;
        sum.second_biases[j] *= inverse_count;
    }

    sum.shared.output_biases[0] *= inverse_count;
    self->gradient = sum;
    loss.bce *= inverse_count;
    loss.half_mse *= inverse_count;
    return loss;
}


void depth_update(DepthOptimizer *self, float lr) {
    DepthParameters *model = &self->model;
    const DepthParameters *gradient = &self->gradient;

    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        for (size_t i = 0; i < DENSE_INPUT_COUNT; i++) {
            model->shared.hidden_weights[j][i] -=
                    lr * gradient->shared.hidden_weights[j][i];
        }

        model->shared.hidden_biases[j] -=
                lr * gradient->shared.hidden_biases[j];
        model->shared.output_weights[0][j] -=
                lr * gradient->shared.output_weights[0][j];
    }

    model->shared.output_biases[0] -= lr * gradient->shared.output_biases[0];

    if (self->use_second_layer) {
        for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
            for (size_t i = 0; i < DENSE_HIDDEN_COUNT; i++) {
                model->second_weights[j][i] -=
                        lr * gradient->second_weights[j][i];
            }

            model->second_biases[j] -= lr * gradient->second_biases[j];
        }
    }
}
