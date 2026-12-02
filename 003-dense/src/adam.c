/** @file adam.c
 *  @brief Bias-corrected Adam with one time step per batch.
 */

#include <math.h>
#include <stddef.h>

#include "dense/adam.h"

static const float beta1 = 0.9f;
static const float beta2 = 0.999f;
static const float epsilon = 1e-8f;

typedef struct {
    float first;
    float second;
    float lr;
} AdamStep;


static void update_parameter(float *parameter, float *m, float *v,
        float gradient, AdamStep step) {
    *m = beta1 * *m + (1.0f - beta1) * gradient;
    *v = beta2 * *v + (1.0f - beta2) * gradient * gradient;

    float first_corrected = *m * step.first;
    float second_corrected = *v * step.second;
    float denominator = sqrtf(second_corrected) + epsilon;
    *parameter -= step.lr * first_corrected / denominator;
}


AdamState adam_state(void) {
    return (AdamState) {.beta1_power = 1.0f, .beta2_power = 1.0f};
}


void adam_update(AdamState *self, DenseModel *model,
        const DenseModel *gradient, float lr) {
    self->beta1_power *= beta1;
    self->beta2_power *= beta2;

    AdamStep step = {
        .first = 1.0f / (1.0f - self->beta1_power),
        .second = 1.0f / (1.0f - self->beta2_power),
        .lr = lr
    };
    DenseModel *m = &self->first_moment;
    DenseModel *v = &self->second_moment;

    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        for (size_t i = 0; i < DENSE_INPUT_COUNT; i++) {
            update_parameter(&model->hidden_weights[j][i],
                    &m->hidden_weights[j][i], &v->hidden_weights[j][i],
                    gradient->hidden_weights[j][i], step);
        }

        update_parameter(&model->hidden_biases[j], &m->hidden_biases[j],
                &v->hidden_biases[j], gradient->hidden_biases[j], step);
        update_parameter(&model->output_weights[0][j],
                &m->output_weights[0][j], &v->output_weights[0][j],
                gradient->output_weights[0][j], step);
    }

    update_parameter(&model->output_biases[0], &m->output_biases[0],
            &v->output_biases[0], gradient->output_biases[0], step);
}
