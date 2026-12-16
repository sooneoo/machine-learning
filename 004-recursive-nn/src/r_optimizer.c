/** @file r_optimizer.c
 *  @brief Batch gradients and Adam updates for the recursive model.
 */
#include <string.h>

#include "recursive/r_optimizer.h"
#include "nn/detail/adam.h"
#include "nn/detail/dense.h"


/** @brief Accumulate one sample before the dataset reuses its record buffer. */
static float backward_sample(R_Optimizer *self, const Dataset_Record *record) {
    NN_Trace trace;
    float decoder_delta[NN_CLASSES];
    float delta[2][NN_HIDDEN_COUNT];
    float encoder_delta[NN_HIDDEN_COUNT] = {0};
    const R_Network *model = &self->model;
    R_Network *sum = &self->gradient;
    r_network_trace(model, record->X, &trace);
    float loss = nn_loss(trace.logits, record->Y, decoder_delta);

    nn_backprop(NN_CLASSES, NN_HIDDEN_COUNT, model->decoder_weights,
            trace.state[NN_STEPS], decoder_delta, sum->decoder_weights,
            sum->decoder_bias, delta[NN_STEPS % 2]);

    for (size_t step = NN_STEPS; step > 0; step--) {
        float *current = delta[step % 2];
        float *previous = delta[(step - 1) % 2];
        nn_tanh_backward(trace.state[step], current);
        nn_backprop(NN_HIDDEN_COUNT, NN_HIDDEN_COUNT,
                model->hidden_weights, trace.state[step - 1],
                current, sum->hidden_weights, sum->hidden_bias,
                previous);
        nn_condition_backward(model->input_weights,
                trace.state[0], current, sum->input_weights,
                encoder_delta);
    }

    /* h0 is both the initial state and the fixed input to every layer. */
    for (size_t i = 0; i < NN_HIDDEN_COUNT; i++) {
        delta[0][i] += encoder_delta[i];
    }

    nn_tanh_backward(trace.state[0], delta[0]);
    nn_encoder_gradient(record->X, delta[0], sum->encoder_weights,
            sum->encoder_bias);
    return loss;
}


void r_optimizer_init(R_Optimizer *self, uint64_t seed) {
    memset(self, 0, sizeof(*self));
    r_network_init(&self->model, seed);
    self->first_power = 1.0f;
    self->second_power = 1.0f;
}


double r_optimizer_backward(R_Optimizer *self, Dataset *dataset,
        size_t count) {
    double loss = 0.0;
    memset(&self->gradient, 0, sizeof(self->gradient));

    for (size_t i = 0; i < count; i++) {
        loss += backward_sample(self, dataset_record(dataset));
    }

    self->count = count;
    return loss / (double)count;
}


double r_optimizer_fixed(R_Optimizer *self,
        const Dataset_Record *records, size_t count) {
    double loss = 0.0;
    memset(&self->gradient, 0, sizeof(self->gradient));

    for (size_t i = 0; i < count; i++) {
        loss += backward_sample(self, &records[i]);
    }

    self->count = count;
    return loss / (double)count;
}


void r_optimizer_update(R_Optimizer *self, float rate) {
    NN_AdamStep step = nn_adam_step(&self->first_power, &self->second_power,
            self->count, rate);
    R_Network *model = &self->model;
    R_Network *first = &self->first;
    R_Network *second = &self->second;
    const R_Network *sum = &self->gradient;
    nn_adam_update(NN_HIDDEN_COUNT * NN_INPUT_COUNT, model->encoder_weights,
            first->encoder_weights, second->encoder_weights,
            sum->encoder_weights, step);
    nn_adam_update(NN_HIDDEN_COUNT, model->encoder_bias, first->encoder_bias,
            second->encoder_bias, sum->encoder_bias, step);
    nn_adam_update(NN_HIDDEN_COUNT * NN_HIDDEN_COUNT, model->hidden_weights,
            first->hidden_weights, second->hidden_weights, sum->hidden_weights,
            step);
    nn_adam_update(NN_HIDDEN_COUNT * NN_HIDDEN_COUNT, model->input_weights,
            first->input_weights, second->input_weights, sum->input_weights,
            step);
    nn_adam_update(NN_HIDDEN_COUNT, model->hidden_bias, first->hidden_bias,
            second->hidden_bias, sum->hidden_bias, step);
    nn_adam_update(NN_CLASSES * NN_HIDDEN_COUNT, model->decoder_weights,
            first->decoder_weights, second->decoder_weights,
            sum->decoder_weights, step);
    nn_adam_update(NN_CLASSES, model->decoder_bias, first->decoder_bias,
            second->decoder_bias, sum->decoder_bias, step);
    self->count = 0;
}
