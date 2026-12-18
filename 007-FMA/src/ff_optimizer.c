/** @file ff_optimizer.c
 *  @brief Batch gradients and Adam updates for the ff model.
 */
#include <string.h>

#include "ff/ff_optimizer.h"
#include "nn/detail/adam.h"
#include "nn/detail/dense.h"


/** @brief Accumulate one sample from a borrowed data record. */
static float backward_sample(FF_Optimizer *self, const Dataset_Record *record) {
    NN_Trace trace;
    float decoder_delta[NN_CLASSES];
    float delta[2][NN_HIDDEN_COUNT];
#if NN_DEPTH > 0
    float encoder_delta[NN_HIDDEN_COUNT] = {0};
#endif
    const FF_Network *model = &self->model;
    FF_Network *sum = &self->gradient;
    ff_network_trace(model, record->X, &trace);
    float loss = nn_loss(trace.logits, record->Y, decoder_delta);

    nn_backprop(NN_CLASSES, NN_HIDDEN_COUNT, model->decoder_weights,
            trace.state[NN_STEPS], decoder_delta, sum->decoder_weights,
            sum->decoder_bias, delta[NN_STEPS % 2]);

#if NN_DEPTH > 0
    for (size_t step = NN_STEPS; step > 0; step--) {
        float *current = delta[step % 2];
        float *previous = delta[(step - 1) % 2];
        nn_tanh_backward(trace.state[step], current);
        nn_backprop(NN_HIDDEN_COUNT, NN_HIDDEN_COUNT,
                model->hidden_weights[step - 1], trace.state[step - 1],
                current, sum->hidden_weights[step - 1],
                sum->hidden_bias[step - 1], previous);
        nn_condition_backward(model->input_weights[step - 1], trace.state[0],
                current, sum->input_weights[step - 1], encoder_delta);
    }

    /* Merge the chain path with the direct paths before encoder tanh. */
    for (size_t i = 0; i < NN_HIDDEN_COUNT; i++) {
        delta[0][i] += encoder_delta[i];
    }
#endif

    nn_tanh_backward(trace.state[0], delta[0]);
    nn_encoder_gradient(record->X, delta[0], sum->encoder_weights,
            sum->encoder_bias);
    return loss;
}


void ff_optimizer_init(FF_Optimizer *self, uint64_t seed) {
    memset(self, 0, sizeof(*self));
    ff_network_init(&self->model, seed);
    self->first_power = 1.0f;
    self->second_power = 1.0f;
}


double ff_optimizer_backward(FF_Optimizer *self, Dataset *dataset,
        size_t count) {
    double loss = 0.0;
    memset(&self->gradient, 0, sizeof(self->gradient));

    for (size_t i = 0; i < count; i++) {
        loss += backward_sample(self, dataset_record(dataset));
    }

    self->count = count;
    return loss / (double)count;
}


double ff_optimizer_fixed(FF_Optimizer *self,
        const Dataset_Record *records, size_t count) {
    double loss = 0.0;
    memset(&self->gradient, 0, sizeof(self->gradient));

    for (size_t i = 0; i < count; i++) {
        loss += backward_sample(self, &records[i]);
    }

    self->count = count;
    return loss / (double)count;
}


void ff_optimizer_update(FF_Optimizer *self, float rate) {
    NN_AdamStep step = nn_adam_step(&self->first_power, &self->second_power,
            self->count, rate);
    FF_Network *model = &self->model;
    FF_Network *first = &self->first;
    FF_Network *second = &self->second;
    const FF_Network *sum = &self->gradient;
    nn_adam_update(NN_HIDDEN_COUNT * NN_INPUT_COUNT, model->encoder_weights,
            first->encoder_weights, second->encoder_weights,
            sum->encoder_weights, step);
    nn_adam_update(NN_HIDDEN_COUNT, model->encoder_bias, first->encoder_bias,
            second->encoder_bias, sum->encoder_bias, step);
#if NN_DEPTH > 0
    for (size_t i = 0; i < NN_STEPS; i++) {
        nn_adam_update(NN_HIDDEN_COUNT * NN_HIDDEN_COUNT,
                model->hidden_weights[i], first->hidden_weights[i],
                second->hidden_weights[i], sum->hidden_weights[i], step);
        nn_adam_update(NN_HIDDEN_COUNT * NN_HIDDEN_COUNT,
                model->input_weights[i], first->input_weights[i],
                second->input_weights[i], sum->input_weights[i], step);
        nn_adam_update(NN_HIDDEN_COUNT, model->hidden_bias[i],
                first->hidden_bias[i], second->hidden_bias[i],
                sum->hidden_bias[i], step);
    }
#endif

    nn_adam_update(NN_CLASSES * NN_HIDDEN_COUNT, model->decoder_weights,
            first->decoder_weights, second->decoder_weights,
            sum->decoder_weights, step);
    nn_adam_update(NN_CLASSES, model->decoder_bias, first->decoder_bias,
            second->decoder_bias, sum->decoder_bias, step);
    self->count = 0;
}
