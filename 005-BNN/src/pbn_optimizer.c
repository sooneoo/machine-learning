/** @file pbn_optimizer.c
 *  @brief Explicit backward propagation through the cubic activation.
 */
#include <string.h>

#include "pbn/pbn_optimizer.h"
#include "nn/detail/adam.h"
#include "nn/detail/dense.h"


/** @brief Accumulate basis gradients and transform dL/dh into dL/da. */
static void activation_backward(const PBN_Network *model, PBN_Network *gradient,
        const PBN_Trace *trace, size_t layer, float *delta,
        PBN_Observation *observations) {
    for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
        const size_t i = layer * NN_HIDDEN_COUNT + j;
        const float z = trace->z[i];
        float basis[NN_COEFFICIENTS];
        nn_bernstein(z, basis);

        for (size_t c = 0; c < NN_COEFFICIENTS; c++) {
            gradient->coefficients[i][c] += delta[j] * basis[c];
        }

        if (observations != NULL) {
            observations[i].absolute_gradient += fabsf(delta[j]);
        }

        delta[j] *= pbn_slope(z, model->coefficients[i]);
    }
}


/** @brief Accumulate gradients for one sample, optionally recording extrema. */
static float backward_sample(const PBN_Network *model, PBN_Network *gradient,
        const Dataset_Record *record, PBN_Observation *observations,
        float *input_gradient) {
    PBN_Trace trace;
    float decoder_delta[NN_CLASSES];
    float delta[2][NN_HIDDEN_COUNT];
#if NN_DEPTH > 0
    float encoder_delta[NN_HIDDEN_COUNT] = {0};
#endif
    FF_Network *sum = &gradient->affine;
    pbn_network_trace(model, record->X, &trace);
    float loss = nn_loss(trace.forward.logits, record->Y, decoder_delta);

    if (!isfinite(loss)) {
        return NAN;
    }

    for (size_t k = 0; k <= NN_STEPS; k++) {
        for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
            size_t i = k * NN_HIDDEN_COUNT + j;
            float state = trace.forward.state[k][j];
            float affine = trace.z[i];

            if (!isfinite(state) || !isfinite(affine)) {
                return NAN;
            }

            if (observations != NULL) {
                PBN_Observation *o = &observations[i];
                o->minimum_affine = fminf(o->minimum_affine, affine);
                o->maximum_affine = fmaxf(o->maximum_affine, affine);
                o->minimum_state = fminf(o->minimum_state, state);
                o->maximum_state = fmaxf(o->maximum_state, state);
            }
        }
    }

    nn_backprop(NN_CLASSES, NN_HIDDEN_COUNT, model->affine.decoder_weights,
            trace.forward.state[NN_STEPS], decoder_delta, sum->decoder_weights,
            sum->decoder_bias, delta[NN_STEPS % 2]);

#if NN_DEPTH > 0
    for (size_t step = NN_STEPS; step > 0; step--) {
        float *current = delta[step % 2];
        float *previous = delta[(step - 1) % 2];
        activation_backward(model, gradient, &trace, step, current,
                observations);
        nn_backprop(NN_HIDDEN_COUNT, NN_HIDDEN_COUNT,
                model->affine.hidden_weights[step - 1],
                trace.forward.state[step - 1],
                current, sum->hidden_weights[step - 1],
                sum->hidden_bias[step - 1], previous);
        nn_condition_backward(model->affine.input_weights[step - 1],
                trace.forward.state[0],
                current, sum->input_weights[step - 1], encoder_delta);
    }

    /* Merge the chain and direct paths before the encoder polynomial. */
    for (size_t i = 0; i < NN_HIDDEN_COUNT; i++) {
        delta[0][i] += encoder_delta[i];
    }
#endif

    activation_backward(model, gradient, &trace, 0, delta[0], observations);
    nn_encoder_gradient(record->X, delta[0], sum->encoder_weights,
            sum->encoder_bias);
    if (input_gradient != NULL) {
        for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
            float value = 0.0f;

            for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
                value += model->affine.encoder_weights[j * NN_INPUT_COUNT + i]
                        * delta[0][j];
            }

            input_gradient[i] = value;
        }
    }

    return loss;
}


void pbn_optimizer_init(PBN_Optimizer *self, uint64_t seed, bool mild_cubic) {
    memset(self, 0, sizeof(*self));
    pbn_network_init(&self->model, seed, mild_cubic);
    self->first_power = 1.0f;
    self->second_power = 1.0f;
}


double pbn_optimizer_backward(PBN_Optimizer *self, Dataset *dataset,
        size_t count) {
    double loss = 0.0;
    memset(&self->gradient, 0, sizeof(self->gradient));
    self->count = 0;

    for (size_t i = 0; i < count; i++) {
        float sample = backward_sample(&self->model, &self->gradient,
                dataset_record(dataset), NULL, NULL);

        if (!isfinite(sample)) {
            return NAN;
        }

        loss += sample;
    }

    self->count = count;
    return loss / (double)count;
}


double pbn_optimizer_fixed(PBN_Optimizer *self, const Dataset_Record *records,
        size_t count) {
    double loss = 0.0;
    memset(&self->gradient, 0, sizeof(self->gradient));

    for (size_t i = 0; i < count; i++) {
        loss += backward_sample(&self->model, &self->gradient, &records[i],
                NULL, NULL);
    }

    self->count = count;
    return loss / (double)count;
}


void pbn_optimizer_update(PBN_Optimizer *self, float rate) {
    NN_AdamStep step = nn_adam_step(&self->first_power, &self->second_power,
            self->count, rate);
    FF_Network *model = &self->model.affine;
    FF_Network *first = &self->first.affine;
    FF_Network *second = &self->second.affine;
    const FF_Network *sum = &self->gradient.affine;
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
    for (size_t i = 0; i < NN_ACTIVATIONS; i++) {
        nn_adam_update(NN_COEFFICIENTS, self->model.coefficients[i],
                self->first.coefficients[i], self->second.coefficients[i],
                self->gradient.coefficients[i], step);
    }

    self->count = 0;
}


double pbn_optimizer_observe(const PBN_Network *model,
        const Dataset_Record *records, size_t count, PBN_Network *sum,
        PBN_Observation observations[NN_ACTIVATIONS]) {
    double loss = 0.0;
    memset(sum, 0, sizeof(*sum));

    for (size_t i = 0; i < NN_ACTIVATIONS; i++) {
        observations[i] = (PBN_Observation){
            .minimum_affine = INFINITY, .maximum_affine = -INFINITY,
            .minimum_state = INFINITY, .maximum_state = -INFINITY
        };
    }

    for (size_t i = 0; i < count; i++) {
        loss += backward_sample(model, sum, &records[i], observations, NULL);
    }

    return loss / (double)count;
}


void pbn_optimizer_input_gradient(const PBN_Network *model,
        const Dataset_Record *record, float input_gradient[NN_INPUT_COUNT]) {
    PBN_Network scratch = {0};
    backward_sample(model, &scratch, record, NULL, input_gradient);
}
