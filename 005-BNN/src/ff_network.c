/** @file ff_network.c
 *  @brief Direct inference and activation capture for the ff model.
 */
#include <string.h>

#include "ff/ff_network.h"
#include "nn/detail/dense.h"


#if NN_DEPTH > 0
/** @brief Apply one inner layer without changing its input buffer. */
static void hidden_step(const FF_Network *self, size_t step,
        const float input[NN_HIDDEN_COUNT],
        const float encoded[NN_HIDDEN_COUNT], float output[NN_HIDDEN_COUNT]) {
    nn_conditioned(self->hidden_weights[step], self->input_weights[step],
            self->hidden_bias[step], input, encoded, output);
}
#endif


void ff_network_init(FF_Network *self, uint64_t seed) {
    memset(self, 0, sizeof(*self));
    /* The encoder, decoder and first inner matrix share initial draws. */
    nn_glorot(self->encoder_weights, NN_HIDDEN_COUNT, NN_INPUT_COUNT, &seed);
    nn_glorot(self->decoder_weights, NN_CLASSES, NN_HIDDEN_COUNT, &seed);
#if NN_DEPTH > 0
    for (size_t step = 0; step < NN_STEPS; step++) {
        nn_glorot(self->hidden_weights[step], NN_HIDDEN_COUNT,
                NN_HIDDEN_COUNT, &seed);
        nn_glorot(self->input_weights[step], NN_HIDDEN_COUNT,
                NN_HIDDEN_COUNT, &seed);
    }
#endif
}


void ff_network_decode(const FF_Network *self,
        const float state[NN_HIDDEN_COUNT], float logits[NN_CLASSES]) {
    nn_affine(NN_CLASSES, NN_HIDDEN_COUNT, self->decoder_weights,
            self->decoder_bias, state, logits);
}


void ff_network_logits(const FF_Network *self,
        const float input[NN_INPUT_COUNT], float logits[NN_CLASSES]) {
    float encoded[NN_HIDDEN_COUNT];
#if NN_DEPTH > 0
    float states[2][NN_HIDDEN_COUNT];
#endif
    const float *current = encoded;
    nn_hidden(NN_INPUT_COUNT, self->encoder_weights, self->encoder_bias,
            input, encoded);

#if NN_DEPTH > 0
    for (size_t step = 0; step < NN_STEPS; step++) {
        hidden_step(self, step, current, encoded, states[step % 2]);
        current = states[step % 2];
    }
#endif

    ff_network_decode(self, current, logits);
}


void ff_network_forward(const FF_Network *self,
        const float input[NN_INPUT_COUNT], float output[NN_CLASSES]) {
    float logits[NN_CLASSES];
    float maximum;
    ff_network_logits(self, input, logits);
    nn_softmax(logits, output, &maximum);
}


void ff_network_trace(const FF_Network *self,
        const float input[NN_INPUT_COUNT], NN_Trace *trace) {
    nn_hidden(NN_INPUT_COUNT, self->encoder_weights, self->encoder_bias,
            input, trace->state[0]);

#if NN_DEPTH > 0
    for (size_t step = 0; step < NN_STEPS; step++) {
        hidden_step(self, step, trace->state[step], trace->state[0],
                trace->state[step + 1]);
    }
#endif

    ff_network_decode(self, trace->state[NN_STEPS], trace->logits);
}


void ff_network_observe(const FF_Network *self,
        const float input[NN_INPUT_COUNT], NN_Trace *trace,
        float affine[NN_ACTIVATIONS]) {
    nn_affine(NN_HIDDEN_COUNT, NN_INPUT_COUNT, self->encoder_weights,
            self->encoder_bias, input, affine);

    for (size_t i = 0; i < NN_HIDDEN_COUNT; i++) {
        trace->state[0][i] = tanhf(affine[i]);
    }

#if NN_DEPTH > 0
    for (size_t k = 0; k < NN_STEPS; k++) {
        float *values = affine + (k + 1) * NN_HIDDEN_COUNT;
        nn_conditioned_affine(self->hidden_weights[k], self->input_weights[k],
                self->hidden_bias[k], trace->state[k], trace->state[0], values);

        for (size_t i = 0; i < NN_HIDDEN_COUNT; i++) {
            trace->state[k + 1][i] = tanhf(values[i]);
        }
    }

#endif
    ff_network_decode(self, trace->state[NN_STEPS], trace->logits);
}
