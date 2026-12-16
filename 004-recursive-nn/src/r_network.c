/** @file r_network.c
 *  @brief Direct inference and activation capture for the recursive model.
 */
#include <string.h>

#include "recursive/r_network.h"
#include "nn/detail/dense.h"


/** @brief Apply one inner layer without changing its input buffer. */
static void hidden_step(const R_Network *self,
        const float input[NN_HIDDEN_COUNT],
        const float encoded[NN_HIDDEN_COUNT], float output[NN_HIDDEN_COUNT]) {
    nn_conditioned(self->hidden_weights, self->input_weights,
            self->hidden_bias, input, encoded, output);
}


void r_network_init(R_Network *self, uint64_t seed) {
    memset(self, 0, sizeof(*self));
    /* The encoder, decoder and first inner matrix share initial draws. */
    nn_glorot(self->encoder_weights, NN_HIDDEN_COUNT, NN_INPUT_COUNT, &seed);
    nn_glorot(self->decoder_weights, NN_CLASSES, NN_HIDDEN_COUNT, &seed);
    nn_glorot(self->hidden_weights, NN_HIDDEN_COUNT,
            NN_HIDDEN_COUNT, &seed);
    nn_glorot(self->input_weights, NN_HIDDEN_COUNT,
            NN_HIDDEN_COUNT, &seed);
}


void r_network_decode(const R_Network *self,
        const float state[NN_HIDDEN_COUNT], float logits[NN_CLASSES]) {
    nn_affine(NN_CLASSES, NN_HIDDEN_COUNT, self->decoder_weights,
            self->decoder_bias, state, logits);
}


void r_network_logits(const R_Network *self,
        const float input[NN_INPUT_COUNT], float logits[NN_CLASSES]) {
    float encoded[NN_HIDDEN_COUNT];
    float states[2][NN_HIDDEN_COUNT];
    const float *current = encoded;
    nn_hidden(NN_INPUT_COUNT, self->encoder_weights, self->encoder_bias,
            input, encoded);

    for (size_t step = 0; step < NN_STEPS; step++) {
        hidden_step(self, current, encoded, states[step % 2]);
        current = states[step % 2];
    }

    r_network_decode(self, current, logits);
}


void r_network_forward(const R_Network *self,
        const float input[NN_INPUT_COUNT], float output[NN_CLASSES]) {
    float logits[NN_CLASSES];
    float maximum;
    r_network_logits(self, input, logits);
    nn_softmax(logits, output, &maximum);
}


void r_network_trace(const R_Network *self,
        const float input[NN_INPUT_COUNT], NN_Trace *trace) {
    nn_hidden(NN_INPUT_COUNT, self->encoder_weights, self->encoder_bias,
            input, trace->state[0]);

    for (size_t step = 0; step < NN_STEPS; step++) {
        hidden_step(self, trace->state[step], trace->state[0],
                trace->state[step + 1]);
    }

    r_network_decode(self, trace->state[NN_STEPS], trace->logits);
}
