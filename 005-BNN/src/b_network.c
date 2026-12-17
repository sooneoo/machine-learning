/** @file b_network.c
 *  @brief Dense affine layers with independent cubic Bernstein activations.
 */
#include "b/b_network.h"
#include "nn/detail/dense.h"


void b_network_init(B_Network *self, uint64_t seed) {
    ff_network_init(&self->affine, seed);

    for (size_t i = 0; i < NN_ACTIVATIONS; i++) {
        self->coefficients[i][0] = -1.0f;
        self->coefficients[i][1] = -1.0f / 3.0f;
        self->coefficients[i][2] = 1.0f / 3.0f;
        self->coefficients[i][3] = 1.0f;
    }
}


/** @brief Transform a layer in place, optionally retaining tanh values. */
static void activate(const B_Network *self, size_t layer, float *state,
        float *q) {
    for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
        float value = tanhf(state[j]);
        state[j] = nn_bezier(value,
                self->coefficients[layer * NN_HIDDEN_COUNT + j]);

        if (q != NULL) {
            q[j] = value;
        }
    }
}


void b_network_logits(const B_Network *self,
        const float input[NN_INPUT_COUNT], float logits[NN_CLASSES]) {
    const FF_Network *model = &self->affine;
    float encoded[NN_HIDDEN_COUNT];
    const float *current = encoded;
    nn_affine(NN_HIDDEN_COUNT, NN_INPUT_COUNT, model->encoder_weights,
            model->encoder_bias, input, encoded);
    activate(self, 0, encoded, NULL);

#if NN_DEPTH > 0
    float states[2][NN_HIDDEN_COUNT];

    for (size_t k = 0; k < NN_STEPS; k++) {
        float *next = states[k % 2];
        nn_conditioned_affine(model->hidden_weights[k], model->input_weights[k],
                model->hidden_bias[k], current, encoded, next);
        activate(self, k + 1, next, NULL);
        current = next;
    }

#endif
    ff_network_decode(model, current, logits);
}


void b_network_forward(const B_Network *self,
        const float input[NN_INPUT_COUNT], float output[NN_CLASSES]) {
    float logits[NN_CLASSES];
    float maximum;
    b_network_logits(self, input, logits);
    nn_softmax(logits, output, &maximum);
}


void b_network_trace(const B_Network *self, const float input[NN_INPUT_COUNT],
        B_Trace *trace, float *affine) {
    const FF_Network *model = &self->affine;

    for (size_t k = 0; k <= NN_STEPS; k++) {
        float *next = trace->forward.state[k];

        if (k == 0) {
            nn_affine(NN_HIDDEN_COUNT, NN_INPUT_COUNT, model->encoder_weights,
                    model->encoder_bias, input, next);
        }
#if NN_DEPTH > 0
        else {
            nn_conditioned_affine(model->hidden_weights[k - 1],
                    model->input_weights[k - 1], model->hidden_bias[k - 1],
                    trace->forward.state[k - 1], trace->forward.state[0], next);
        }
#endif

        size_t offset = k * NN_HIDDEN_COUNT;

        if (affine != NULL) {
            for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
                affine[offset + j] = next[j];
            }
        }

        activate(self, k, next, trace->q + offset);
    }

    ff_network_decode(model, trace->forward.state[NN_STEPS],
            trace->forward.logits);
}
