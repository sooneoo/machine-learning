/** @file pbn_network.c
 *  @brief Dense affine layers with independent cubic Bernstein activations.
 */
#include <string.h>

#include "pbn/pbn_network.h"
#include "nn/detail/dense.h"


void pbn_network_init(PBN_Network *self, uint64_t seed, bool mild_cubic) {
    ff_network_init(&self->affine, seed);

    for (size_t i = 0; i < NN_ACTIVATIONS; i++) {
        self->coefficients[i][0] = 0.0f;
        self->coefficients[i][1] = 1.0f / 3.0f;
        self->coefficients[i][2] = 2.0f / 3.0f;
        self->coefficients[i][3] = mild_cubic ? 0.99f : 1.0f;
    }
}


/** @brief Transform a layer in place, optionally retaining preactivations. */
static void activate(const PBN_Network *self, size_t layer, float *state,
        float *z) {
    for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
        float value = state[j];
        state[j] = pbn_activation(value,
                self->coefficients[layer * NN_HIDDEN_COUNT + j]);

        if (z != NULL) {
            z[j] = value;
        }
    }
}


void pbn_network_logits(const PBN_Network *self,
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


void pbn_network_forward(const PBN_Network *self,
        const float input[NN_INPUT_COUNT], float output[NN_CLASSES]) {
    float logits[NN_CLASSES];
    float maximum;
    pbn_network_logits(self, input, logits);
    nn_softmax(logits, output, &maximum);
}


void pbn_network_trace(const PBN_Network *self,
        const float input[NN_INPUT_COUNT], PBN_Trace *trace) {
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

        activate(self, k, next, trace->z + k * NN_HIDDEN_COUNT);
    }

    ff_network_decode(model, trace->forward.state[NN_STEPS],
            trace->forward.logits);
}


bool pbn_network_finite(const PBN_Network *self) {
    _Static_assert(sizeof(PBN_Network) == sizeof(FF_Network)
            + NN_ACTIVATIONS * NN_COEFFICIENTS * sizeof(float),
            "Use packed float parameter storage");
    const unsigned char *bytes = (const unsigned char *)self;

    for (size_t i = 0; i < sizeof(*self) / sizeof(float); i++) {
        float value;
        memcpy(&value, bytes + i * sizeof(float), sizeof(value));

        if (!isfinite(value)) {
            return false;
        }
    }

    return true;
}
