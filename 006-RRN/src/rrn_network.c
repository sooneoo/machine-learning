/** @file rrn_network.c */
#include "rrn/rrn_network.h"
#include "nn/detail/dense.h"


void rrn_network_init(RRN_Network *network, RRN_Router *router, uint64_t seed) {
    *network = (RRN_Network){0};
    nn_glorot(network->wx, NN_CLASSES, NN_INPUT_COUNT, &seed);
    nn_glorot(network->wh, NN_CLASSES, NN_CLASSES, &seed);

    for (size_t i = 0; i < NN_CLASSES * NN_CLASSES; i++) {
        network->wh[i] *= 0.25f;
    }

    if (router != NULL) {
        *router = (RRN_Router){0};
        nn_glorot(router->w, 1, NN_CLASSES, &seed);
    }
}


void rrn_step(const RRN_Network *network, const float x[NN_INPUT_COUNT],
        const float previous[NN_CLASSES], float output[NN_CLASSES]) {
    nn_affine(NN_CLASSES, NN_INPUT_COUNT, network->wx, network->b, x, output);

    if (previous != NULL) {
        for (size_t j = 0; j < NN_CLASSES; j++) {
            float sum = output[j];

            for (size_t i = 0; i < NN_CLASSES; i++) {
                sum += network->wh[j * NN_CLASSES + i] * previous[i];
            }

            output[j] = sum;
        }
    }
}


float rrn_score(const RRN_Router *router, const float logits[NN_CLASSES]) {
    float score;

    nn_affine(1, NN_CLASSES, router->w, &router->b, logits, &score);
    return score;
}


RRN_Result rrn_infer(const RRN_Network *network, const RRN_Router *router,
        const float input[NN_INPUT_COUNT], size_t limit) {
    float state[2][NN_CLASSES];
    const float *previous = NULL;
    RRN_Result result = {0};

    for (size_t t = 0; t < limit; t++) {
        float *current = state[t % 2];
        rrn_step(network, input, previous, current);
        previous = current;
        result.steps++;

        if (router != NULL && result.steps < limit) {
            result.router_calls++;

            if (rrn_score(router, current) >= 0.0f) {
                result.stopped_by_router = true;
                break;
            }
        }
    }

    for (size_t i = 0; i < NN_CLASSES; i++) {
        result.logits[i] = previous[i];
    }

    return result;
}
