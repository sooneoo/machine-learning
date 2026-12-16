/** @file dense.h
 *  @brief Scalar dense operations on contiguous row-major arrays.
 */
#ifndef NN_DETAIL_DENSE_H
#define NN_DETAIL_DENSE_H

#include <math.h>
#include <stddef.h>

#include "nn/detail/random.h"
#include "nn/model.h"

/** @brief Initialize weights uniformly within the Glorot fan-in/out bound. */
static inline void nn_glorot(float *weights, size_t outputs, size_t inputs,
        uint64_t *state) {
    const float limit = sqrtf(6.0f / (float)(inputs + outputs));

    for (size_t i = 0; i < outputs * inputs; i++) {
        float draw = (float)(nn_random_next(state) >> 40) * 0x1p-24f;
        weights[i] = (2.0f * draw - 1.0f) * limit;
    }
}


/** @brief Write one affine transform into an output disjoint from the input. */
static inline void nn_affine(size_t outputs, size_t inputs,
        const float *restrict weights, const float *restrict bias,
        const float *restrict input, float *restrict output) {
    for (size_t j = 0; j < outputs; j++) {
        const float *row = weights + j * inputs;
        float sum = bias[j];

        for (size_t i = 0; i < inputs; i++) {
            sum += row[i] * input[i];
        }

        output[j] = sum;
    }
}


/** @brief Evaluate an affine transform followed by elementwise tanh. */
static inline void nn_hidden(size_t inputs, const float *weights,
        const float *bias, const float *input, float *output) {
    nn_affine(NN_HIDDEN_COUNT, inputs, weights, bias, input, output);

    for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
        output[j] = tanhf(output[j]);
    }
}


/** @brief Apply the conditioned affine transform before any activation. */
static inline void nn_conditioned_affine(const float *w, const float *u,
        const float *bias, const float *state, const float *encoded,
        float *output) {
    nn_affine(NN_HIDDEN_COUNT, NN_HIDDEN_COUNT, w, bias, state, output);

    for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
        float sum = output[j];

        for (size_t i = 0; i < NN_HIDDEN_COUNT; i++) {
            sum += u[j * NN_HIDDEN_COUNT + i] * encoded[i];
        }

        output[j] = sum;
    }
}


/** @brief Apply the conditioned affine transform and elementwise tanh. */
static inline void nn_conditioned(const float *w, const float *u,
        const float *bias, const float *state, const float *encoded,
        float *output) {
    nn_conditioned_affine(w, u, bias, state, encoded, output);

    for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
        output[j] = tanhf(output[j]);
    }
}


/** @brief Return the largest component; ties retain the first index. */
static inline size_t nn_argmax(const float vector[NN_CLASSES]) {
    size_t index = 0;

    for (size_t j = 1; j < NN_CLASSES; j++) {
        if (vector[j] > vector[index]) {
            index = j;
        }
    }

    return index;
}


/**
 * @brief Write softmax probabilities and return the shifted exponential sum.
 * @param logits Finite decoder scores.
 * @param probabilities Output array disjoint from logits.
 * @param maximum Output location for the maximum logit.
 * @return Sum of exponentials after the maximum is subtracted.
 */
static inline float nn_softmax(const float logits[NN_CLASSES],
        float probabilities[NN_CLASSES], float *maximum) {
    *maximum = logits[nn_argmax(logits)];
    float sum = 0.0f;

    for (size_t j = 0; j < NN_CLASSES; j++) {
        probabilities[j] = expf(logits[j] - *maximum);
        sum += probabilities[j];
    }

    const float inverse = 1.0f / sum;

    for (size_t j = 0; j < NN_CLASSES; j++) {
        probabilities[j] *= inverse;
    }

    return sum;
}


/** @brief Score a one-hot target from logits and write its derivative. */
static inline float nn_loss(const float logits[NN_CLASSES],
        const float target[NN_CLASSES], float delta[NN_CLASSES]) {
    float maximum;
    float sum = nn_softmax(logits, delta, &maximum);

    for (size_t j = 0; j < NN_CLASSES; j++) {
        delta[j] -= target[j];
    }

    return (maximum - logits[nn_argmax(target)]) + logf(sum);
}


/** @brief Convert a state gradient in place to the preactivation gradient. */
static inline void nn_tanh_backward(const float state[NN_HIDDEN_COUNT],
        float delta[NN_HIDDEN_COUNT]) {
    for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
        delta[j] *= 1.0f - state[j] * state[j];
    }
}


/** @brief Accumulate a dense parameter gradient and pass it to the input. */
static inline void nn_backprop(size_t outputs, size_t inputs,
        const float *restrict weights, const float *restrict input,
        const float *restrict delta, float *restrict weight_gradient,
        float *restrict bias_gradient, float *restrict previous) {
    for (size_t i = 0; i < inputs; i++) {
        previous[i] = 0.0f;
    }

    for (size_t j = 0; j < outputs; j++) {
        const float value = delta[j];
        const float *row = weights + j * inputs;
        float *gradient = weight_gradient + j * inputs;
        bias_gradient[j] += value;

        for (size_t i = 0; i < inputs; i++) {
            gradient[i] += value * input[i];
            previous[i] += row[i] * value;
        }
    }
}


/** @brief Accumulate the U gradient and its direct contribution to h0. */
static inline void nn_condition_backward(const float *u, const float *encoded,
        const float *delta, float *gradient, float *encoder_delta) {
    for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
        const size_t row = j * NN_HIDDEN_COUNT;

        for (size_t i = 0; i < NN_HIDDEN_COUNT; i++) {
            gradient[row + i] += delta[j] * encoded[i];
            encoder_delta[i] += u[row + i] * delta[j];
        }
    }
}


/** @brief Add the encoder's outer product without computing an input delta. */
static inline void nn_encoder_gradient(const float input[NN_INPUT_COUNT],
        const float delta[NN_HIDDEN_COUNT], float *restrict weight_gradient,
        float bias_gradient[NN_HIDDEN_COUNT]) {
    for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
        const float value = delta[j];
        float *gradient = weight_gradient + j * NN_INPUT_COUNT;
        bias_gradient[j] += value;

        for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
            gradient[i] += value * input[i];
        }
    }
}

#endif
