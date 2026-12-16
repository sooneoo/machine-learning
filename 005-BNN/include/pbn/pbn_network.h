/** @file pbn_network.h
 *  @brief Unbounded cubic Bernstein feedforward network.
 */
#ifndef PBN_NETWORK_H
#define PBN_NETWORK_H

#include "ff/ff_network.h"
#include "nn/detail/bezier.h"

/** @brief Affine layers and independent Bernstein coefficients. */
typedef struct {
    FF_Network affine;
    float coefficients[NN_ACTIVATIONS][NN_COEFFICIENTS];
} PBN_Network;

/** @brief Caller-owned activations, logits, and raw preactivations. */
typedef struct {
    NN_Trace forward;
    float z[NN_ACTIVATIONS];
} PBN_Trace;

/** @brief Initialize paired weights and identity or mild cubic coefficients. */
void pbn_network_init(PBN_Network *self, uint64_t seed, bool mild_cubic);

/** @brief Evaluate the Bernstein polynomial on the entire real line. */
static inline float pbn_activation(float z, const float c[NN_COEFFICIENTS]) {
    float basis[NN_COEFFICIENTS];
    nn_bernstein(z, basis);
    return c[0] * basis[0] + c[1] * basis[1] + c[2] * basis[2]
            + c[3] * basis[3];
}


/** @brief Differentiate the polynomial with respect to the preactivation. */
static inline float pbn_slope(float z, const float c[NN_COEFFICIENTS]) {
    float u = 1.0f - z;
    return 3.0f * ((c[1] - c[0]) * u * u
            + 2.0f * (c[2] - c[1]) * u * z + (c[3] - c[2]) * z * z);
}


/** @brief Convert to diagnostic power coefficients in caller-owned storage. */
static inline void pbn_power(const float c[NN_COEFFICIENTS],
        float a[NN_COEFFICIENTS]) {
    a[0] = c[0];
    a[1] = 3.0f * (c[1] - c[0]);
    a[2] = 3.0f * (c[0] - 2.0f * c[1] + c[2]);
    a[3] = -c[0] + 3.0f * c[1] - 3.0f * c[2] + c[3];
}

/** @brief Evaluate logits with initialized model and disjoint live buffers. */
void pbn_network_logits(const PBN_Network *self,
        const float input[NN_INPUT_COUNT], float logits[NN_CLASSES]);

/** @brief Evaluate classification probabilities with finite logits. */
void pbn_network_forward(const PBN_Network *self,
        const float input[NN_INPUT_COUNT], float output[NN_CLASSES]);

/** @brief Evaluate and retain the training state for one sample. */
void pbn_network_trace(const PBN_Network *self,
        const float input[NN_INPUT_COUNT], PBN_Trace *trace);

/** @brief Inspect all FP32 parameters in the packed model. */
bool pbn_network_finite(const PBN_Network *self);

#endif
