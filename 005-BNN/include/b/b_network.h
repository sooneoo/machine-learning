/** @file b_network.h
 *  @brief Parameters and inference for the feedforward Bézier network.
 */
#ifndef B_NETWORK_H
#define B_NETWORK_H

#include "ff/ff_network.h"
#include "nn/detail/bezier.h"

/** @brief Owns affine parameters and independent coefficients per neuron. */
typedef struct {
    FF_Network affine;
    float coefficients[NN_ACTIVATIONS][NN_COEFFICIENTS];
} B_Network;

/** @brief States and tanh values needed by the Bézier backward pass. */
typedef struct {
    NN_Trace forward;
    float q[NN_ACTIVATIONS];
} B_Trace;

/** @brief Initialize live caller storage with the paired FF initialization. */
void b_network_init(B_Network *self, uint64_t seed);

/** @brief Write logits for one finite input without retaining a trace. */
void b_network_logits(const B_Network *self,
        const float input[NN_INPUT_COUNT], float logits[NN_CLASSES]);

/** @brief Write softmax probabilities for one finite input. */
void b_network_forward(const B_Network *self,
        const float input[NN_INPUT_COUNT], float output[NN_CLASSES]);

/**
 * @brief Capture one pass for training or observation.
 * @param self Initialized network.
 * @param input Borrowed encoded record.
 * @param trace Caller-owned state and tanh storage.
 * @param affine Optional preactivation buffer with NN_ACTIVATIONS entries.
 */
void b_network_trace(const B_Network *self, const float input[NN_INPUT_COUNT],
        B_Trace *trace, float *affine);

#endif
