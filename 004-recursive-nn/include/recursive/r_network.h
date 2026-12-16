/** @file r_network.h
 *  @brief Parameters and inference for the recurrent model.
 */
#ifndef R_NETWORK_H
#define R_NETWORK_H

#include "nn/model.h"

/** @brief Owned parameters; matrices are flat, in row-major order. */
typedef struct {
    float encoder_weights[NN_HIDDEN_COUNT * NN_INPUT_COUNT];
    float encoder_bias[NN_HIDDEN_COUNT];
    float hidden_weights[NN_HIDDEN_COUNT * NN_HIDDEN_COUNT];
    float input_weights[NN_HIDDEN_COUNT * NN_HIDDEN_COUNT];
    float hidden_bias[NN_HIDDEN_COUNT];
    float decoder_weights[NN_CLASSES * NN_HIDDEN_COUNT];
    float decoder_bias[NN_CLASSES];
} R_Network;

/** @brief Initialize live caller storage with Glorot weights and zero biases.
 *  @param self Writable network.
 *  @param seed Local stream seed for model initialization.
 */
void r_network_init(R_Network *self, uint64_t seed);

/** @brief Evaluate a finite encoded input using two alternating state buffers.
 *  @param self Initialized network.
 *  @param input Borrowed encoded record input.
 *  @param logits Caller-owned output array.
 */
void r_network_logits(const R_Network *self,
        const float input[NN_INPUT_COUNT], float logits[NN_CLASSES]);

/** @brief Predict probabilities for one encoded record.
 *  @param self Initialized network.
 *  @param input Borrowed encoded record input.
 *  @param output Caller-owned probability array.
 */
void r_network_forward(const R_Network *self,
        const float input[NN_INPUT_COUNT], float output[NN_CLASSES]);

/** @brief Evaluate one input and capture the five states and final logits.
 *  @param self Initialized network.
 *  @param input Borrowed encoded record input.
 *  @param trace Writable caller-owned storage for this sample.
 */
void r_network_trace(const R_Network *self,
        const float input[NN_INPUT_COUNT], NN_Trace *trace);

/** @brief Apply the trained output decoder to a supplied state.
 *  @param self Initialized network.
 *  @param state Finite hidden vector of this model.
 *  @param logits Caller-owned score array disjoint from state.
 */
void r_network_decode(const R_Network *self,
        const float state[NN_HIDDEN_COUNT], float logits[NN_CLASSES]);

#endif
