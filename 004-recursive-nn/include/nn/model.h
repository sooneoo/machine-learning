/** @file model.h
 *  @brief Dimensions and captured activations shared by the two variants.
 */
#ifndef NN_MODEL_H
#define NN_MODEL_H

#include "dataset/dataset.h"

enum { NN_HIDDEN_COUNT = 64, NN_STEPS = 4 };

/** @brief All states for one training or diagnostic forward pass. */
typedef struct {
    float state[NN_STEPS + 1][NN_HIDDEN_COUNT]; /**< Encoder then four steps. */
    float logits[NN_NODES];                    /**< Final decoder scores. */
} NN_Trace;

#endif
