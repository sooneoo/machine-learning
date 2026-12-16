/** @file model.h
 *  @brief Dimensions and captured activations shared by the two variants.
 */
#ifndef NN_MODEL_H
#define NN_MODEL_H

#include "dataset/dataset.h"

#ifndef NN_DEPTH
#define NN_DEPTH 4
#endif

#ifndef NN_WIDTH
#define NN_WIDTH 16
#endif

enum { NN_HIDDEN_COUNT = NN_WIDTH, NN_STEPS = NN_DEPTH,
    NN_ACTIVATIONS = (NN_DEPTH + 1) * NN_WIDTH };

/** @brief All states for one training or diagnostic forward pass. */
typedef struct {
    float state[NN_STEPS + 1][NN_HIDDEN_COUNT]; /**< Encoder and states. */
    float logits[NN_CLASSES]; /**< Final decoder scores. */
} NN_Trace;

#endif
