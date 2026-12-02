/** @file adam.h
 *  @brief Adam update state for the fixed 2-to-2-to-1 network.
 */

#ifndef DENSE_ADAM_H
#define DENSE_ADAM_H

#include "dense/dense_model.h"

/** @brief Training-only moments and beta powers for bias correction. */
typedef struct {
    DenseModel first_moment;
    DenseModel second_moment;
    float beta1_power;
    float beta2_power;
} AdamState;

/**
 * @brief Initialize zero moments and beta powers for step zero.
 * @return Fresh state for one training run.
 */
AdamState adam_state(void);

/**
 * @brief Apply one Adam step to all weights and biases of the model.
 * @param self Adam state for the supplied model and its training history.
 * @param model Live network parameters to update.
 * @param gradient Mean gradient of one full batch on the current parameters.
 * @param lr Finite learning rate.
 */
void adam_update(AdamState *self, DenseModel *model,
        const DenseModel *gradient, float lr);

#endif
