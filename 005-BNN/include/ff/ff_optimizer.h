/** @file ff_optimizer.h
 *  @brief Batch gradient evaluation and Adam for the ff model.
 */
#ifndef FF_OPTIMIZER_H
#define FF_OPTIMIZER_H

#include <stddef.h>

#include "ff/ff_network.h"

/** @brief Owns model, current gradient sums, and Adam state. */
typedef struct {
    FF_Network model;
    FF_Network gradient;
    FF_Network first;
    FF_Network second;
    float first_power;
    float second_power;
    size_t count;
} FF_Optimizer;

/** @brief Initialize caller storage in place.
 *  @param self Writable optimizer.
 *  @param seed Local stream seed for the network.
 */
void ff_optimizer_init(FF_Optimizer *self, uint64_t seed);

/** @brief Replace gradient sums using count records and unchanged parameters.
 *  @param self Live initialized optimizer.
 *  @param dataset Live dataset; consumes count records.
 *  @param count Positive batch size.
 *  @return Mean categorical cross-entropy before the update.
 */
double ff_optimizer_backward(FF_Optimizer *self, Dataset *dataset,
        size_t count);

/** @brief Accumulate gradients for a fixed batch of count valid records. */
double ff_optimizer_fixed(FF_Optimizer *self,
        const Dataset_Record *records, size_t count);

/** @brief Apply Adam once using a previously evaluated, unconsumed batch.
 *  @param self Live optimizer immediately after a successful backward pass.
 *  @param rate Finite positive learning rate.
 */
void ff_optimizer_update(FF_Optimizer *self, float rate);

#endif
