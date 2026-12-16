/** @file r_optimizer.h
 *  @brief Batch gradient evaluation and Adam for the recursive model.
 */
#ifndef R_OPTIMIZER_H
#define R_OPTIMIZER_H

#include <stddef.h>

#include "recursive/r_network.h"

/** @brief Owns model, current gradient sums, and Adam state. */
typedef struct {
    R_Network model;
    R_Network gradient;
    R_Network first;
    R_Network second;
    float first_power;
    float second_power;
    size_t count;
} R_Optimizer;

/** @brief Initialize caller storage in place.
 *  @param self Writable optimizer.
 *  @param seed Local stream seed for the network.
 */
void r_optimizer_init(R_Optimizer *self, uint64_t seed);

/** @brief Replace gradient sums using count records and unchanged parameters.
 *  @param self Live initialized optimizer.
 *  @param dataset Live dataset; consumes count records.
 *  @param count Positive batch size.
 *  @return Mean categorical cross-entropy before the update.
 */
double r_optimizer_backward(R_Optimizer *self, Dataset *dataset,
        size_t count);

/** @brief Accumulate gradients for a fixed batch of count valid records. */
double r_optimizer_fixed(R_Optimizer *self,
        const Dataset_Record *records, size_t count);

/** @brief Apply Adam once using a previously evaluated, unconsumed batch.
 *  @param self Live optimizer immediately after a successful backward pass.
 *  @param rate Finite positive learning rate.
 */
void r_optimizer_update(R_Optimizer *self, float rate);

#endif
