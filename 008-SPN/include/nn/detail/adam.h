/** @file adam.h
 *  @brief Bias-corrected Adam on arrays of parameters with fixed coefficients.
 */
#ifndef NN_DETAIL_ADAM_H
#define NN_DETAIL_ADAM_H

#include <math.h>
#include <stddef.h>

typedef struct {
    float first_correction;  /**< Reciprocal of 1 - beta1 raised to step. */
    float second_correction; /**< Reciprocal of 1 - beta2 raised to step. */
    float rate;              /**< Learning rate for this batch. */
    float inverse_count;     /**< Converts the stored gradient sum to a mean. */
} NN_AdamStep;

/** @brief Advance beta powers once, then compute corrections for a batch. */
static inline NN_AdamStep nn_adam_step(float *first_power,
        float *second_power, size_t count, float rate) {
    *first_power *= 0.9f;
    *second_power *= 0.999f;
    return (NN_AdamStep){
        .first_correction = 1.0f / (1.0f - *first_power),
        .second_correction = 1.0f / (1.0f - *second_power),
        .rate = rate,
        .inverse_count = 1.0f / (float)count
    };
}


/** @brief Update disjoint parameter and moment arrays from gradient sums. */
static inline void nn_adam_update(size_t count, float *restrict parameters,
        float *restrict first, float *restrict second,
        const float *restrict gradient, NN_AdamStep step) {
    for (size_t i = 0; i < count; i++) {
        float mean = gradient[i] * step.inverse_count;
        first[i] = 0.9f * first[i] + (1.0f - 0.9f) * mean;
        second[i] = 0.999f * second[i] + (1.0f - 0.999f) * mean * mean;
        float corrected_first = first[i] * step.first_correction;
        float corrected_second = second[i] * step.second_correction;
        parameters[i] -= step.rate * corrected_first
                / (sqrtf(corrected_second) + 1e-8f);
    }
}

#endif
