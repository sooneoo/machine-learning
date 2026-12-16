/** @file bezier.h
 *  @brief Cubic Bernstein activation and its FP32 derivatives.
 */
#ifndef NN_DETAIL_BEZIER_H
#define NN_DETAIL_BEZIER_H

#include <math.h>

enum { NN_COEFFICIENTS = 4 };

/** @brief Compute cubic basis terms for t in [0,1]. */
static inline void nn_bernstein(float t, float beta[NN_COEFFICIENTS]) {
    const float u = 1.0f - t;
    const float uu = u * u;
    const float tt = t * t;
    beta[0] = uu * u;
    beta[1] = 3.0f * uu * t;
    beta[2] = 3.0f * u * tt;
    beta[3] = tt * t;
}


/** @brief Evaluate the activation given the already computed tanh(a). */
static inline float nn_bezier(float q, const float c[NN_COEFFICIENTS]) {
    float beta[NN_COEFFICIENTS];
    nn_bernstein((q + 1.0f) * 0.5f, beta);
    return c[0] * beta[0] + c[1] * beta[1]
            + c[2] * beta[2] + c[3] * beta[3];
}


/** @brief Differentiate h with respect to the affine preactivation a. */
static inline float nn_bezier_slope(float q, const float c[NN_COEFFICIENTS]) {
    const float t = (q + 1.0f) * 0.5f;
    const float u = 1.0f - t;
    const float derivative = 3.0f * ((c[1] - c[0]) * u * u
            + 2.0f * (c[2] - c[1]) * u * t + (c[3] - c[2]) * t * t);
    return derivative * 0.5f * (1.0f - q * q);
}

#endif
