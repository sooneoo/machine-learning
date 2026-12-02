/** @file main.c
 *  @brief Run the first full-batch XOR training experiment.
 */

#include <stdio.h>
#include <stdlib.h>

#include "dense/optimizer.h"

/** @brief Train on the XOR truth table and report the raw predictions. */
static void run_xor_experiment(void) {
    const unsigned int seed = 42;
    const float lr = 0.1f;
    const size_t epochs = 10;
    const float inputs[][DENSE_INPUT_COUNT] = {
        {0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}
    };
    const float targets[] = {0.0f, 1.0f, 1.0f, 0.0f};
    const size_t count = sizeof(inputs) / sizeof(inputs[0]);

    srand(seed);
    Optimizer training = optimizer(dense_model());

    printf("XOR BGD: seed=%u lr=%.3g epochs=%zu\n", seed, lr, epochs);

    for (size_t completed = 0; completed < epochs; completed++) {
        float loss = optimizer_backward(&training, inputs, targets, count);
        printf("completed_epochs=%zu loss=%.9g\n", completed, loss);
        optimizer_update(&training, lr);
    }

    float squared_error = 0.0f;

    for (size_t k = 0; k < count; k++) {
        float prediction = dense_model_forward(&training.model, inputs[k]);
        float residual = prediction - targets[k];
        squared_error += residual * residual;
        printf("x=(%.0f, %.0f) target=%.0f prediction=%.9g\n",
                inputs[k][0], inputs[k][1], targets[k], prediction);
    }

    printf("completed_epochs=%zu loss=%.9g\n\n", epochs,
            0.5f * squared_error / (float) count);
}


int main(void) {
    run_xor_experiment();
    return 0;
}
