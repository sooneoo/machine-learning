/** @file depth_main.c
 *  @brief Compare two network depths under identical XOR training conditions.
 */

#include <stdio.h>
#include <stdlib.h>

#include "dense/depth_trial.h"

static void run_depth(DepthParameters model, bool use_second_layer) {
    const float inputs[][DENSE_INPUT_COUNT] = {
        {0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}
    };
    const float targets[] = {0.0f, 1.0f, 1.0f, 0.0f};
    const size_t count = sizeof(targets) / sizeof(*targets);
    const size_t epochs = 100;
    const float lr = 0.1f;
    DepthOptimizer training = depth_optimizer(model, use_second_layer);

    printf("hidden_layers=%d seed=42 lr=%.3g epochs=%zu\n",
            use_second_layer ? 2 : 1, lr, epochs);

    for (size_t epoch = 0; epoch < epochs; epoch++) {
        DepthLoss loss = depth_backward(&training, inputs, targets, count);
        printf("completed_epochs=%zu half_mse=%.9g bce=%.9g\n",
                epoch, loss.half_mse, loss.bce);
        depth_update(&training, lr);
    }

    DepthLoss loss = depth_backward(&training, inputs, targets, count);
    printf("completed_epochs=%zu half_mse=%.9g bce=%.9g\n",
            epochs, loss.half_mse, loss.bce);

    for (size_t k = 0; k < count; k++) {
        float prediction = depth_forward(&training, inputs[k]);
        printf("x=(%.0f, %.0f) target=%.0f prediction=%.9g\n",
                inputs[k][0], inputs[k][1], targets[k], prediction);
    }

    putchar('\n');
}


int main(void) {
    srand(42);
    DepthParameters model = depth_parameters();
    run_depth(model, false);
    run_depth(model, true);
    return 0;
}
