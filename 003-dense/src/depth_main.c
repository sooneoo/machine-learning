/** @file depth_main.c
 *  @brief Compare network depths and update methods on XOR.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dense/adam.h"

#include "dense/depth_trial.h"

static void run_trial(DepthParameters model, bool use_second_layer, bool adam) {
    const float inputs[][DENSE_INPUT_COUNT] = {
        {0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}
    };
    const float targets[] = {0.0f, 1.0f, 1.0f, 0.0f};
    const size_t count = sizeof(targets) / sizeof(*targets);
    const size_t epochs = 100;
    const float lr = 0.1f;
    DepthOptimizer training = depth_optimizer(model, use_second_layer);

    AdamState state = adam_state();

    printf("hidden_layers=%d optimizer=%s seed=42 lr=%.3g epochs=%zu\n",
            use_second_layer ? 2 : 1, adam ? "adam" : "bgd", lr, epochs);

    for (size_t epoch = 0; epoch < epochs; epoch++) {
        DepthLoss loss = depth_backward(&training, inputs, targets, count);
        printf("completed_epochs=%zu half_mse=%.9g bce=%.9g\n",
                epoch, loss.half_mse, loss.bce);
        if (adam) {
            adam_update(&state, &training.model.shared,
                    &training.gradient.shared, lr);
        } else {
            depth_update(&training, lr);
        }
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


int main(int argc, char **argv) {
    bool compare_adam = argc == 2 && strcmp(argv[1], "--adam") == 0;

    if (argc != 1 && !compare_adam) {
        fputs("Usage: dense_depth [--adam]\n", stderr);
        return EXIT_FAILURE;
    }

    srand(42);
    DepthParameters model = depth_parameters();
    run_trial(model, false, false);
    run_trial(model, !compare_adam, compare_adam);
    return EXIT_SUCCESS;
}
