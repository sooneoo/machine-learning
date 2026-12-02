/** @file main.c
 *  @brief Run the full-batch XOR training variants.
 */

#include <stdio.h>
#include <stdlib.h>

#include "dense/adam.h"
#include "dense/depth_trial.h"
#include "dense/optimizer.h"

static const float xor_inputs[][DENSE_INPUT_COUNT] = {
    {0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}
};
static const float xor_targets[] = {0.0f, 1.0f, 1.0f, 0.0f};
enum { XOR_COUNT = sizeof(xor_targets) / sizeof(*xor_targets) };


/** @brief Train the original ReLU model with half MSE. */
static void run_relu_bgd(void) {
    const unsigned int seed = 42;
    const float lr = 0.1f;
    const size_t epochs = 10;

    srand(seed);
    Optimizer training = optimizer(dense_model());

    printf("XOR ReLU BGD: seed=%u lr=%.3g epochs=%zu\n", seed, lr, epochs);

    for (size_t completed = 0; completed < epochs; completed++) {
        float loss = optimizer_backward(&training, xor_inputs, xor_targets,
                XOR_COUNT);
        printf("completed_epochs=%zu loss=%.9g\n", completed, loss);
        optimizer_update(&training, lr);
    }

    float squared_error = 0.0f;

    for (size_t k = 0; k < XOR_COUNT; k++) {
        float prediction = dense_model_forward(&training.model, xor_inputs[k]);
        float residual = prediction - xor_targets[k];
        squared_error += residual * residual;
        printf("x=(%.0f, %.0f) target=%.0f prediction=%.9g\n",
                xor_inputs[k][0], xor_inputs[k][1], xor_targets[k], prediction);
    }

    printf("completed_epochs=%zu loss=%.9g\n\n", epochs,
            0.5f * squared_error / (float) XOR_COUNT);
}


/** @brief Run a full-batch BCE experiment with a sigmoid output. */
static void run_bce_trial(bool use_second_layer, HiddenActivation activation,
        bool adam, size_t epochs, float lr) {
    const unsigned int seed = 42;
    srand(seed);
    DepthOptimizer training = depth_optimizer(depth_parameters(),
            use_second_layer, activation);
    AdamState state = adam_state();

    printf("hidden_layers=%d hidden=%s optimizer=%s seed=%u "
            "lr=%.3g epochs=%zu\n",
            use_second_layer ? 2 : 1,
            activation == HIDDEN_RELU ? "relu" : "sigmoid",
            adam ? "adam" : "bgd", seed, lr, epochs);

    for (size_t epoch = 0; epoch < epochs; epoch++) {
        DepthLoss loss = depth_backward(&training, xor_inputs, xor_targets,
                XOR_COUNT);
        printf("completed_epochs=%zu half_mse=%.9g bce=%.9g\n",
                epoch, loss.half_mse, loss.bce);
        if (adam) {
            adam_update(&state, &training.model.shared,
                    &training.gradient.shared, lr);
        } else {
            depth_update(&training, lr);
        }
    }

    DepthLoss loss = depth_backward(&training, xor_inputs, xor_targets,
            XOR_COUNT);
    printf("completed_epochs=%zu half_mse=%.9g bce=%.9g\n",
            epochs, loss.half_mse, loss.bce);

    for (size_t k = 0; k < XOR_COUNT; k++) {
        float prediction = depth_forward(&training, xor_inputs[k]);
        printf("x=(%.0f, %.0f) target=%.0f prediction=%.9g\n",
                xor_inputs[k][0], xor_inputs[k][1], xor_targets[k], prediction);
    }

    putchar('\n');
}


static void run_sigmoid_bgd(bool use_second_layer) {
    const size_t epochs = 100;
    const float lr = 0.1f;
    run_bce_trial(use_second_layer, HIDDEN_SIGMOID, false, epochs, lr);
}


static void run_sigmoid_adam(void) {
    run_bce_trial(false, HIDDEN_SIGMOID, true, 1000, 0.1f);
}


static void run_relu_adam(void) {
    run_bce_trial(false, HIDDEN_RELU, true, 1000, 0.1f);
}


int main(void) {
    enum {
        RELU_BGD,
        SIGMOID_BGD,
        SIGMOID_TWO_LAYERS_BGD,
        SIGMOID_ADAM,
        RELU_ADAM
    } experiment = RELU_ADAM;

    switch (experiment) {
        case RELU_BGD:
            run_relu_bgd();
            break;
        case SIGMOID_BGD:
            run_sigmoid_bgd(false);
            break;
        case SIGMOID_TWO_LAYERS_BGD:
            run_sigmoid_bgd(true);
            break;
        case SIGMOID_ADAM:
            run_sigmoid_adam();
            break;
        case RELU_ADAM:
            run_relu_adam();
            break;
    }

    return EXIT_SUCCESS;
}
