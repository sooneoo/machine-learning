#include <math.h>
#include <stdlib.h>

#include "dense/adam.h"
#include "dense/depth_trial.h"
#include "dense/optimizer.h"
#include "unit/unit.h"

static const float xor_inputs[][DENSE_INPUT_COUNT] = {
    {0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}
};
static const float xor_targets[] = {0.0f, 1.0f, 1.0f, 0.0f};
enum { XOR_COUNT = sizeof(xor_inputs) / sizeof(xor_inputs[0]) };


static bool seeded_model(char *error, size_t error_size) {
    srand(42);
    DenseModel first = dense_model();
    srand(42);
    DenseModel second = dense_model();

    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        for (size_t i = 0; i < DENSE_INPUT_COUNT; i++) {
            float weight = first.hidden_weights[j][i];
            TEST_ASSERT(weight == second.hidden_weights[j][i]
                    && weight >= 0.0f && weight <= 1.0f, "hidden weight");
        }

        float bias = first.hidden_biases[j];
        float weight = first.output_weights[0][j];
        TEST_ASSERT(bias == second.hidden_biases[j]
                && bias >= 0.0f && bias <= 1.0f, "hidden bias");
        TEST_ASSERT(weight == second.output_weights[0][j]
                && weight >= 0.0f && weight <= 1.0f, "output weight");
    }

    float bias = first.output_biases[0];
    TEST_ASSERT(bias == second.output_biases[0] && bias >= 0.0f && bias <= 1.0f,
            "output bias");
    return true;
}


static bool exact_xor(char *error, size_t error_size) {
    DenseModel model = {
        .hidden_weights = {{1.0f, 1.0f}, {1.0f, 1.0f}},
        .hidden_biases = {0.0f, -1.0f},
        .output_weights = {{1.0f, -2.0f}}
    };

    for (size_t k = 0; k < XOR_COUNT; k++) {
        float prediction = dense_model_forward(&model, xor_inputs[k]);
        TEST_ASSERT_MSG(prediction == xor_targets[k],
                "row %zu: expected %g, got %g", k, xor_targets[k], prediction);
    }

    Optimizer training = optimizer(model);
    float loss = optimizer_backward(&training, xor_inputs, xor_targets,
            XOR_COUNT);
    TEST_ASSERT(loss == 0.0f, "training forward must also predict exact XOR");
    return true;
}


static float xor_loss(const DenseModel *model) {
    float sum = 0.0f;

    for (size_t k = 0; k < XOR_COUNT; k++) {
        float prediction = dense_model_forward(model, xor_inputs[k]);
        float error = prediction - xor_targets[k];
        sum += error * error;
    }

    return sum / (2.0f * XOR_COUNT);
}


static float numerical_gradient(DenseModel *model, float *parameter) {
    float previous = *parameter;
    float step = 0.001f;

    *parameter = previous + step;
    float upper = xor_loss(model);
    *parameter = previous - step;
    float lower = xor_loss(model);
    *parameter = previous;

    return (upper - lower) / (2.0f * step);
}


static bool batch_gradients(char *error, size_t error_size) {
    DenseModel model = {
        .hidden_weights = {{0.3f, 0.5f}, {-0.4f, 0.7f}},
        .hidden_biases = {-0.15f, 0.12f},
        .output_weights = {{0.8f, -0.25f}},
        .output_biases = {0.25f}
    };
    Optimizer training = optimizer(model);
    float loss = optimizer_backward(&training, xor_inputs, xor_targets,
            XOR_COUNT);
    const DenseGradients *g = &training.gradients;
    float *parameters[] = {
        &model.hidden_weights[0][0], &model.hidden_weights[0][1],
        &model.hidden_weights[1][0], &model.hidden_weights[1][1],
        &model.hidden_biases[0], &model.hidden_biases[1],
        &model.output_weights[0][0], &model.output_weights[0][1],
        &model.output_biases[0]
    };
    const float gradient[] = {
        g->hidden_weights[0][0], g->hidden_weights[0][1],
        g->hidden_weights[1][0], g->hidden_weights[1][1],
        g->hidden_biases[0], g->hidden_biases[1],
        g->output_weights[0][0], g->output_weights[0][1],
        g->output_biases[0]
    };

    TEST_ASSERT(fabsf(loss - xor_loss(&model)) < 0.000001f, "half batch MSE");

    for (size_t i = 0; i < sizeof(gradient) / sizeof(gradient[0]); i++) {
        float estimate = numerical_gradient(&model, parameters[i]);
        TEST_ASSERT_MSG(fabsf(estimate - gradient[i]) < 0.0001f,
                "gradient %zu: expected approximately %g, got %g",
                i, estimate, gradient[i]);
    }

    return true;
}


static bool relu_at_zero(char *error, size_t error_size) {
    const float inputs[][DENSE_INPUT_COUNT] = {{1.0f, 0.0f}};
    const float targets[] = {1.0f};
    Optimizer training = optimizer((DenseModel) {
        .hidden_weights = {{1.0f, 0.0f}, {0.5f, 0.0f}},
        .hidden_biases = {-1.0f, 0.0f},
        .output_weights = {{2.0f, 1.0f}}
    });

    float loss = optimizer_backward(&training, inputs, targets, 1);
    TEST_ASSERT(loss == 0.125f, "sample loss with one active hidden neuron");
    TEST_ASSERT(training.gradients.hidden_biases[0] == 0.0f,
            "hidden ReLU at 0");
    TEST_ASSERT(training.gradients.hidden_biases[1] == -0.5f,
            "active hidden bias");

    training.model.output_biases[0] = -0.5f;
    loss = optimizer_backward(&training, inputs, targets, 1);
    TEST_ASSERT(loss == 0.5f, "sample loss with output ReLU at zero");
    TEST_ASSERT(training.gradients.output_biases[0] == 0.0f,
            "output ReLU at 0");
    TEST_ASSERT(training.gradients.output_weights[0][1] == 0.0f,
            "output at zero must clear previous nonzero weight gradient");
    TEST_ASSERT(training.gradients.hidden_biases[1] == 0.0f,
            "output at zero must clear previous nonzero hidden gradient");
    return true;
}


static bool update_owned_model(char *error, size_t error_size) {
    const float inputs[][DENSE_INPUT_COUNT] = {{1.0f, 1.0f}};
    const float targets[] = {0.0f};
    DenseModel model = {
        .hidden_weights = {{0.25f, 0.25f}, {0.25f, 0.25f}},
        .output_weights = {{0.5f, 0.5f}},
        .output_biases = {0.5f}
    };
    Optimizer training = optimizer(model);

    optimizer_update(&training, 0.25f);
    float loss = optimizer_backward(&training, inputs, targets, 1);
    TEST_ASSERT(loss == 0.5f, "update before backward changed prediction");
    TEST_ASSERT(dense_model_forward(&training.model, inputs[0]) == 1.0f,
            "backward must preserve the prediction");

    optimizer_update(&training, 0.25f);

    for (size_t j = 0; j < DENSE_HIDDEN_COUNT; j++) {
        for (size_t i = 0; i < DENSE_INPUT_COUNT; i++) {
            TEST_ASSERT(training.model.hidden_weights[j][i] == 0.125f,
                    "hidden weight descent step");
        }

        TEST_ASSERT(training.model.hidden_biases[j] == -0.125f,
                "hidden bias descent step");
        TEST_ASSERT(training.model.output_weights[0][j] == 0.375f,
                "output weight descent step");
    }

    TEST_ASSERT(training.model.output_biases[0] == 0.25f,
            "output bias descent step");
    TEST_ASSERT(dense_model_forward(&model, inputs[0]) == 1.0f,
            "descent changed the original model");
    return true;
}


static float measure_depth_bce(const DepthOptimizer *self) {
    float sum = 0.0f;

    for (size_t k = 0; k < XOR_COUNT; k++) {
        float p = depth_forward(self, xor_inputs[k]);
        sum -= xor_targets[k] == 1.0f ? logf(p) : log1pf(-p);
    }

    return sum / (float) XOR_COUNT;
}


static void collect_depth_parameters(DepthParameters *model, float *out[15]) {
    DenseModel *shared = &model->shared;
    float *entries[] = {
        &shared->hidden_weights[0][0], &shared->hidden_weights[0][1],
        &shared->hidden_weights[1][0], &shared->hidden_weights[1][1],
        &shared->hidden_biases[0], &shared->hidden_biases[1],
        &shared->output_weights[0][0], &shared->output_weights[0][1],
        &shared->output_biases[0],
        &model->second_weights[0][0], &model->second_weights[0][1],
        &model->second_weights[1][0], &model->second_weights[1][1],
        &model->second_biases[0], &model->second_biases[1]
    };

    for (size_t i = 0; i < sizeof(entries) / sizeof(*entries); i++) {
        out[i] = entries[i];
    }
}


static bool leaky_relu_negative_branch(char *error, size_t error_size) {
    const float inputs[][DENSE_INPUT_COUNT] = {{0.0f, 0.0f}};
    const float targets[] = {1.0f};
    const DepthParameters initial = {
        .shared = {
            .hidden_biases = {-2.0f, 0.0f},
            .output_weights = {{1.0f, 1.0f}}
        }
    };
    DepthOptimizer relu = depth_optimizer(initial, false, HIDDEN_RELU);
    DepthOptimizer leaky = depth_optimizer(initial, false, HIDDEN_LEAKY_RELU);
    depth_backward(&relu, inputs, targets, 1);
    depth_backward(&leaky, inputs, targets, 1);

    float prediction = depth_forward(&leaky, inputs[0]);
    float expected = 1.0f / (1.0f + expf(0.02f));
    float gradient = 0.01f * (prediction - targets[0]);
    TEST_ASSERT(fabsf(prediction - expected) < 0.000001f,
            "negative ReLU input must be scaled by the leak");
    TEST_ASSERT(relu.gradient.shared.hidden_biases[0] == 0.0f,
            "ReLU must block gradients on negative inputs");
    TEST_ASSERT(fabsf(leaky.gradient.shared.hidden_biases[0] - gradient)
            < 0.000001f, "Leaky ReLU must pass gradients on negative inputs");
    TEST_ASSERT(fabsf(leaky.gradient.shared.hidden_biases[1] - gradient)
            < 0.000001f, "the optimizer must choose the left slope at zero");
    return true;
}


static bool depth_gradients(char *error, size_t error_size) {
    DepthParameters initial = {
        .shared = {
            .hidden_weights = {{0.5f, 0.1f}, {-0.2f, 0.7f}},
            .hidden_biases = {0.05f, -0.3f},
            .output_weights = {{1.1f, -0.4f}},
            .output_biases = {0.2f}
        },
        .second_weights = {{0.6f, -0.7f}, {0.9f, 0.1f}},
        .second_biases = {0.4f, -0.5f}
    };

    const struct {
        bool use_second_layer;
        HiddenActivation activation;
    } cases[] = {
        {false, HIDDEN_SIGMOID},
        {true, HIDDEN_SIGMOID},
        {false, HIDDEN_RELU},
        {false, HIDDEN_LEAKY_RELU}
    };

    for (size_t k = 0; k < sizeof(cases) / sizeof(*cases); k++) {
        DepthOptimizer training = depth_optimizer(initial,
                cases[k].use_second_layer, cases[k].activation);
        DepthLoss loss = depth_backward(&training, xor_inputs, xor_targets,
                XOR_COUNT);
        float *params[15];
        float *grad[15];
        float expected[15];

        collect_depth_parameters(&training.model, params);
        collect_depth_parameters(&training.gradient, grad);
        TEST_ASSERT(fabsf(loss.bce - measure_depth_bce(&training)) < 0.000001f,
                "loss from logits must match BCE from sigmoid predictions");

        for (size_t i = 0; i < sizeof(params) / sizeof(*params); i++) {
            float original = *params[i];
            *params[i] = original + 0.01f;
            float upper = measure_depth_bce(&training);
            *params[i] = original - 0.01f;
            float lower = measure_depth_bce(&training);
            *params[i] = original;

            float numeric = (upper - lower) / 0.02f;
            TEST_ASSERT_MSG(fabsf(numeric - *grad[i]) < 0.00001f,
                    "case %zu parameter %zu: expected %g, got %g",
                    k, i, numeric, *grad[i]);
            expected[i] = original - 0.1f * numeric;
        }

        depth_update(&training, 0.1f);

        for (size_t i = 0; i < sizeof(params) / sizeof(*params); i++) {
            TEST_ASSERT_MSG(fabsf(*params[i] - expected[i]) < 0.000002f,
                    "case %zu parameter %zu update: expected %g, got %g",
                    k, i, expected[i], *params[i]);
        }
    }

    return true;
}


static bool adam_zero_gradient(char *error, size_t error_size) {
    DepthParameters parameters = {0};
    float *values[15];

    collect_depth_parameters(&parameters, values);

    for (size_t i = 0; i < 9; i++) {
        *values[i] = 0.125f * (float) (i + 1);
    }

    AdamState state = adam_state();
    const DenseModel gradient = {0};
    adam_update(&state, &parameters.shared, &gradient, 0.1f);

    for (size_t i = 0; i < 9; i++) {
        TEST_ASSERT(*values[i] == 0.125f * (float) (i + 1),
                "zero gradient must preserve every parameter");
    }

    return true;
}


static bool adam_first_two_steps(char *error, size_t error_size) {
    DepthParameters parameters = {0};
    DepthParameters gradient = {0};
    AdamState state = adam_state();
    float *values[15];
    float *gradients[15];

    collect_depth_parameters(&parameters, values);
    collect_depth_parameters(&gradient, gradients);

    for (size_t i = 0; i < 9; i++) {
        *values[i] = 1.0f;
        *gradients[i] = i % 2 == 0 ? 2.0f : -2.0f;
    }

    adam_update(&state, &parameters.shared, &gradient.shared, 0.1f);

    for (size_t i = 0; i < 9; i++) {
        float expected = i % 2 == 0 ? 0.9f : 1.1f;
        TEST_ASSERT_MSG(fabsf(*values[i] - expected) < 0.000002f,
                "first Adam step for parameter %zu: got %g", i, *values[i]);
        *gradients[i] = i % 2 == 0 ? -1.0f : 1.0f;
    }

    adam_update(&state, &parameters.shared, &gradient.shared, 0.1f);

    for (size_t i = 0; i < 9; i++) {
        /* For gradients 2 and -1, step two gives m=0.08 and v=0.004996. */
        float expected = i % 2 == 0 ? 0.873366297f : 1.126633703f;
        TEST_ASSERT_MSG(fabsf(*values[i] - expected) < 0.000002f,
                "second Adam step for parameter %zu: got %g", i, *values[i]);
    }

    return true;
}


int main(void) {
    const TestCase cases[] = {
        {"seeded model", seeded_model},
        {"exact XOR model", exact_xor},
        {"batch gradients", batch_gradients},
        {"ReLU at zero", relu_at_zero},
        {"update owned model", update_owned_model},
        {"depth comparison: BCE gradients and updates", depth_gradients},
        {"Leaky ReLU: negative branch", leaky_relu_negative_branch},
        {"Adam zero gradient", adam_zero_gradient},
        {"Adam first two steps", adam_first_two_steps}
    };
    const TestSuite suite = {"XOR", cases, sizeof(cases) / sizeof(*cases)};
    size_t passed = 0;
    size_t failed = 0;

    if (!test_run_suite(&suite, &passed, &failed)) {
        return EXIT_FAILURE;
    }

    printf("\nTests: %zu, passed: %zu, failed: %zu\n",
            passed + failed, passed, failed);
    return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
