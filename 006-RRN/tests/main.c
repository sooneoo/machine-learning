/** @file main.c
 *  @brief Deterministic mathematical and numerical tests of the RRN.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "rrn/rrn_optimizer.h"
#include "rrn/budget.h"
#include "unit/unit.h"

typedef struct {
    RRN_Network network;
    RRN_Router router;
} Parameters;

_Static_assert(sizeof(Parameters) == RRN_PARAMETERS * sizeof(float),
        "The gradient check uses the flat representation of the parameters");

static const Dataset_Record record = {
    .X = {0.4f, -0.8f, 0.9f, -0.3f}, .Y = {0.0f, 1.0f, 0.0f}
};


static bool forward(char *error, size_t error_size) {
    const RRN_Network network = {
        .wx = {2, -1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 3},
        .wh = {1, 2, 0, 0, -1, 0, 0, 0, 0}, .b = {1, 1, -1}
    };
    const float x[NN_INPUT_COUNT] = {2, 1, 0, 3};
    RRN_Result one = rrn_infer(&network, NULL, x, 1);
    RRN_Result two = rrn_infer(&network, NULL, x, 2);
    RRN_Result three = rrn_infer(&network, NULL, x, 3);
    const float zero[NN_INPUT_COUNT] = {0};
    RRN_Result other = rrn_infer(&network, NULL, zero, 3);
    RRN_Result repeated = rrn_infer(&network, NULL, x, 3);
    TEST_ASSERT(one.logits[0] == 4 && one.logits[1] == 2 && one.logits[2] == 8,
            "The first step must include original inputs and biases");
    TEST_ASSERT(two.logits[0] == 12 && two.logits[1] == 0 && two.logits[2] == 8,
            "The second step must condition on original inputs and state");
    TEST_ASSERT(three.logits[0] == 16 && three.logits[1] == 2
            && three.logits[2] == 8, "Parameters are shared across steps");
    TEST_ASSERT(other.logits[0] != repeated.logits[0], "Input affects state");
    TEST_ASSERT(memcmp(three.logits, repeated.logits, sizeof(three.logits))
            == 0, "The next inference must have a fresh state");
    return true;
}


static bool routing(char *error, size_t error_size) {
    const RRN_Network network = {.wx = {1}, .wh = {1}};
    const RRN_Router router = {.w = {1, 0, 0}};
    const float negative[NN_INPUT_COUNT] = {-1};
    const float zero[NN_INPUT_COUNT] = {0};
    const float positive[NN_INPUT_COUNT] = {1};
    RRN_Result left = rrn_infer(&network, &router, negative, 2);
    RRN_Result middle = rrn_infer(&network, &router, zero, 2);
    RRN_Result right = rrn_infer(&network, &router, positive, 2);
    RRN_Result forced = rrn_infer(&network, &router, positive, 1);
    RRN_Result repeat = rrn_infer(&network, &router, negative, 2);
    TEST_ASSERT(left.steps == 2 && left.router_calls == 1
            && !left.stopped_by_router, "A negative score continues");
    TEST_ASSERT(middle.steps == 1 && middle.stopped_by_router,
            "A zero score must stop");
    TEST_ASSERT(right.steps == 1 && right.stopped_by_router,
            "A positive score must stop");
    TEST_ASSERT(forced.steps == 1 && forced.router_calls == 0
            && !forced.stopped_by_router, "The budget overrides the router");
    TEST_ASSERT(repeat.steps == left.steps
            && memcmp(repeat.logits, left.logits, sizeof(left.logits)) == 0,
            "The hard route and logit must be deterministic");
    TEST_ASSERT(left.logits[0] == -2 && middle.logits[0] == 0
            && right.logits[0] == 1, "The hard route must change the result");
    TEST_ASSERT(middle.logits[0] != (left.logits[0] + right.logits[0]) / 2,
            "The differing routes break the affine midpoint identity");
    return true;
}


static bool fixed_affine(char *error, size_t error_size) {
    const float x[NN_INPUT_COUNT] = {1, 2, -1, 0};
    const float y[NN_INPUT_COUNT] = {-2, 0, 1, -1};
    const float combined[NN_INPUT_COUNT] = {-1.25f, 0.5f, 0.5f, -0.75f};
    const size_t limits[] = {1, 2, 4, 8};
    RRN_Network network;
    rrn_network_init(&network, NULL, 42);
    network.b[0] = 0.3f;

    for (size_t i = 0; i < sizeof(limits) / sizeof(limits[0]); i++) {
        RRN_Result a = rrn_infer(&network, NULL, x, limits[i]);
        RRN_Result b = rrn_infer(&network, NULL, y, limits[i]);
        RRN_Result c = rrn_infer(&network, NULL, combined, limits[i]);
        TEST_ASSERT(c.steps == limits[i] && c.router_calls == 0,
                "Fixed inference consumes the configured budget");

        for (size_t j = 0; j < NN_CLASSES; j++) {
            double expected = 0.25 * a.logits[j] + 0.75 * b.logits[j];
            TEST_ASSERT(fabs(c.logits[j] - expected) < 1e-6,
                    "Fixed steps preserve affine combinations");
        }
    }

    return true;
}


static bool initialization(char *error, size_t error_size) {
    RRN_Network fixed;
    Parameters adaptive;
    rrn_network_init(&fixed, NULL, 46);
    rrn_network_init(&adaptive.network, &adaptive.router, 46);
    TEST_ASSERT(RRN_AFFINE_PARAMETERS == 24 && RRN_ROUTER_PARAMETERS == 4,
            "The fixed and router parameter counts must be 24 and 4");
    TEST_ASSERT(sizeof(adaptive) == 28 * sizeof(float),
            "The complete state must contain 28 scalar parameters");
    TEST_ASSERT(memcmp(&fixed, &adaptive.network, sizeof(fixed)) == 0,
            "All variants must have paired classifier initialization");
    TEST_ASSERT(adaptive.router.b == 0 && adaptive.network.b[0] == 0,
            "Biases must start at zero");
    return true;
}


static bool mass(char *error, size_t error_size) {
    Parameters params;
    RRN_Trace trace;
    const float biases[] = {0.0f, 100.0f, -100.0f};
    rrn_network_init(&params.network, &params.router, 44);

    for (size_t i = 0; i < sizeof(biases) / sizeof(biases[0]); i++) {
        params.router.b = biases[i];
        rrn_training_trace(&params.network, &params.router, &record, 8,
                0.05f, &trace);
        double total = 0.0;
        double survival = 1.0;

        for (size_t t = 0; t < 8; t++) {
            double q = t == 7 ? 1.0 : 1.0 / (1.0 + exp(-trace.score[t]));
            TEST_ASSERT(trace.mass[t] >= 0.0f, "Probability is nonnegative");
            TEST_ASSERT(fabs(trace.mass[t] - survival * q) < 2e-7,
                    "The mass must match the independent product");
            total += trace.mass[t];
            survival *= 1.0 - q;
        }

        TEST_ASSERT(fabs(total - 1.0) < 2e-7 && trace.stop[7] == 1.0f,
                "The final forced stop must exhaust the probability");
    }

    rrn_training_trace(&params.network, &params.router, &record, 1, 0, &trace);
    TEST_ASSERT(trace.mass[0] == 1.0f && trace.expected_steps == 1.0f,
            "A one-step budget must stop with probability one");
    return true;
}


/** @brief Independent FP64 objective for finite differences. */
static double objective(const double theta[RRN_PARAMETERS], size_t steps,
        double penalty, bool adaptive) {
    double previous[NN_CLASSES] = {0};
    double value = 0.0;
    double survival = 1.0;

    for (size_t t = 0; t < steps; t++) {
        double h[NN_CLASSES];

        for (size_t j = 0; j < NN_CLASSES; j++) {
            h[j] = theta[21 + j];

            for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
                h[j] += theta[4 * j + i] * record.X[i];
            }

            for (size_t i = 0; i < NN_CLASSES; i++) {
                h[j] += theta[12 + 3 * j + i] * previous[i];
            }
        }

        double score = theta[27];
        double sum = 0.0;

        for (size_t j = 0; j < NN_CLASSES; j++) {
            score += theta[24 + j] * h[j];
            sum += exp(h[j]);
            previous[j] = h[j];
        }

        double q = t + 1 == steps ? 1.0
                : adaptive ? 1.0 / (1.0 + exp(-score)) : 0.0;
        double cost = steps > 1 ? penalty * t / (steps - 1) : 0.0;
        value += survival * q * (log(sum) - h[1] + cost);
        survival *= 1.0 - q;
    }

    return value;
}


static bool gradients(char *error, size_t error_size) {
    const size_t limits[] = {1, 2, 4, 8};
    const float prices[] = {0.0f, 0.01f, 0.05f};
    Parameters params;
    rrn_network_init(&params.network, &params.router, 43);
    float flat[RRN_PARAMETERS];
    memcpy(flat, &params, sizeof(flat));

    for (size_t i = 0; i < sizeof(limits) / sizeof(limits[0]); i++) {
        for (size_t scenario = 0; scenario < 4; scenario++) {
            bool adaptive = scenario != 0;
            float penalty = adaptive ? prices[scenario - 1] : 0.0f;
            const RRN_Router *router = adaptive ? &params.router : NULL;
            RRN_Trace trace;
            Parameters sum = {0};
            rrn_training_trace(&params.network, router, &record, limits[i],
                    penalty, &trace);
            rrn_accumulate(&params.network, router, &record, limits[i], penalty,
                    &trace, &sum.network, adaptive ? &sum.router : NULL);
            float actual[RRN_PARAMETERS];
            memcpy(actual, &sum, sizeof(actual));
            double theta[RRN_PARAMETERS];

            for (size_t j = 0; j < RRN_PARAMETERS; j++) {
                theta[j] = flat[j];
            }

            for (size_t j = 0; j < RRN_PARAMETERS; j++) {
                const double step = 1e-4;
                theta[j] = flat[j] + step;
                double plus = objective(theta, limits[i], penalty, adaptive);
                theta[j] = flat[j] - step;
                double minus = objective(theta, limits[i], penalty, adaptive);
                theta[j] = flat[j];
                double expected = (plus - minus) / (2 * step);
                double tolerance = 2e-6 + 2e-4 * fabs(expected);
                TEST_ASSERT_MSG(fabs(actual[j] - expected) <= tolerance,
                        "K=%zu mode=%zu parameter=%zu got %.9g expected %.9g",
                        limits[i], scenario, j, actual[j], expected);
            }
        }
    }

    return true;
}


static bool optimizer(char *error, size_t error_size) {
    RRN_Optimizer training;
    RRN_RouterOptimizer router;
    rrn_optimizer_init(&training, &router, 42);
    RRN_Network initial = training.model;
    RRN_Router initial_router = router.model;
    RRN_Trace trace;
    rrn_training_trace(&training.model, &router.model, &record, 4, 0.05f,
            &trace);
    rrn_accumulate(&training.model, &router.model, &record, 4, 0.05f,
            &trace, &training.gradient, &router.gradient);
    rrn_optimizer_update(&training, &router, 4, 1, 0.001f);
    TEST_ASSERT(training.model.wx[0] != initial.wx[0], "Adam updates W_x");
    TEST_ASSERT(training.model.wh[0] != initial.wh[0], "Adam updates W_h");
    TEST_ASSERT(training.model.b[0] != initial.b[0], "Adam updates b");
    TEST_ASSERT(router.model.w[0] != initial_router.w[0], "Adam updates W_r");
    TEST_ASSERT(router.model.b != initial_router.b, "Adam updates b_r");
    rrn_optimizer_init(&training, NULL, 42);
    initial = training.model;
    rrn_training_trace(&training.model, NULL, &record, 1, 0, &trace);
    rrn_accumulate(&training.model, NULL, &record, 1, 0, &trace,
            &training.gradient, NULL);
    rrn_optimizer_update(&training, NULL, 1, 1, 0.001f);
    TEST_ASSERT(memcmp(training.model.wh, initial.wh, sizeof(initial.wh)) == 0,
            "One fixed step has no recurrent update");
    return true;
}


static bool invalid(char *error, size_t error_size) {
    const RRN_Network network = {.b = {INFINITY, 0, 0}};
    RRN_Trace trace;
    rrn_training_trace(&network, NULL, &record, 1, 0, &trace);
    TEST_ASSERT(!isfinite(trace.objective),
            "Invalid activations must propagate to the training loss");
    const RRN_Network finite = {0};
    const RRN_Router unstable = {.b = INFINITY};
    rrn_training_trace(&finite, &unstable, &record, 4, 0.05f, &trace);
    TEST_ASSERT(!isfinite(trace.objective) && !isfinite(trace.expected_loss),
            "Saturated sigmoid must preserve an invalid router score");
    return true;
}


static bool compact_layouts(char *error, size_t error_size) {
    const size_t counts[] = {28, 25, 22, 17, 15, 14, 13, 16, 16};

    for (size_t i = 0; i < BUDGET_PROFILES; i++) {
        Budget_Layout adaptive = budget_layout((Budget_Profile)i, 15, true);
        Budget_Layout fixed = budget_layout((Budget_Profile)i, 15, false);
        TEST_ASSERT(adaptive.parameters == counts[i], "Adaptive budget count");
        TEST_ASSERT(fixed.parameters == counts[i] - fixed.states - 1,
                "Fixed layout omits the router");
    }

    for (unsigned int mask = 1; mask < 16; mask++) {
        Budget_Layout layout = budget_layout(BUDGET_FIXED2, mask, true);
        size_t inputs = 0;
        size_t expected[NN_INPUT_COUNT];

        for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
            if ((mask & (1u << i)) != 0) {
                expected[inputs++] = i;
            }
        }

        TEST_ASSERT(layout.input_count == inputs
                && layout.parameters == 5 + 2 * inputs,
                "Feature selection must reduce the allocated coefficients");

        for (size_t i = 0; i < inputs; i++) {
            TEST_ASSERT(layout.features[i] == expected[i], "Feature order");
        }
    }

    return true;
}


static bool compact_reference(char *error, size_t error_size) {
    Parameters reference;
    Budget_Layout layout = budget_layout(BUDGET_DENSE3, 15, true);
    float flat[RRN_PARAMETERS];
    float sum[RRN_PARAMETERS] = {0};
    RRN_Trace original;
    RRN_Trace compact;
    rrn_network_init(&reference.network, &reference.router, 42);
    budget_init(&layout, flat, 42);
    rrn_training_trace(&reference.network, &reference.router, &record, 4, 0,
            &original);
    budget_trace(&layout, flat, &record, 4, &compact);
    TEST_ASSERT(memcmp(original.h, compact.h, 4 * sizeof(original.h[0])) == 0,
            "The dense layout must preserve reference logits exactly");
    TEST_ASSERT(memcmp(original.mass, compact.mass, 4 * sizeof(float)) == 0,
            "The dense layout must preserve halt mass");
    Parameters reference_gradient = {0};
    rrn_accumulate(&reference.network, &reference.router, &record, 4, 0,
            &original, &reference_gradient.network, &reference_gradient.router);
    budget_gradient(&layout, flat, &record, 4, &compact, sum);
    TEST_ASSERT(memcmp(sum, reference_gradient.network.wx,
            sizeof(reference_gradient.network.wx)) == 0, "Encoder gradient");
    TEST_ASSERT(memcmp(sum + 12, reference_gradient.network.b,
            sizeof(reference_gradient.network.b)) == 0, "Bias gradient");
    TEST_ASSERT(memcmp(sum + 15, reference_gradient.network.wh,
            sizeof(reference_gradient.network.wh)) == 0, "Recurrence gradient");
    TEST_ASSERT(memcmp(sum + 24, reference_gradient.router.w,
            sizeof(reference_gradient.router.w)) == 0, "Router gradient");
    TEST_ASSERT(sum[27] == reference_gradient.router.b, "Router bias gradient");
    return true;
}


/** @brief Independently compute the compact objective using FP64. */
static double compact_objective(const Budget_Layout *layout, const double *p) {
    bool adaptive = layout->router_offset < layout->parameters;
    double previous[NN_CLASSES] = {0};
    double objective = 0.0;
    double survival = 1.0;

    for (size_t t = 0; t < 4; t++) {
        double h[NN_CLASSES] = {0};

        for (size_t j = 0; j < layout->states; j++) {
            h[j] = p[layout->states * layout->input_count + j];

            for (size_t i = 0; i < layout->input_count; i++) {
                h[j] += p[j * layout->input_count + i]
                        * record.X[layout->features[i]];
            }
        }

        for (size_t i = 0; i < layout->edge_count; i++) {
            Budget_Edge edge = layout->edges[i];
            double w = edge.index < 0 ? edge.scale
                    : edge.scale * p[layout->recurrent_offset + edge.index];
            h[edge.row] += w * previous[edge.column];
        }

        double q = t == 3 ? 1.0 : 0.0;

        if (adaptive && t != 3) {
            double score = p[layout->router_offset + layout->states];

            for (size_t j = 0; j < layout->states; j++) {
                score += p[layout->router_offset + j] * h[j];
            }

            q = 1.0 / (1.0 + exp(-score));
        }

        double sum = exp(h[0]) + exp(h[1]) + exp(h[2]);
        objective += survival * q * (log(sum) - h[1]);
        survival *= 1.0 - q;
        memcpy(previous, h, sizeof(h));
    }

    return objective;
}


static bool compact_gradients(char *error, size_t error_size) {
    for (size_t profile = 0; profile < BUDGET_PROFILES; profile++) {
        for (size_t adaptive = 0; adaptive < 2; adaptive++) {
            unsigned int mask = profile == BUDGET_FIXED2 ? 4 : 15;
            Budget_Layout layout = budget_layout((Budget_Profile)profile, mask,
                    adaptive != 0);
            float p[RRN_PARAMETERS];
            float gradient[RRN_PARAMETERS] = {0};
            double reference[RRN_PARAMETERS];
            RRN_Trace trace;
            budget_init(&layout, p, 43);
            budget_trace(&layout, p, &record, 4, &trace);
            budget_gradient(&layout, p, &record, 4, &trace, gradient);

            for (size_t j = 0; j < layout.parameters; j++) {
                reference[j] = p[j];
            }

            for (size_t j = 0; j < layout.parameters; j++) {
                const double step = 1e-4;
                reference[j] = p[j] + step;
                double plus = compact_objective(&layout, reference);
                reference[j] = p[j] - step;
                double minus = compact_objective(&layout, reference);
                reference[j] = p[j];
                double expected = (plus - minus) / (2 * step);
                TEST_ASSERT_MSG(fabs(gradient[j] - expected)
                        < 2e-6 + 2e-4 * fabs(expected),
                        "profile=%zu adaptive=%zu param=%zu got %.8g vs %.8g",
                        profile, adaptive, j, gradient[j], expected);
            }
        }
    }

    return true;
}


int main(void) {
    const TestCase cases[] = {
        {"Shared affine forward and reset", forward},
        {"Hard threshold, budget and nonlinearity", routing},
        {"Fixed recurrence preserves affinity", fixed_affine},
        {"Parameters and paired initialization", initialization},
        {"Halting probability mass", mass},
        {"BPTT and router against FP64 finite differences", gradients},
        {"Adam updates active parameters", optimizer},
        {"Nonfinite loss detection boundary", invalid},
        {"Compact layout and feature budgets", compact_layouts},
        {"Compact dense layout matches the reference", compact_reference},
        {"Compact sparse and tied gradients", compact_gradients}
    };
    const TestSuite suite = {"RRN", cases, sizeof(cases) / sizeof(cases[0])};
    size_t passed = 0;
    size_t failed = 0;
    test_run_suite(&suite, &passed, &failed);
    printf("%zu passed, %zu failed\n", passed, failed);
    return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
