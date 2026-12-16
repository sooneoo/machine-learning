/** @file main.c
 *  @brief Numerical and regression tests for E02.
 */
#include <math.h>
#include <string.h>

#include "b/b_optimizer.h"
#include "pbn/pbn_optimizer.h"
#include "ff/ff_optimizer.h"
#include "nn/detail/dense.h"
#include "unit/unit.h"


static bool test_dataset(char *error, size_t error_size) {
    Dataset first;
    Dataset replay;
    bool seen[IRIS_COUNT] = {false};
    size_t classes[3][NN_CLASSES] = {{0}};
    TEST_ASSERT(!dataset_load(&first, "", 51, 7), "Missing file must fail");
    TEST_ASSERT(dataset_load(&first, IRIS_DEFAULT_PATH, 51, 7)
            && dataset_load(&replay, IRIS_DEFAULT_PATH, 51, 7),
            "Load 150 original UCI rows");
    TEST_ASSERT(memcmp(first.records, replay.records, sizeof(first.records))
            == 0, "Split and normalization must be reproducible");

    for (size_t i = 0; i < IRIS_COUNT; i++) {
        size_t source = first.source_row[i];
        size_t group = i < 90 ? 0 : i < 120 ? 1 : 2;
        size_t label = nn_argmax(first.records[i].Y);
        TEST_ASSERT(source < IRIS_COUNT && !seen[source],
                "Source rows must be disjoint across splits");
        seen[source] = true;
        TEST_ASSERT(label == source / 50, "UCI species mapping must agree");
        classes[group][label]++;

        for (size_t j = 0; j < NN_CLASSES; j++) {
            TEST_ASSERT(first.records[i].Y[j] == (float)(j == label),
                    "Targets must be one-hot");
        }

        for (size_t j = 0; j < NN_INPUT_COUNT; j++) {
            TEST_ASSERT(isfinite(first.records[i].X[j]),
                    "Standardized features must be finite");
        }

        size_t end = group == 0 ? 90 : group == 1 ? 120 : 150;

        for (size_t j = end; j < IRIS_COUNT; j++) {
            TEST_ASSERT(memcmp(first.records[i].X, first.records[j].X,
                    sizeof(first.records[i].X)) != 0,
                    "Reference split must not separate duplicate features");
        }
    }

    for (size_t label = 0; label < NN_CLASSES; label++) {
        TEST_ASSERT(classes[0][label] == 30 && classes[1][label] == 10
                && classes[2][label] == 10, "Stratification must be 30/10/10");
    }

    for (size_t col = 0; col < NN_INPUT_COUNT; col++) {
        double mean = 0.0;
        double square = 0.0;

        for (size_t row = 0; row < IRIS_TRAIN_COUNT; row++) {
            double value = first.records[row].X[col];
            mean += value;
            square += value * value;
        }

        TEST_ASSERT(fabs(mean / IRIS_TRAIN_COUNT) < 3e-6
                && fabs(square / IRIS_TRAIN_COUNT - 1.0) < 3e-6,
                "Training split must have standardized moments");
    }

    FILE *raw = fopen(IRIS_DEFAULT_PATH, "r");
    TEST_ASSERT(raw != NULL, "Open original file for a separate check");
    bool same_transform = true;

    for (size_t source = 0; source < IRIS_COUNT; source++) {
        double x[NN_INPUT_COUNT];

        if (fscanf(raw, " %lf,%lf,%lf,%lf,%*31[^\r\n]", &x[0], &x[1],
                &x[2], &x[3]) != NN_INPUT_COUNT) {
            same_transform = false;
            break;
        }

        size_t i = 0;

        while (first.source_row[i] != source) {
            i++;
        }

        for (size_t col = 0; col < NN_INPUT_COUNT; col++) {
            double expected = (x[col] - first.mean[col]) / first.deviation[col];
            same_transform &= fabs(expected - first.records[i].X[col]) < 3e-6;
        }
    }

    fclose(raw);
    TEST_ASSERT(same_transform, "All splits must use the train transform");

    for (size_t epoch = 0; epoch < 2; epoch++) {
        bool consumed[IRIS_TRAIN_COUNT] = {false};
        dataset_shuffle(&first);
        dataset_shuffle(&replay);

        for (size_t i = 0; i < IRIS_TRAIN_COUNT; i++) {
            size_t index = (size_t)(dataset_record(&first) - first.records);
            size_t repeated = (size_t)(dataset_record(&replay)
                    - replay.records);
            TEST_ASSERT(index < IRIS_TRAIN_COUNT && !consumed[index]
                    && index == repeated, "Replay full train permutation");
            consumed[index] = true;
        }
    }

    return true;
}


static bool test_activation(char *error, size_t error_size) {
    const float c[] = {-1.0f, -1.0f / 3.0f, 1.0f / 3.0f, 1.0f};

    for (int i = -500; i <= 500; i++) {
        float q = tanhf((float)i * 0.125f);
        TEST_ASSERT(fabsf(nn_bezier(q, c) - q) < 3e-7f,
                "The initial cubic must agree with tanh");
        TEST_ASSERT(fabsf(nn_bezier_slope(q, c) - (1 - q * q)) < 3e-7f,
                "The initial cubic derivative must agree with tanh");
    }

    return true;
}


static bool test_forward_and_gradients(char *error, size_t error_size) {
    Dataset dataset;
    FF_Optimizer ff;
    B_Optimizer b;
    TEST_ASSERT(dataset_load(&dataset, IRIS_DEFAULT_PATH, 51, 7), "Load Iris");
    ff_optimizer_init(&ff, 42);
    b_optimizer_init(&b, 42);
    TEST_ASSERT(memcmp(&ff.model, &b.model.affine, sizeof(ff.model)) == 0,
            "Paired affine initialization must be identical");

    for (size_t j = 0; j < IRIS_COUNT; j++) {
        NN_Trace f;
        NN_Trace recorded;
        B_Trace trace;
        float logits[NN_CLASSES];
        float f_prob[NN_CLASSES];
        float b_prob[NN_CLASSES];
        float affine[NN_ACTIVATIONS];
        const Dataset_Record *record = &dataset.records[j];
        ff_network_trace(&ff.model, record->X, &f);
        ff_network_observe(&ff.model, record->X, &recorded, affine);
        b_network_trace(&b.model, record->X, &trace, NULL);
        b_network_logits(&b.model, record->X, logits);
        ff_network_forward(&ff.model, record->X, f_prob);
        b_network_forward(&b.model, record->X, b_prob);
        TEST_ASSERT(memcmp(&f, &recorded, sizeof(f)) == 0,
                "FF recording may not change numerical outputs");
        TEST_ASSERT(memcmp(trace.forward.logits, logits, sizeof(logits)) == 0,
                "BNN recording may not change numerical outputs");

        for (size_t k = 0; k <= NN_STEPS; k++) {
            for (size_t i = 0; i < NN_HIDDEN_COUNT; i++) {
                TEST_ASSERT(fabsf(f.state[k][i] - trace.forward.state[k][i])
                        < 1e-5f, "Paired hidden states differ");
            }
        }

        for (size_t i = 0; i < NN_CLASSES; i++) {
            TEST_ASSERT(fabsf(f.logits[i] - logits[i]) < 1e-5f
                    && fabsf(f_prob[i] - b_prob[i]) < 1e-5f,
                    "Paired logits or probabilities differ");
        }
    }

    double fl = ff_optimizer_fixed(&ff, dataset.records, IRIS_TRAIN_COUNT);
    double bl = b_optimizer_fixed(&b, dataset.records, IRIS_TRAIN_COUNT);
    TEST_ASSERT(fabs(fl - bl) < 1e-5, "Paired mean losses differ");
    const unsigned char *f = (const unsigned char *)&ff.gradient;
    const unsigned char *g = (const unsigned char *)&b.gradient.affine;

    for (size_t i = 0; i < sizeof(ff.gradient); i += sizeof(float)) {
        float a;
        float z;
        memcpy(&a, f + i, sizeof(a));
        memcpy(&z, g + i, sizeof(z));
        TEST_ASSERT(fabsf(a - z) / IRIS_TRAIN_COUNT < 2e-6f,
                "Paired affine gradients differ");
    }

    return true;
}


/** @brief Independently evaluate a perturbed FP64 network via interpolation. */
static double read_value(const float *address, const float *probe,
        double offset) {
    return (double)*address + (address == probe ? offset : 0.0);
}


static double fp64_loss(const FF_Network *a,
        const float coefficients[NN_ACTIVATIONS][NN_COEFFICIENTS],
        const Dataset_Record *record, const float *probe, double offset,
        bool pure) {
    double h[NN_STEPS + 1][NN_HIDDEN_COUNT];
    double logits[NN_CLASSES];
    double maximum = -INFINITY;

    for (size_t k = 0; k <= NN_STEPS; k++) {
        for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
            double pre = 0.0;

            if (k == 0) {
                pre = read_value(a->encoder_bias + j, probe, offset);

                for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
                    const float *w = a->encoder_weights + j * NN_INPUT_COUNT;
                    pre += read_value(w + i, probe, offset)
                            * read_value(record->X + i, probe, offset);
                }
            }
#if NN_DEPTH > 0
            else {
                pre = read_value(a->hidden_bias[k - 1] + j, probe, offset);

                for (size_t i = 0; i < NN_HIDDEN_COUNT; i++) {
                    size_t index = j * NN_HIDDEN_COUNT + i;
                    pre += read_value(a->hidden_weights[k - 1] + index,
                            probe, offset) * h[k - 1][i]
                            + read_value(a->input_weights[k - 1] + index,
                            probe, offset) * h[0][i];
                }
            }
#endif

            double t = pure ? pre : (tanh(pre) + 1.0) / 2.0;
            double c[NN_COEFFICIENTS];

            for (size_t i = 0; i < NN_COEFFICIENTS; i++) {
                c[i] = read_value(coefficients[k * NN_HIDDEN_COUNT + j]
                        + i, probe, offset);
            }

            for (size_t degree = 3; degree > 0; degree--) {
                for (size_t i = 0; i < degree; i++) {
                    c[i] = (1.0 - t) * c[i] + t * c[i + 1];
                }
            }

            h[k][j] = c[0];
        }
    }

    for (size_t j = 0; j < NN_CLASSES; j++) {
        logits[j] = read_value(a->decoder_bias + j, probe, offset);

        for (size_t i = 0; i < NN_HIDDEN_COUNT; i++) {
            logits[j] += read_value(a->decoder_weights
                    + j * NN_HIDDEN_COUNT + i, probe, offset) * h[NN_STEPS][i];
        }

        maximum = fmax(maximum, logits[j]);
    }

    double sum = 0.0;

    for (size_t j = 0; j < NN_CLASSES; j++) {
        sum += exp(logits[j] - maximum);
    }

    return maximum - logits[nn_argmax(record->Y)] + log(sum);
}


static double difference(const B_Network *self, const Dataset_Record *record,
        const float *probe) {
    const double epsilon = 1e-4;
    return (fp64_loss(&self->affine, self->coefficients, record, probe,
                    epsilon, false)
            - fp64_loss(&self->affine, self->coefficients, record, probe,
                    -epsilon, false)) / (2 * epsilon);
}


static bool test_numeric_gradient(char *error, size_t error_size) {
    const Dataset_Record row = {
        .X = {-1.25f, 0.37f, -0.5f, 1.125f}, .Y = {0, 1, 0}
    };
    float input[NN_INPUT_COUNT];
    B_Optimizer b;
    b_optimizer_init(&b, 42);

    /* A nonlinear cubic is essential to test the general chain rule. */
    for (size_t j = 0; j < NN_ACTIVATIONS; j++) {
        b.model.coefficients[j][1] += 0.17f;
        b.model.coefficients[j][2] -= 0.09f;
    }

    b_optimizer_fixed(&b, &row, 1);
    b_optimizer_input_gradient(&b.model, &row, input);
    const unsigned char *params = (const unsigned char *)&b.model;
    const unsigned char *grad = (const unsigned char *)&b.gradient;
    double worst = 0.0;

    /* For larger tensors probe each block and additional positions. */
    for (size_t i = 0; i < sizeof(b.model); i += sizeof(float)) {
        const float *point = (const float *)(const void *)(params + i);
        float actual;

        if (sizeof(b.model) > 4000 && (i / sizeof(float)) % 7 != 0
                && i < sizeof(FF_Network)) {
            continue;
        }

        memcpy(&actual, grad + i, sizeof(actual));
        double expected = difference(&b.model, &row, point);
        double error_abs = fabs((double)actual - expected);
        worst = fmax(worst, error_abs);
        TEST_ASSERT_MSG(error_abs <= 2e-6 + 2e-4 * fabs(expected),
                "Gradient %zu differs: %.9g versus %.9g",
                i / sizeof(float), actual, expected);
    }

    for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
        double expected = difference(&b.model, &row, row.X + i);
        double error_abs = fabs(input[i] - expected);
        worst = fmax(worst, error_abs);
        TEST_ASSERT_MSG(error_abs <= 2e-6 + 2e-4 * fabs(expected),
                "Input gradient %zu differs: %.9g versus %.9g",
                i, input[i], expected);
    }

    printf("  FP64 maximum deviation %.9g (weights and inputs)\n", worst);
    return true;
}


static bool test_freeze_and_update(char *error, size_t error_size) {
    Dataset data;
    FF_Optimizer ff;
    B_Optimizer b;
    TEST_ASSERT(dataset_load(&data, IRIS_DEFAULT_PATH, 51, 7), "Load Iris");
    ff_optimizer_init(&ff, 42);
    b_optimizer_init(&b, 42);
    float initial = b.model.coefficients[0][1];

    for (size_t i = 0; i < 12; i++) {
        const Dataset_Record *first = data.records + i;
        double f = ff_optimizer_fixed(&ff, first, 10);
        double g = b_optimizer_fixed(&b, first, 10);
        TEST_ASSERT(fabs(f - g) < 5e-5, "Frozen training must reproduce FF");
        ff_optimizer_update(&ff, 0.001f);
        b_optimizer_update(&b, 0.001f, true);
    }

    TEST_ASSERT(b.model.coefficients[0][1] == initial
            && b.first.coefficients[0][1] == 0.0f,
            "Frozen coefficients and moments changed");
    b_optimizer_init(&b, 42);
    b_optimizer_fixed(&b, data.records, 10);
    float gradient = b.gradient.coefficients[0][1] / 10.0f;
    TEST_ASSERT(fabsf(gradient) > 1e-5f, "Need a nonzero coefficient gradient");
    b_optimizer_update(&b, 0.001f, false);
    TEST_ASSERT(b.model.coefficients[0][1] != initial
            && fabsf(b.first.coefficients[0][1] - 0.1f * gradient) < 1e-7f
            && fabsf(b.second.coefficients[0][1]
                    - 0.001f * gradient * gradient) < 1e-7f,
            "Adam must update both moments and use the actual batch of ten");
    return true;
}


static bool test_counts_and_nonfinite(char *error, size_t error_size) {
    size_t ff = NN_STEPS * (2 * NN_HIDDEN_COUNT * NN_HIDDEN_COUNT
            + NN_HIDDEN_COUNT) + 8 * NN_HIDDEN_COUNT + 3;
    size_t b = ff + NN_ACTIVATIONS * NN_COEFFICIENTS;
    TEST_ASSERT(sizeof(FF_Network) == ff * sizeof(float)
            && sizeof(B_Network) == b * sizeof(float),
            "Actual storage does not match the analytic parameter count");
    TEST_ASSERT(sizeof(((B_Optimizer *)0)->gradient) == sizeof(B_Network)
            && sizeof(((B_Optimizer *)0)->first) == sizeof(B_Network)
            && sizeof(((B_Optimizer *)0)->second) == sizeof(B_Network),
            "Gradient and Adam tensors must cover every parameter");
    float invalid[NN_CLASSES] = {INFINITY, 0, 1};
    float gradient[NN_CLASSES];
    const float target[] = {1, 0, 0};
    TEST_ASSERT(!isfinite(nn_loss(invalid, target, gradient)),
            "Nonfinite logits must be rejected");
    invalid[1] = NAN;
    TEST_ASSERT(!isfinite(nn_loss(invalid, target, gradient)),
            "NaN must propagate for failure detection");
    return true;
}


static bool test_pbn_polynomials(char *error, size_t error_size) {
    const float controls[][NN_COEFFICIENTS] = {
        {1, 1, 1, 1}, {0, 1.0f / 3.0f, 2.0f / 3.0f, 1},
        {0, 0, 1.0f / 3.0f, 1}, {0, 0, 0, 1}
    };
    const float points[] = {-5, -2, -0.5f, 0, 0.125f, 0.5f, 1, 2.5f, 5};
    const float comparison[] = {-0.21f, 0.33f, 0.44f, 0.86f};
    float a[NN_COEFFICIENTS];
    pbn_power(comparison, a);

    for (size_t i = 0; i < sizeof(points) / sizeof(points[0]); i++) {
        float z = points[i];
        const float values[] = {1, z, z * z, z * z * z};
        const float slopes[] = {0, 1, 2 * z, 3 * z * z};

        for (size_t k = 0; k < NN_COEFFICIENTS; k++) {
            TEST_ASSERT(fabsf(pbn_activation(z, controls[k]) - values[k])
                    <= 2e-5f + 2e-6f * fabsf(values[k]),
                    "Power in the Bernstein basis");
            TEST_ASSERT(fabsf(pbn_slope(z, controls[k]) - slopes[k])
                    <= 2e-5f + 2e-6f * fabsf(slopes[k]),
                    "Derivative of the known power");
        }

        float h = ((a[3] * z + a[2]) * z + a[1]) * z + a[0];
        float slope = (3.0f * a[3] * z + 2.0f * a[2]) * z + a[1];
        TEST_ASSERT(fabsf(pbn_activation(z, comparison) - h)
                <= 2e-5f + 2e-6f * fabsf(h), "Horner value");
        TEST_ASSERT(fabsf(pbn_slope(z, comparison) - slope)
                <= 2e-5f + 2e-6f * fabsf(slope), "Horner derivative");
    }

    PBN_Network nonlinear;
    pbn_network_init(&nonlinear, 42, true);
    for (size_t i = 0; i < sizeof(points) / sizeof(points[0]); i++) {
        float z = points[i];
        TEST_ASSERT(fabsf(pbn_activation(z, nonlinear.coefficients[0])
                - (z - 0.01f * z * z * z)) <= 2e-5f, "Mild cubic");
    }

    return true;
}


static double pbn_difference(const PBN_Network *model,
        const Dataset_Record *row, const float *probe) {
    const double epsilon = 1e-4;
    double upper = fp64_loss(&model->affine, model->coefficients, row, probe,
            epsilon, true);
    double lower = fp64_loss(&model->affine, model->coefficients, row, probe,
            -epsilon, true);
    return (upper - lower) / (2 * epsilon);
}


static bool test_pbn_gradient(char *error, size_t error_size) {
    const Dataset_Record row = {
        .X = {-1.25f, 0.37f, -0.5f, 1.125f}, .Y = {0, 1, 0}
    };
    PBN_Optimizer optimizer;
    pbn_optimizer_init(&optimizer, 42, true);
    optimizer.model.affine.encoder_bias[0] = 1.5f;
    float input_gradient[NN_INPUT_COUNT];
    PBN_Trace trace;
    float logits[NN_CLASSES];
    pbn_network_trace(&optimizer.model, row.X, &trace);
    pbn_network_logits(&optimizer.model, row.X, logits);
    TEST_ASSERT(memcmp(trace.forward.logits, logits, sizeof(logits)) == 0,
            "PBN observation changes the forward pass");
    TEST_ASSERT(isfinite(pbn_optimizer_fixed(&optimizer, &row, 1)),
            "Finite train sample required");
    pbn_optimizer_input_gradient(&optimizer.model, &row, input_gradient);
    const unsigned char *params = (const unsigned char *)&optimizer.model;
    const unsigned char *grad = (const unsigned char *)&optimizer.gradient;
    double worst = 0.0;

    for (size_t offset = 0; offset < sizeof(optimizer.model);
            offset += sizeof(float)) {
        const float *probe = (const float *)(const void *)(params + offset);
        float actual;
        memcpy(&actual, grad + offset, sizeof(actual));
        double expected = pbn_difference(&optimizer.model, &row, probe);
        double error_abs = fabs((double)actual - expected);
        worst = fmax(worst, error_abs);
        TEST_ASSERT_MSG(error_abs <= 2e-4 + 8e-4 * fabs(expected),
                "PBN parameter %zu: %.9g versus %.9g",
                offset / sizeof(float), actual, expected);
    }

    for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
        double expected = pbn_difference(&optimizer.model, &row, row.X + i);
        double error_abs = fabs(input_gradient[i] - expected);
        worst = fmax(worst, error_abs);
        TEST_ASSERT_MSG(error_abs <= 2e-4 + 8e-4 * fabs(expected),
                "PBN input %zu: %.9g versus %.9g", i, input_gradient[i],
                expected);
    }

    printf("  PBN FP64 maximum deviation %.9g (all parameters and inputs)\n",
            worst);
    return true;
}


static bool test_pbn_optimizer(char *error, size_t error_size) {
    PBN_Optimizer first;
    PBN_Optimizer replay;
    B_Network hybrid;
    Dataset dataset;
    pbn_optimizer_init(&first, 42, false);
    pbn_optimizer_init(&replay, 42, false);
    b_network_init(&hybrid, 42);
    TEST_ASSERT(sizeof(first.model) == sizeof(hybrid)
            && sizeof(first.gradient) == sizeof(hybrid)
            && sizeof(first.first) == sizeof(hybrid)
            && sizeof(first.second) == sizeof(hybrid), "Parameter budget");
    TEST_ASSERT(memcmp(&first.model.affine, &hybrid.affine,
            sizeof(hybrid.affine)) == 0, "Unpaired weights or biases");
    TEST_ASSERT(dataset_load(&dataset, IRIS_DEFAULT_PATH, 51, 7), "Load Iris");
    PBN_Network prior = first.model;

    for (size_t batch = 0; batch < 4; batch++) {
        const Dataset_Record *records = dataset.records + batch * 10;
        double loss = pbn_optimizer_fixed(&first, records, 10);
        TEST_ASSERT(isfinite(loss)
                && loss == pbn_optimizer_fixed(&replay, records, 10),
                "Seed did not reproduce batch loss");
        pbn_optimizer_update(&first, 0.001f);
        pbn_optimizer_update(&replay, 0.001f);
        TEST_ASSERT(memcmp(&first, &replay, sizeof(first)) == 0,
                "Seed did not reproduce Adam state");

        if (batch == 0) {
            const unsigned char *parameters =
                    (const unsigned char *)&first.model;
            const unsigned char *previous = (const unsigned char *)&prior;
            const unsigned char *grad = (const unsigned char *)&first.gradient;
            size_t changed = 0;

            for (size_t i = 0; i < sizeof(prior); i += sizeof(float)) {
                float initial;
                float gradient;
                float updated;
                memcpy(&initial, previous + i, sizeof(initial));
                memcpy(&gradient, grad + i, sizeof(gradient));
                memcpy(&updated, parameters + i, sizeof(updated));
                double mean = (double)gradient / 10;
                double ideal = initial - 0.001 * mean / (fabs(mean) + 1e-8);
                TEST_ASSERT(fabs(ideal - updated) < 3e-7,
                        "First Adam step differs with batch size ten");
                changed += updated != initial;
            }

            TEST_ASSERT(changed >= NN_COEFFICIENTS + 2
                    && first.model.affine.encoder_weights[0]
                            != prior.affine.encoder_weights[0]
                    && first.model.affine.encoder_bias[0]
                            != prior.affine.encoder_bias[0],
                    "Optimizer did not touch both affine parameter kinds");

            for (size_t c = 0; c < NN_COEFFICIENTS; c++) {
                TEST_ASSERT(first.model.coefficients[0][c]
                        != prior.coefficients[0][c],
                        "Each coefficient must be optimized");
            }
        }
    }

    first.model.coefficients[0][0] = INFINITY;
    TEST_ASSERT(!pbn_network_finite(&first.model)
            && !isfinite(pbn_optimizer_fixed(&first, dataset.records, 10)),
            "Nonfinite parameter or loss missed");
    first.model.coefficients[0][0] = NAN;
    TEST_ASSERT(!pbn_network_finite(&first.model), "NaN parameter missed");
    return true;
}


int main(void) {
    const TestCase cases[] = {
        {"T10 Iris loading, split, normalization and replay", test_dataset},
        {"T01 initial activation and derivative", test_activation},
        {"T02/T04 paired inference and gradients", test_forward_and_gradients},
        {"T03 FP64 central differences", test_numeric_gradient},
        {"T05/T06 frozen control and Adam", test_freeze_and_update},
        {"T07/T08 counts and nonfinite detection", test_counts_and_nonfinite},
        {"PBN T01/T02/T04 polynomials and Horner", test_pbn_polynomials},
        {"PBN T03/T06 FP64 central differences", test_pbn_gradient},
        {"PBN T05/T07/T08/T09 Adam, counts and replay", test_pbn_optimizer}
    };
    const TestSuite suite = {
        .name = "E02", .tests = cases,
        .test_count = sizeof(cases) / sizeof(cases[0])
    };
    size_t passed = 0;
    size_t failed = 0;
    test_run_suite(&suite, &passed, &failed);
    printf("%zu passed, %zu failed\n", passed, failed);
    return failed != 0;
}
