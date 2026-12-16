/** @file main.c
 *  @brief Deterministic checks of records, inference, gradients and Adam.
 */
#include <math.h>
#include <string.h>

#include "dataset/dataset.h"
#include "ff/ff_optimizer.h"
#include "nn/detail/dense.h"
#include "recursive/r_optimizer.h"
#include "unit/unit.h"


static bool test_dataset(char *error, size_t error_size) {
    Dataset first = {.rng_state = 7, .max_hops = NN_MAX_HOPS};
    Dataset replay = {.rng_state = 7, .max_hops = NN_MAX_HOPS};
    size_t histogram[NN_MAX_HOPS + 1] = {0};
    bool self_loop = false;
    bool two_cycle = false;

    for (size_t sample = 0; sample < 17000; sample++) {
        const Dataset_Record *value = dataset_record(&first);
        const Dataset_Record *same = dataset_record(&replay);
        TEST_ASSERT(value == &first.record && same == &replay.record,
                "The dataset must return its own reusable buffer");
        TEST_ASSERT(memcmp(value->X, same->X, sizeof(value->X)) == 0
                && memcmp(value->Y, same->Y, sizeof(value->Y)) == 0,
                "Separate instances with the same seed must replay alike");

        size_t edges[NN_NODES];

        for (size_t row = 0; row <= NN_NODES; row++) {
            size_t ones = 0;

            for (size_t col = 0; col < NN_NODES; col++) {
                float entry = value->X[row * NN_NODES + col];
                TEST_ASSERT(entry == 0.0f || entry == 1.0f, "Nonbinary input");
                ones += entry == 1.0f;
            }

            TEST_ASSERT(ones == 1, "Each graph row and start must be one-hot");

            if (row < NN_NODES) {
                edges[row] = nn_argmax(value->X + row * NN_NODES);
            }
        }

        size_t expected = nn_argmax(value->X + NN_NODES * NN_NODES);
        float encoded = value->X[NN_INPUT_COUNT - 1];
        size_t hops = (size_t)(encoded * NN_MAX_HOPS);
        TEST_ASSERT(hops <= NN_MAX_HOPS
                && encoded == (float)hops / NN_MAX_HOPS,
                "Invalid hop encoding");
        histogram[hops]++;

        for (size_t node = 0; node < NN_NODES; node++) {
            self_loop |= edges[node] == node;
            two_cycle |= edges[node] != node && edges[edges[node]] == node;
        }

        for (size_t step = 0; step < hops; step++) {
            expected = edges[expected];
        }

        for (size_t node = 0; node < NN_NODES; node++) {
            TEST_ASSERT(value->Y[node] == (float)(node == expected),
                    "Target must identify only the reachable destination");
        }
    }

    TEST_ASSERT(self_loop && two_cycle, "Cycles and self-loops must occur");

    for (size_t hop = 0; hop <= NN_MAX_HOPS; hop++) {
        TEST_ASSERT(histogram[hop] > 850 && histogram[hop] < 1150,
                "Hop histogram differs from approximate uniformity");
    }
    return true;
}


static void tie_layers(FF_Network *ff, const R_Network *r) {
    for (size_t step = 0; step < NN_STEPS; step++) {
        memcpy(ff->hidden_weights[step], r->hidden_weights,
                sizeof(r->hidden_weights));
        memcpy(ff->input_weights[step], r->input_weights,
                sizeof(r->input_weights));
        memcpy(ff->hidden_bias[step], r->hidden_bias, sizeof(r->hidden_bias));
    }
}


static bool test_tied_inference(char *error, size_t error_size) {
    FF_Network ff;
    R_Network r;
    Dataset dataset = {.rng_state = 5, .max_hops = NN_MAX_HOPS};
    ff_network_init(&ff, 42);
    r_network_init(&r, 42);
    if (NN_STEPS > 1) {
        TEST_ASSERT(memcmp(ff.hidden_weights[NN_STEPS - 1], r.hidden_weights,
                sizeof(r.hidden_weights)) != 0, "Untied layers must differ");
    }

    r.hidden_bias[0] = 0.125f;
    tie_layers(&ff, &r);

    for (size_t sample = 0; sample < 8; sample++) {
        const Dataset_Record *record = dataset_record(&dataset);
        NN_Trace a;
        NN_Trace b;
        float logits[NN_NODES];
        float f[NN_NODES];
        float g[NN_NODES];
        ff_network_trace(&ff, record->X, &a);
        r_network_trace(&r, record->X, &b);
        ff_network_logits(&ff, record->X, logits);
        TEST_ASSERT(memcmp(logits, a.logits, sizeof(logits)) == 0,
                "Feedforward trace must preserve logits");
        r_network_logits(&r, record->X, logits);
        TEST_ASSERT(memcmp(logits, b.logits, sizeof(logits)) == 0,
                "Recurrent trace must preserve logits");
        TEST_ASSERT(memcmp(a.state, b.state, sizeof(a.state)) == 0,
                "All tied states must agree");
        ff_network_forward(&ff, record->X, f);
        r_network_forward(&r, record->X, g);
        TEST_ASSERT(memcmp(f, g, sizeof(f)) == 0, "Probabilities must agree");
    }

    R_Network single = {0};
    NN_Trace trace;
    const Dataset_Record *record = dataset_record(&dataset);
    single.encoder_bias[0] = 0.8f;
    single.hidden_weights[0] = 0.55f;
    single.input_weights[0] = -0.37f;
    single.hidden_bias[0] = 0.2f;
    single.decoder_weights[0] = 1.0f;
    r_network_trace(&single, record->X, &trace);
    const float h0 = tanhf(0.8f);
    float expected = h0;
    TEST_ASSERT(trace.state[0][0] == h0, "Encoder state must be preserved");

    for (size_t step = 1; step <= NN_STEPS; step++) {
        expected = tanhf(0.2f + 0.55f * expected - 0.37f * h0);
        TEST_ASSERT(fabsf(trace.state[step][0] - expected) < 1e-7f,
                "Each recurrent step must consume the previous state");
    }

    TEST_ASSERT(fabsf(trace.logits[0] - expected) < 1e-7f,
            "The decoder must consume the final state");
    return true;
}


static bool test_softmax(char *error, size_t error_size) {
    float logits[NN_NODES] = {0};
    float shifted[NN_NODES];
    float target[NN_NODES] = {[1] = 1.0f};
    float first[NN_NODES];
    float second[NN_NODES];
    float peak;
    logits[1] = -2000.0f;
    logits[2] = 2.0f;

    for (size_t i = 0; i < NN_NODES; i++) {
        shifted[i] = logits[i] + 1000.0f;
    }

    float loss = nn_loss(logits, target, first);
    float shifted_loss = nn_loss(shifted, target, second);
    TEST_ASSERT(isfinite(loss) && loss > 2000.0f && loss == shifted_loss,
            "Cross-entropy must survive a zero rounded target probability");
    TEST_ASSERT(memcmp(first, second, sizeof(first)) == 0,
            "Gradient must be invariant to constant shifts");
    nn_softmax(logits, first, &peak);
    double sum = 0.0;

    for (size_t i = 0; i < NN_NODES; i++) {
        sum += first[i];
    }

    TEST_ASSERT(fabs(sum - 1.0) < 2e-7, "Probabilities must sum to one");
    return true;
}


/** @brief Independent FP64 reference with one scalar perturbed. */
static double ref_value(const float *parameter, const float *probe,
        double offset) {
    return (double)*parameter + (parameter == probe ? offset : 0.0);
}


static double ref_loss(const FF_Network *ff, const R_Network *r,
        const Dataset_Record *record, const float *probe, double offset) {
    const float *ew = ff ? ff->encoder_weights : r->encoder_weights;
    const float *eb = ff ? ff->encoder_bias : r->encoder_bias;
    const float *dw = ff ? ff->decoder_weights : r->decoder_weights;
    const float *db = ff ? ff->decoder_bias : r->decoder_bias;
    double h[NN_STEPS + 1][NN_HIDDEN_COUNT];
    double logits[NN_NODES];

    for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
        double sum = ref_value(eb + j, probe, offset);

        for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
            sum += ref_value(ew + j * NN_INPUT_COUNT + i, probe, offset)
                    * record->X[i];
        }

        h[0][j] = tanh(sum);
    }

    for (size_t k = 0; k < NN_STEPS; k++) {
        const float *w = ff ? ff->hidden_weights[k] : r->hidden_weights;
        const float *u = ff ? ff->input_weights[k] : r->input_weights;
        const float *b = ff ? ff->hidden_bias[k] : r->hidden_bias;

        for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
            size_t row = j * NN_HIDDEN_COUNT;
            double sum = ref_value(b + j, probe, offset);

            for (size_t i = 0; i < NN_HIDDEN_COUNT; i++) {
                sum += ref_value(w + row + i, probe, offset) * h[k][i]
                        + ref_value(u + row + i, probe, offset) * h[0][i];
            }

            h[k + 1][j] = tanh(sum);
        }
    }

    double maximum = -INFINITY;

    for (size_t j = 0; j < NN_NODES; j++) {
        logits[j] = ref_value(db + j, probe, offset);

        for (size_t i = 0; i < NN_HIDDEN_COUNT; i++) {
            logits[j] += ref_value(dw + j * NN_HIDDEN_COUNT + i, probe, offset)
                    * h[NN_STEPS][i];
        }

        maximum = fmax(maximum, logits[j]);
    }

    double sum = 0.0;

    for (size_t j = 0; j < NN_NODES; j++) {
        sum += exp(logits[j] - maximum);
    }

    return maximum - logits[nn_argmax(record->Y)] + log(sum);
}


static bool test_gradients(char *error, size_t error_size) {
    FF_Optimizer ff;
    R_Optimizer r;
    Dataset dataset = {.rng_state = 31, .min_hops = 16, .max_hops = 16};
    const Dataset_Record *record = dataset_record(&dataset);
    ff_optimizer_init(&ff, 42);
    r_optimizer_init(&r, 42);
    tie_layers(&ff.model, &r.model);
    double f_loss = ff_optimizer_fixed(&ff, record, 1);
    double r_loss = r_optimizer_fixed(&r, record, 1);
    TEST_ASSERT(f_loss == r_loss, "Tied losses must agree");

    for (size_t i = 0; i < NN_HIDDEN_COUNT * NN_HIDDEN_COUNT; i++) {
        float w = 0.0f;
        float u = 0.0f;

        for (size_t k = 0; k < NN_STEPS; k++) {
            w += ff.gradient.hidden_weights[k][i];
            u += ff.gradient.input_weights[k][i];
        }

        TEST_ASSERT(fabsf(w - r.gradient.hidden_weights[i]) < 2e-7f
                && fabsf(u - r.gradient.input_weights[i]) < 2e-7f,
                "Shared W and U must sum the matching layer gradients");
    }

    for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
        float bias = 0.0f;

        for (size_t k = 0; k < NN_STEPS; k++) {
            bias += ff.gradient.hidden_bias[k][j];
        }

        TEST_ASSERT(fabsf(bias - r.gradient.hidden_bias[j]) < 2e-7f,
                "Shared bias must sum the matching layer gradients");
    }

    TEST_ASSERT(memcmp(ff.gradient.encoder_weights, r.gradient.encoder_weights,
            sizeof(r.gradient.encoder_weights)) == 0,
            "Tied encoder gradients must agree");
    double worst = 0.0;
    double scaled = 0.0;
    size_t target_row = nn_argmax(record->Y) * NN_HIDDEN_COUNT;
    const double epsilon = 1e-4;

    for (size_t model = 0; model < 2; model++) {
        const FF_Network *f = model == 0 ? &ff.model : NULL;
        const R_Network *r_model = model == 1 ? &r.model : NULL;
        size_t layers = model == 0 ? NN_STEPS : 1;

        for (size_t k = 0; k < layers; k++) {
#define PROBE(member, index) (f ? &f->member[index] : &r_model->member[index])
#define GRAD(member, index) \
    (f ? ff.gradient.member[index] : r.gradient.member[index])
            const float *parameters[] = {
                PROBE(encoder_weights, NN_INPUT_COUNT - 1),
                PROBE(encoder_bias, 0), PROBE(decoder_weights, target_row),
                PROBE(decoder_bias, target_row / NN_HIDDEN_COUNT),
                f ? &f->hidden_weights[k][0] : &r_model->hidden_weights[0],
                f ? &f->input_weights[k][0] : &r_model->input_weights[0],
                f ? &f->hidden_bias[k][0] : &r_model->hidden_bias[0]
            };
            const float expected[] = {
                GRAD(encoder_weights, NN_INPUT_COUNT - 1),
                GRAD(encoder_bias, 0), GRAD(decoder_weights, target_row),
                GRAD(decoder_bias, target_row / NN_HIDDEN_COUNT),
                f ? ff.gradient.hidden_weights[k][0]
                        : r.gradient.hidden_weights[0],
                f ? ff.gradient.input_weights[k][0]
                        : r.gradient.input_weights[0],
                f ? ff.gradient.hidden_bias[k][0] : r.gradient.hidden_bias[0]
            };
#undef PROBE
#undef GRAD
            const size_t probes = sizeof(expected) / sizeof(expected[0]);

            for (size_t j = 0; j < probes; j++) {
                double plus = ref_loss(f, r_model, record, parameters[j],
                        epsilon);
                double minus = ref_loss(f, r_model, record, parameters[j],
                        -epsilon);
                double numeric = (plus - minus) / (2 * epsilon);
                double deviation = fabs(expected[j] - numeric);
                double tolerance = 2e-6 + 2e-4 * fabs(numeric);
                TEST_ASSERT_MSG(deviation <= tolerance,
                        "Gradient model %zu step %zu item %zu: %.9g vs %.9g",
                        model, k, j, expected[j], numeric);
                worst = fmax(worst, deviation);
                scaled = fmax(scaled, deviation / tolerance);
            }
        }
    }

    if (NN_STEPS == 1) {
        TEST_ASSERT(sizeof(ff.gradient) == sizeof(r.gradient)
                && memcmp(&ff.gradient, &r.gradient, sizeof(r.gradient)) == 0,
                "Depth-one gradients must agree");
        ff_optimizer_update(&ff, 0.001f);
        r_optimizer_update(&r, 0.001f);
        TEST_ASSERT(sizeof(ff.model) == sizeof(r.model)
                && memcmp(&ff.model, &r.model, sizeof(r.model)) == 0,
                "Depth-one Adam updates must agree");
        TEST_ASSERT(memcmp(&ff.first, &r.first, sizeof(r.first)) == 0
                && memcmp(&ff.second, &r.second, sizeof(r.second)) == 0,
                "Depth-one Adam moments must agree");
    }

    printf("  FP64 maximum deviation %.9g, tolerance fraction %.9g\n",
            worst, scaled);
    return true;
}


static bool test_counts(char *error, size_t error_size) {
    if (NN_STEPS == 4) {
        TEST_ASSERT(sizeof(FF_Network) == 51600 * sizeof(float),
                "Incorrect feedforward count");
    }

    TEST_ASSERT(sizeof(R_Network) == 26832 * sizeof(float),
            "Incorrect recurrent count");
    return true;
}


static bool test_overfit(char *error, size_t error_size) {
    enum { SAMPLES = 32, UPDATES = 512 };
    Dataset_Record records[SAMPLES];
    Dataset data = {.rng_state = 204, .max_hops = NN_MAX_HOPS};
    FF_Optimizer ff;
    R_Optimizer r;

    if (NN_STEPS != 4) {
        return true;
    }

    for (size_t i = 0; i < SAMPLES; i++) {
        records[i] = *dataset_record(&data);

        for (size_t j = 0; j < i; j++) {
            TEST_ASSERT(memcmp(records[i].X, records[j].X,
                    sizeof(records[i].X)) != 0, "Overfit inputs must differ");
        }
    }

    ff_optimizer_init(&ff, 42);
    r_optimizer_init(&r, 42);

    for (size_t i = 0; i < UPDATES; i++) {
        ff_optimizer_fixed(&ff, records, SAMPLES);
        r_optimizer_fixed(&r, records, SAMPLES);
        ff_optimizer_update(&ff, 0.01f);
        r_optimizer_update(&r, 0.01f);
    }

    double f_loss = ff_optimizer_fixed(&ff, records, SAMPLES);
    double r_loss = r_optimizer_fixed(&r, records, SAMPLES);
    size_t f_correct = 0;
    size_t r_correct = 0;

    for (size_t i = 0; i < SAMPLES; i++) {
        float f[NN_NODES];
        float g[NN_NODES];
        ff_network_logits(&ff.model, records[i].X, f);
        r_network_logits(&r.model, records[i].X, g);
        f_correct += nn_argmax(f) == nn_argmax(records[i].Y);
        r_correct += nn_argmax(g) == nn_argmax(records[i].Y);
    }

    printf("  Overfit %d updates: FF %.8g %zu/%d, R %.8g %zu/%d\n",
            UPDATES, f_loss, f_correct, SAMPLES, r_loss, r_correct, SAMPLES);
    TEST_ASSERT(f_loss < 0.01 && r_loss < 0.01
            && f_correct == SAMPLES && r_correct == SAMPLES,
            "Overfit target was not reached within fixed budget");
    return true;
}


static bool test_batch_adam(char *error, size_t error_size) {
    R_Optimizer r;
    Dataset a = {.rng_state = 105, .max_hops = NN_MAX_HOPS};
    Dataset b = {.rng_state = 105, .max_hops = NN_MAX_HOPS};
    r_optimizer_init(&r, 42);
    double first_loss = r_optimizer_backward(&r, &a, 1);
    double first_gradient = r.gradient.decoder_bias[0];
    double next_loss = r_optimizer_backward(&r, &a, 1);
    double next_gradient = r.gradient.decoder_bias[0];
    double batch_loss = r_optimizer_backward(&r, &b, 2);
    TEST_ASSERT(fabs(batch_loss - (first_loss + next_loss) / 2.0) < 1e-10,
            "A batch loss must average its sample losses");
    TEST_ASSERT(fabs(r.gradient.decoder_bias[0]
            - (first_gradient + next_gradient)) < 1e-7,
            "Batch stores the sum until the Adam update");
    const double beta1 = (double)0.9f;
    const double beta2 = (double)0.999f;
    double m = 0.0;
    double v = 0.0;
    double expected = 0.0;

    for (size_t step = 1; step <= 2; step++) {
        double g = r.gradient.decoder_bias[0] / (double)r.count;
        m = beta1 * m + (1.0 - beta1) * g;
        v = beta2 * v + (1.0 - beta2) * g * g;
        double m_hat = m / (1.0 - pow(beta1, (double)step));
        double v_hat = v / (1.0 - pow(beta2, (double)step));
        expected -= 0.1 * m_hat / (sqrt(v_hat) + 1e-8);
        r_optimizer_update(&r, 0.1f);
        TEST_ASSERT(fabs(r.model.decoder_bias[0] - expected) < 6e-6,
                "Adam must advance and bias-correct its moments per batch");
        TEST_ASSERT(r.count == 0, "An update must consume the prepared count");
        r_optimizer_backward(&r, &b, 2);
    }

    r_optimizer_init(&r, 42);
    r.model = (R_Network){0};
    r_optimizer_backward(&r, &b, 1);
    r_optimizer_update(&r, 0.1f);
    TEST_ASSERT(r.model.hidden_weights[0] == 0.0f
            && r.first.hidden_weights[0] == 0.0f
            && r.second.hidden_weights[0] == 0.0f,
            "A zero first gradient must leave that parameter and moments zero");
    return true;
}


int main(void) {
    const TestCase cases[] = {
        {"dataset replay, one-hot encoding and targets", test_dataset},
        {"tied inference and trace agreement", test_tied_inference},
        {"stable softmax and cross-entropy", test_softmax},
        {"shared and numerical gradients", test_gradients},
        {"batch mean and Adam updates", test_batch_adam},
        {"parameter counts", test_counts},
        {"fixed-set overfit", test_overfit}
    };
    const TestSuite suite = {
        .name = "recursive-nn", .tests = cases,
        .test_count = sizeof(cases) / sizeof(cases[0])
    };
    size_t passed = 0;
    size_t failed = 0;
    test_run_suite(&suite, &passed, &failed);
    printf("%zu passed, %zu failed\n", passed, failed);
    return failed != 0;
}
