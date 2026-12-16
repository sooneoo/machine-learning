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
    Dataset first = {.rng_state = 7};
    Dataset replay = {.rng_state = 7};
    unsigned int covered_hops = 0;

    for (size_t sample = 0; sample < 128; sample++) {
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
        TEST_ASSERT(hops >= 1 && hops <= NN_MAX_HOPS
                && encoded == (float)hops / NN_MAX_HOPS,
                "Invalid hop encoding");
        covered_hops |= 1u << hops;

        for (size_t step = 0; step < hops; step++) {
            expected = edges[expected];
        }

        for (size_t node = 0; node < NN_NODES; node++) {
            TEST_ASSERT(value->Y[node] == (float)(node == expected),
                    "Target must identify only the reachable destination");
        }
    }

    TEST_ASSERT(covered_hops == 0x1eu, "All four hop counts must appear");
    return true;
}


static void tie_layers(FF_Network *ff, const R_Network *r) {
    for (size_t step = 0; step < NN_STEPS; step++) {
        memcpy(ff->hidden_weights[step], r->hidden_weights,
                sizeof(r->hidden_weights));
        memcpy(ff->hidden_bias[step], r->hidden_bias, sizeof(r->hidden_bias));
    }
}


static bool test_tied_inference(char *error, size_t error_size) {
    FF_Network ff;
    R_Network r;
    Dataset dataset = {.rng_state = 5};
    ff_network_init(&ff, 42);
    r_network_init(&r, 42);
    TEST_ASSERT(memcmp(ff.hidden_weights[1], r.hidden_weights,
            sizeof(r.hidden_weights)) != 0, "Untied layers must differ");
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
    single.hidden_bias[0] = 0.2f;
    single.decoder_weights[0] = 1.0f;
    r_network_trace(&single, record->X, &trace);
    float expected = tanhf(0.8f);

    for (size_t step = 1; step <= NN_STEPS; step++) {
        expected = tanhf(0.2f + 0.55f * expected);
        TEST_ASSERT(fabsf(trace.state[step][0] - expected) < 1e-7f,
                "Each recurrent step must consume the previous state");
    }

    TEST_ASSERT(fabsf(trace.logits[0] - expected) < 1e-7f,
            "The decoder must consume the fourth state");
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


/** @brief Compare full-size backpropagation to tied and finite differences. */
static bool test_gradients(char *error, size_t error_size) {
    FF_Optimizer ff;
    R_Optimizer r;
    Dataset a = {.rng_state = 31};
    Dataset b = {.rng_state = 31};
    Dataset ref = {.rng_state = 31};
    const Dataset_Record *record = dataset_record(&ref);
    ff_optimizer_init(&ff, 42);
    r_optimizer_init(&r, 42);
    tie_layers(&ff.model, &r.model);
    double f_loss = ff_optimizer_backward(&ff, &a, 1);
    double r_loss = r_optimizer_backward(&r, &b, 1);
    TEST_ASSERT(f_loss == r_loss, "Tied losses must agree");
    size_t entries = NN_HIDDEN_COUNT * NN_HIDDEN_COUNT;

    for (size_t i = 0; i < entries; i++) {
        float sum = 0.0f;

        for (size_t step = 0; step < NN_STEPS; step++) {
            sum += ff.gradient.hidden_weights[step][i];
        }

        TEST_ASSERT(fabsf(sum - r.gradient.hidden_weights[i]) < 2e-7f,
                "A shared gradient must equal the sum of all layer gradients");
    }

    float *weights[] = {
        &r.model.encoder_weights[nn_argmax(record->X)],
        &r.model.hidden_weights[0],
        &r.model.decoder_weights[nn_argmax(record->Y) * NN_HIDDEN_COUNT],
        &ff.model.hidden_weights[2][0]
    };
    float expected[] = {
        r.gradient.encoder_weights[nn_argmax(record->X)],
        r.gradient.hidden_weights[0],
        r.gradient.decoder_weights[nn_argmax(record->Y) * NN_HIDDEN_COUNT],
        ff.gradient.hidden_weights[2][0]
    };

    for (size_t i = 0; i < sizeof(expected) / sizeof(expected[0]); i++) {
        float original = *weights[i];
        float probe[2];
        const float h = 0.01f;

        for (size_t side = 0; side < 2; side++) {
            float logits[NN_NODES];
            float delta[NN_NODES];
            *weights[i] = original + (side == 0 ? h : -h);

            if (i == 3) {
                ff_network_logits(&ff.model, record->X, logits);
            } else {
                r_network_logits(&r.model, record->X, logits);
            }

            probe[side] = nn_loss(logits, record->Y, delta);
        }

        *weights[i] = original;
        float numeric = (probe[0] - probe[1]) / (2.0f * h);
        TEST_ASSERT_MSG(fabsf(numeric - expected[i]) < 3e-4f,
                "Gradient %zu differs: analytic %.7f versus numeric %.7f",
                i, expected[i], numeric);
    }

    return true;
}


static bool test_batch_adam(char *error, size_t error_size) {
    R_Optimizer r;
    Dataset a = {.rng_state = 105};
    Dataset b = {.rng_state = 105};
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
        {"tied inference, four steps and trace agreement", test_tied_inference},
        {"stable softmax and cross-entropy", test_softmax},
        {"shared and numerical gradients", test_gradients},
        {"batch mean and Adam updates", test_batch_adam}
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
