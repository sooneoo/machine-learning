/** @file main.c @brief Deterministic FMA graph and dataset verification. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "fma/fma_optimizer.h"
#include "nn/detail/adam.h"
#include "nn/detail/dense.h"
#include "unit/unit.h"

static const float x[NN_INPUT_COUNT] = {0.4f, -0.75f, 1.25f, 0.6f};


static bool forward(char *error, size_t error_size) {
    const Fma_Node nodes[] = {{FMA_N + 1, FMA_N + 1, FMA_P}, {0, 1, 2}};
    const float initial[][2] = {{0, 0}};
    const Fma_Graph graph = {.nodes = nodes, .initial = initial,
        .node_count = 2, .param_count = 1, .outputs = {FMA_N, FMA_N + 1, 3}};
    uint8_t order[2], slot[2];
    Fma_Plan plan = {.order = order, .slot = slot};
    float p[] = {0.25f};
    float logits[NN_CLASSES];
    TEST_ASSERT(fma_prepare(&graph, &plan), "Forward references form a DAG");
    TEST_ASSERT(order[0] == 1 && order[1] == 0, "Topological execution order");
    TEST_ASSERT(plan.slots == 2 && plan.features == 15 && plan.depth == 2
            && plan.parameter_uses == 1, "Graph counts and lifetime");
    fma_logits(&graph, &plan, x, p, logits);
    float h = fmaf(x[0], x[1], x[2]);
    TEST_ASSERT(logits[0] == fmaf(h, h, p[0]) && logits[1] == h
            && logits[2] == x[3], "Repeated node and direct input outputs");
    return true;
}


static bool reject_invalid(char *error, size_t error_size) {
    Fma_Node nodes[] = {{FMA_N + 1, 0, 1}, {FMA_N, 0, 1}};
    const Fma_Graph graph = {.nodes = nodes, .node_count = 2,
        .outputs = {FMA_N, 0, 1}};
    uint8_t order[2], slot[2];
    Fma_Plan plan = {.order = order, .slot = slot};

    TEST_ASSERT(!fma_prepare(&graph, &plan), "Cycle rejected");
    nodes[1].a = UINT8_MAX;
    TEST_ASSERT(!fma_prepare(&graph, &plan), "Out of range node rejected");
    nodes[1].a = FMA_C;
    TEST_ASSERT(!fma_prepare(&graph, &plan), "Missing constant rejected");
    nodes[1].a = FMA_P;
    TEST_ASSERT(!fma_prepare(&graph, &plan), "Missing parameter rejected");
    return true;
}


static bool fused_rounding(char *error, size_t error_size) {
    const Fma_Node node = {0, 1, 2};
    const Fma_Graph graph = {.nodes = &node, .node_count = 1,
        .outputs = {FMA_N, 0, 1}};
    uint8_t order[1], slot[1];
    Fma_Plan plan = {.order = order, .slot = slot};
    const float input[NN_INPUT_COUNT] = {1 + 0x1p-23f, 1 - 0x1p-23f, -1, 0};
    volatile float rounded_product = input[0] * input[1];
    float logits[NN_CLASSES];
    TEST_ASSERT(fma_prepare(&graph, &plan), "Valid single-node graph");
    fma_logits(&graph, &plan, input, NULL, logits);
    TEST_ASSERT(logits[0] == -0x1p-46f && rounded_product + input[2] == 0,
            "The graph uses single-rounding fused multiply-add");
    return true;
}


static double fp64_forward(const Fma_Graph *graph, const Fma_Plan *plan,
        const double *params) {
    double values[FMA_VALUES] = {0};

    for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
        values[i] = x[i];
    }

    for (size_t i = 0; i < graph->param_count; i++) {
        values[FMA_P + i] = params[i];
    }

    for (size_t i = 0; i < graph->const_count; i++) {
        values[FMA_C + i] = graph->constants[i];
    }

    for (size_t j = 0; j < graph->node_count; j++) {
        size_t i = plan->order[j];
        Fma_Node n = graph->nodes[i];
        values[FMA_N + i] = fma(values[n.a], values[n.b], values[n.c]);
    }

    double true_logit = values[graph->outputs[1]];
    double sum = 0.0;

    for (size_t i = 0; i < NN_CLASSES; i++) {
        sum += exp(values[graph->outputs[i]] - true_logit);
    }

    return log(sum);
}


static bool grid(char *error, size_t error_size) {
    size_t primary = 0;
    const float target[NN_CLASSES] = {0, 1, 0};

    for (size_t i = 0; i < fma_candidate_count; i++) {
        const Fma_Candidate *model = &fma_candidates[i];
        const Fma_Graph *graph = &model->graph;
        uint8_t order[FMA_NODES], slots[FMA_NODES];
        Fma_Plan plan = {.order = order, .slot = slots};
        float p[FMA_PARAMETERS], gradient[FMA_PARAMETERS] = {0};
        double reference[FMA_PARAMETERS];
        float values[FMA_NODES], interpreted[NN_CLASSES], full[NN_CLASSES];
        float static_logits[NN_CLASSES], delta[NN_CLASSES];
        TEST_ASSERT_MSG(fma_prepare(graph, &plan), "Invalid graph %s",
                model->name);
        TEST_ASSERT(plan.features == model->mask, "Every input reaches output");
        TEST_ASSERT(plan.slots <= graph->node_count, "Valid peak workspace");
        primary += model->base[0] == '\0';
        fma_initialize(graph, p, 43);
        fma_logits(graph, &plan, x, p, interpreted);
        fma_trace(graph, &plan, x, p, values, full);
        model->direct(x, p, static_logits);
        TEST_ASSERT(memcmp(interpreted, full, sizeof(full)) == 0,
                "Live-slot and full trace must agree");
        TEST_ASSERT(nn_argmax(interpreted) == nn_argmax(static_logits),
                "Direct and interpreted predictions must agree");

        for (size_t j = 0; j < NN_CLASSES; j++) {
            TEST_ASSERT(fabsf(interpreted[j] - static_logits[j]) < 2e-6f,
                    "Direct and interpreted logits must agree");
        }

        nn_loss(full, target, delta);
        fma_backward(graph, &plan, x, p, values, delta, gradient, NULL);

        for (size_t j = 0; j < graph->param_count; j++) {
            reference[j] = p[j];
        }

        for (size_t j = 0; j < graph->param_count; j++) {
            const double step = 1e-4;
            reference[j] = p[j] + step;
            double plus = fp64_forward(graph, &plan, reference);
            reference[j] = p[j] - step;
            double minus = fp64_forward(graph, &plan, reference);
            reference[j] = p[j];
            double expected = (plus - minus) / (2 * step);
            double epsilon = 2e-6 + 2e-4 * fabs(expected);
            TEST_ASSERT_MSG(fabs(gradient[j] - expected) <= epsilon,
                    "%s p%zu gradient %.8g vs %.8g", model->name, j,
                    gradient[j], expected);
        }
    }

    TEST_ASSERT(primary == 350, "The announced FMA grid has 350 graphs");
    return true;
}


/** @brief Train a small candidate for a repeatable, short acceptance check. */
static void learning(const Fma_Candidate *candidate, Dataset *data, float *p) {
    const Fma_Graph *graph = &candidate->graph;
    uint8_t order[FMA_NODES], slots[FMA_NODES];
    Fma_Plan plan = {.order = order, .slot = slots};
    float first[FMA_PARAMETERS] = {0}, second[FMA_PARAMETERS] = {0};
    float fp = 1, sp = 1;
    fma_prepare(graph, &plan);
    fma_initialize(graph, p, 42);

    for (size_t epoch = 0; epoch < 3; epoch++) {
        dataset_shuffle(data);

        for (size_t offset = 0; offset < IRIS_TRAIN_COUNT;) {
            size_t count = IRIS_TRAIN_COUNT - offset;
            float gradient[FMA_PARAMETERS] = {0};
            count = count > 16 ? 16 : count;

            for (size_t i = 0; i < count; i++) {
                const Dataset_Record *record = dataset_record(data);
                float values[FMA_NODES], logits[NN_CLASSES], delta[NN_CLASSES];
                fma_trace(graph, &plan, record->X, p, values, logits);
                nn_loss(logits, record->Y, delta);
                fma_backward(graph, &plan, record->X, p, values, delta,
                        gradient, NULL);
            }

            NN_AdamStep step = nn_adam_step(&fp, &sp, count, 0.001f);
            nn_adam_update(graph->param_count, p, first, second, gradient,
                    step);
            offset += count;
        }
    }
}


static bool reproduce(char *error, size_t error_size) {
    Dataset a, b;
    TEST_ASSERT(dataset_load(&a, IRIS_DEFAULT_PATH, 51, 123), "Load Iris");
    TEST_ASSERT(dataset_load(&b, IRIS_DEFAULT_PATH, 51, 123), "Reload Iris");
    TEST_ASSERT(memcmp(a.records, b.records, sizeof(a.records)) == 0
            && memcmp(a.source_row, b.source_row, sizeof(a.source_row)) == 0,
            "The seed must reproduce data separation and normalization");

    for (size_t j = 0; j < NN_INPUT_COUNT; j++) {
        double sum = 0;

        for (size_t i = 0; i < IRIS_TRAIN_COUNT; i++) {
            sum += a.records[i].X[j];
        }

        TEST_ASSERT(fabs(sum / IRIS_TRAIN_COUNT) < 1e-6,
                "Normalization uses training records");
    }

    float p[FMA_PARAMETERS], q[FMA_PARAMETERS];
    const Fma_Candidate *model = &fma_candidates[2];
    learning(model, &a, p);
    learning(model, &b, q);
    TEST_ASSERT(memcmp(p, q, model->graph.param_count * sizeof(float)) == 0,
            "The seed must reproduce trained parameters");
    return true;
}


int main(void) {
    const TestCase cases[] = {
        {"DAG forward, direct inputs and operand counts", forward},
        {"Cycle and invalid operand rejection", reject_invalid},
        {"Fused versus separately rounded results", fused_rounding},
        {"Direct inference and all compact gradients vs FP64", grid},
        {"Seeded dataset and training reproducibility", reproduce}
    };
    const TestSuite suite = {"FMA", cases, sizeof(cases) / sizeof(cases[0])};
    size_t passed = 0;
    size_t failed = 0;
    test_run_suite(&suite, &passed, &failed);
    printf("%zu passed, %zu failed\n", passed, failed);
    return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
