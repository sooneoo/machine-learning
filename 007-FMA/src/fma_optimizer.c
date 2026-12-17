/** @file fma_optimizer.c */
#include "fma/detail.h"
#include "fma/fma_optimizer.h"
#include "nn/detail/random.h"


void fma_initialize(const Fma_Graph *graph, float *p, uint64_t seed) {
    for (size_t i = 0; i < graph->param_count; i++) {
        float draw = (float)(nn_random_next(&seed) >> 40) * 0x1p-24f;
        p[i] = graph->initial[i][0] + (2.0f * draw - 1.0f)
                * graph->initial[i][1];
    }
}


/** @brief Ignore constant adjoints and input adjoints when unrequested. */
static void add(uint8_t id, float value, float *nodes, float *parameters,
        float *inputs) {
    if (id >= FMA_N) {
        nodes[id - FMA_N] += value;
    } else if (id >= FMA_P && id < FMA_C && parameters != NULL) {
        parameters[id - FMA_P] += value;
    } else if (id < FMA_P && inputs != NULL) {
        inputs[id] += value;
    }
}


void fma_backward(const Fma_Graph *graph, const Fma_Plan *plan, const float *x,
        const float *p, const float *values, const float *dlogit,
        float *gradient, float *input_gradient) {
    float adjoint[graph->node_count > 0 ? graph->node_count : 1];

    for (size_t i = 0; i < graph->node_count; i++) {
        adjoint[i] = 0;
    }

    for (size_t j = 0; j < NN_CLASSES; j++) {
        add(graph->outputs[j], dlogit[j], adjoint, gradient, input_gradient);
    }

    for (size_t t = graph->node_count; t-- > 0;) {
        uint8_t i = plan->order[t];
        Fma_Node n = graph->nodes[i];
        float a = fma_read(graph, x, p, values, NULL, n.a);
        float b = fma_read(graph, x, p, values, NULL, n.b);
        float g = adjoint[i];
        add(n.a, g * b, adjoint, gradient, input_gradient);
        add(n.b, g * a, adjoint, gradient, input_gradient);
        add(n.c, g, adjoint, gradient, input_gradient);
    }
}
