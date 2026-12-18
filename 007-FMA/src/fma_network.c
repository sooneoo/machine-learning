/** @file fma_network.c */
#include <math.h>

#include "fma/detail.h"


static bool valid(const Fma_Graph *g, uint8_t id) {
    if (id < FMA_P) {
        return true;
    }

    if (id < FMA_C) {
        return id - FMA_P < g->param_count;
    }

    if (id < FMA_N) {
        return id - FMA_C < g->const_count;
    }

    return id - FMA_N < g->node_count;
}


/** @brief Sort arbitrary input order and reject a cycle. */
static bool sort_nodes(const Fma_Graph *g, uint8_t *order) {
    bool done[FMA_VALUES] = {0};

    for (size_t i = 0; i < FMA_N; i++) {
        done[i] = valid(g, (uint8_t)i);
    }

    for (size_t t = 0; t < g->node_count; t++) {
        size_t i = 0;

        for (; i < g->node_count; i++) {
            Fma_Node n = g->nodes[i];

            if (!done[FMA_N + i] && done[n.a] && done[n.b] && done[n.c]) {
                break;
            }
        }

        if (i == g->node_count) {
            return false;
        }

        order[t] = (uint8_t)i;
        done[FMA_N + i] = true;
    }

    return true;
}


static void count_operand(Fma_Plan *plan, uint8_t id) {
    if (id >= FMA_P && id < FMA_C) {
        plan->parameter_uses++;
    } else if (id >= FMA_C && id < FMA_N) {
        plan->constant_uses++;
    }
}


bool fma_prepare(const Fma_Graph *g, Fma_Plan *plan) {
    if (g->node_count > FMA_NODES || g->param_count > FMA_PARAMETERS
            || g->const_count > FMA_CONSTANTS
            || (g->node_count > 0 && g->nodes == NULL)
            || (g->const_count > 0 && g->constants == NULL)
            || (g->param_count > 0 && g->initial == NULL)) {
        return false;
    }

    for (size_t i = 0; i < g->node_count; i++) {
        Fma_Node n = g->nodes[i];

        if (!valid(g, n.a) || !valid(g, n.b) || !valid(g, n.c)) {
            return false;
        }
    }

    if (!sort_nodes(g, plan->order)) {
        return false;
    }

    size_t last[FMA_VALUES] = {0};
    size_t depth[FMA_VALUES] = {0};
    bool needed[FMA_VALUES] = {0};
    bool used[FMA_NODES] = {0};
    plan->slots = 0;
    plan->depth = 0;
    plan->peak_live = 0;
    plan->parameter_uses = 0;
    plan->constant_uses = 0;
    plan->features = 0;

    for (size_t i = 0; i < NN_CLASSES; i++) {
        uint8_t output = g->outputs[i];

        if (!valid(g, output)) {
            return false;
        }

        last[output] = g->node_count + 1;
        needed[output] = true;
        count_operand(plan, output);
    }

    for (size_t t = g->node_count; t-- > 0;) {
        uint8_t i = plan->order[t];
        Fma_Node n = g->nodes[i];

        if (!needed[FMA_N + i]) {
            return false;
        }

        const uint8_t operands[] = {n.a, n.b, n.c};

        for (size_t k = 0; k < 3; k++) {
            uint8_t id = operands[k];
            needed[id] = true;

            if (last[id] == 0) {
                last[id] = t + 1;
            }

            count_operand(plan, id);
        }
    }

    for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
        if (needed[i]) {
            plan->features |= 1u << i;
        }
    }

    size_t live = 0;

    for (size_t t = 0; t < g->node_count; t++) {
        uint8_t i = plan->order[t];
        Fma_Node n = g->nodes[i];
        const uint8_t operands[] = {n.a, n.b, n.c};
        size_t level = 0;

        for (size_t k = 0; k < 3; k++) {
            uint8_t id = operands[k];

            if (depth[id] > level) {
                level = depth[id];
            }

            if (id >= FMA_N && last[id] == t + 1
                    && used[plan->slot[id - FMA_N]]) {
                used[plan->slot[id - FMA_N]] = false;
                live--;
            }
        }

        size_t slot = 0;

        while (used[slot]) {
            slot++;
        }

        used[slot] = true;
        plan->slot[i] = (uint8_t)slot;
        depth[FMA_N + i] = level + 1;
        live++;

        if (plan->slots <= slot) {
            plan->slots = slot + 1;
        }

        if (plan->peak_live < live) {
            plan->peak_live = live;
        }
    }

    for (size_t i = 0; i < NN_CLASSES; i++) {
        size_t d = depth[g->outputs[i]];

        if (d > plan->depth) {
            plan->depth = d;
        }
    }

    return true;
}


/** @brief Evaluate with a live-slot mapping or with the full training trace. */
static void evaluate(const Fma_Graph *g, const Fma_Plan *plan, const float *x,
        const float *p, float *values, const uint8_t *slots, float *logits) {
    for (size_t t = 0; t < g->node_count; t++) {
        uint8_t i = plan->order[t];
        Fma_Node n = g->nodes[i];
        float a = fma_read(g, x, p, values, slots, n.a);
        float b = fma_read(g, x, p, values, slots, n.b);
        float c = fma_read(g, x, p, values, slots, n.c);
        values[slots == NULL ? i : slots[i]] = fmaf(a, b, c);
    }

    for (size_t j = 0; j < NN_CLASSES; j++) {
        logits[j] = fma_read(g, x, p, values, slots, g->outputs[j]);
    }
}


void fma_logits(const Fma_Graph *graph, const Fma_Plan *plan,
        const float *x, const float *p, float *logits) {
    float slots[plan->slots > 0 ? plan->slots : 1];
    evaluate(graph, plan, x, p, slots, plan->slot, logits);
}


void fma_trace(const Fma_Graph *graph, const Fma_Plan *plan, const float *x,
        const float *p, float *values, float *logits) {
    evaluate(graph, plan, x, p, values, NULL, logits);
}
