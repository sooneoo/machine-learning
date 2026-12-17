/** @file budget.c */
#include "rrn/budget.h"
#include "nn/detail/dense.h"


Budget_Layout budget_layout(Budget_Profile profile, unsigned int features,
        bool adaptive) {
    Budget_Layout layout = {.states = profile <= BUDGET_DIAG3 ? 3 : 2};

    for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
        if ((features & (1u << i)) != 0) {
            layout.features[layout.input_count++] = (unsigned char)i;
        }
    }

    layout.recurrent_offset = layout.states * (layout.input_count + 1);

    for (size_t row = 0; row < layout.states; row++) {
        for (size_t col = 0; col < layout.states; col++) {
            bool dense = profile == BUDGET_DENSE3 || profile == BUDGET_DENSE2;
            bool cycle = profile == BUDGET_CYCLE3
                    && col == (row + 1) % layout.states;
            bool triangle = (profile == BUDGET_UPPER2 && row < col)
                    || (profile == BUDGET_LOWER2 && row > col);

            if (!dense && !cycle && !triangle && row != col) {
                continue;
            }

            Budget_Edge edge = {(unsigned char)row, (unsigned char)col, 0, 1};

            if (profile == BUDGET_FIXED2) {
                if (row == 0) {
                    continue;
                }

                edge.index = -1;
                edge.scale = 0.25f;
            } else if (profile == BUDGET_TIED2) {
                layout.recurrent_parameters = 1;
                edge.scale = row == 0 ? 1.0f : -1.0f;
            } else {
                edge.index = (signed char)layout.recurrent_parameters++;
            }

            layout.edges[layout.edge_count++] = edge;
        }
    }

    layout.router_offset = layout.recurrent_offset
            + layout.recurrent_parameters;
    layout.parameters = layout.router_offset
            + (adaptive ? layout.states + 1 : 0);
    return layout;
}


void budget_init(const Budget_Layout *layout, float *p, uint64_t seed) {
    RRN_Network original;
    RRN_Router router;
    rrn_network_init(&original, &router, seed);
    size_t inputs = layout->input_count;

    for (size_t j = 0; j < layout->states; j++) {
        for (size_t i = 0; i < inputs; i++) {
            p[j * inputs + i] = original.wx[j * NN_INPUT_COUNT
                    + layout->features[i]];
        }

        p[layout->states * inputs + j] = original.b[j];
    }

    for (size_t i = 0; i < layout->edge_count; i++) {
        const Budget_Edge *edge = &layout->edges[i];

        if (edge->index >= 0 && edge->scale > 0) {
            p[layout->recurrent_offset + (size_t)edge->index] =
                    original.wh[edge->row * NN_CLASSES + edge->column];
        }
    }

    if (layout->parameters > layout->router_offset) {
        for (size_t j = 0; j < layout->states; j++) {
            p[layout->router_offset + j] = router.w[j];
        }

        p[layout->router_offset + layout->states] = router.b;
    }
}


/** @brief Load a trained, sign-tied, or fixed recurrence coefficient. */
static float coefficient(const Budget_Layout *layout, const float *p,
        Budget_Edge edge) {
    if (edge.index < 0) {
        return edge.scale;
    }

    float value = p[layout->recurrent_offset + (size_t)edge.index];
    return edge.scale > 0 ? value : -value;
}


/** @brief Apply the active affine rows, with optional reference logit. */
static void step(const Budget_Layout *layout, const float *p, const float *x,
        const float *previous, float *h) {
    size_t inputs = layout->input_count;

    for (size_t j = 0; j < layout->states; j++) {
        float sum = p[layout->states * inputs + j];

        for (size_t i = 0; i < inputs; i++) {
            sum += p[j * inputs + i] * x[layout->features[i]];
        }

        h[j] = sum;
    }

    if (layout->states < NN_CLASSES) {
        h[NN_CLASSES - 1] = 0.0f;
    }

    if (previous != NULL) {
        for (size_t i = 0; i < layout->edge_count; i++) {
            Budget_Edge edge = layout->edges[i];
            h[edge.row] += coefficient(layout, p, edge) * previous[edge.column];
        }
    }
}


/** @brief Calculate a discretionary score from the active state only. */
static float score(const Budget_Layout *layout, const float *p,
        const float *h) {
    const float *w = p + layout->router_offset;
    float value = w[layout->states];

    for (size_t j = 0; j < layout->states; j++) {
        value += w[j] * h[j];
    }

    return value;
}


RRN_Result budget_infer(const Budget_Layout *layout, const float *parameters,
        const float input[NN_INPUT_COUNT], size_t steps) {
    float state[2][NN_CLASSES];
    const float *previous = NULL;
    bool adaptive = layout->parameters > layout->router_offset;
    RRN_Result result = {0};

    for (size_t t = 0; t < steps; t++) {
        float *h = state[t % 2];
        step(layout, parameters, input, previous, h);
        previous = h;
        result.steps++;

        if (adaptive && result.steps < steps) {
            result.router_calls++;

            if (score(layout, parameters, h) >= 0.0f) {
                result.stopped_by_router = true;
                break;
            }
        }
    }

    for (size_t j = 0; j < NN_CLASSES; j++) {
        result.logits[j] = previous[j];
    }

    return result;
}


void budget_trace(const Budget_Layout *layout, const float *parameters,
        const Dataset_Record *record, size_t steps, RRN_Trace *trace) {
    const float *previous = NULL;
    bool adaptive = layout->parameters > layout->router_offset;
    float survival = 1.0f;
    trace->expected_loss = 0.0f;
    trace->expected_steps = 0.0f;

    for (size_t t = 0; t < steps; t++) {
        bool final = t + 1 == steps;
        float q = final ? 1.0f : 0.0f;
        float remaining = 1.0f - q;
        float r = 0.0f;
        step(layout, parameters, record->X, previous, trace->h[t]);
        previous = trace->h[t];

        if (adaptive && !final) {
            r = score(layout, parameters, previous);
            float e = expf(-fabsf(r));
            float large = 1.0f / (1.0f + e);
            float small = e / (1.0f + e);
            q = r >= 0 ? large : small;
            remaining = r >= 0 ? small : large;

            if (!isfinite(r)) {
                trace->expected_loss = r;
            }
        }

        trace->score[t] = r;
        trace->stop[t] = q;
        trace->continuation[t] = remaining;
        trace->survival[t] = survival;
        trace->mass[t] = survival * q;
        survival *= remaining;

        if (adaptive || final) {
            float maximum;
            float total = nn_softmax(previous, trace->probabilities[t],
                    &maximum);
            trace->loss[t] = maximum - previous[nn_argmax(record->Y)]
                    + logf(total);
            trace->expected_loss += trace->mass[t] * trace->loss[t];
            trace->expected_steps += trace->mass[t] * (float)(t + 1);
        }
    }

    trace->objective = trace->expected_loss;
}


void budget_gradient(const Budget_Layout *layout, const float *parameters,
        const Dataset_Record *record, size_t steps, const RRN_Trace *trace,
        float *gradient) {
    bool adaptive = layout->parameters > layout->router_offset;
    float recurrence[NN_CLASSES] = {0};
    float future = 0.0f;

    for (size_t t = steps; t-- > 0;) {
        float local[NN_CLASSES];
        float route_delta = 0.0f;

        if (adaptive) {
            bool discretionary = t + 1 < steps;

            if (discretionary) {
                route_delta = trace->survival[t] * trace->stop[t]
                        * trace->continuation[t] * (trace->loss[t] - future);
                gradient[layout->router_offset + layout->states] += route_delta;

                for (size_t j = 0; j < layout->states; j++) {
                    gradient[layout->router_offset + j] +=
                            route_delta * trace->h[t][j];
                }
            }

            future = trace->stop[t] * trace->loss[t]
                    + trace->continuation[t] * future;
        }

        for (size_t j = 0; j < layout->states; j++) {
            float delta = recurrence[j];

            if (adaptive || t + 1 == steps) {
                delta += trace->mass[t]
                        * (trace->probabilities[t][j] - record->Y[j]);
            }

            if (adaptive) {
                delta += parameters[layout->router_offset + j] * route_delta;
            }

            local[j] = delta;
            recurrence[j] = 0.0f;
            gradient[layout->states * layout->input_count + j] += delta;

            for (size_t i = 0; i < layout->input_count; i++) {
                gradient[j * layout->input_count + i] +=
                        delta * record->X[layout->features[i]];
            }
        }

        if (t > 0) {
            for (size_t i = 0; i < layout->edge_count; i++) {
                Budget_Edge edge = layout->edges[i];
                float delta = local[edge.row];
                recurrence[edge.column] += coefficient(layout, parameters, edge)
                        * delta;

                if (edge.index >= 0) {
                    gradient[layout->recurrent_offset + (size_t)edge.index] +=
                            (edge.scale > 0 ? delta : -delta)
                            * trace->h[t - 1][edge.column];
                }
            }
        }
    }
}
