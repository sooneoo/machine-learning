/** @file spn_sensitivity.c */
#include <math.h>
#include "spn/spn_sensitivity.h"
#include "fma/fma_optimizer.h"
#include "hal/hal.h"


static bool trace(const Fma_Graph *g, const Fma_Plan *plan, const float *p,
        const float *x, float *values, float *logits,
        Spn_Diagnostic_Work *work) {
    fma_trace(g, plan, x, p, values, logits);
    work->forward++;
    work->forward_fma += g->node_count * (g->delay ? g->steps : 1);
    for (size_t j = 0; j < g->node_count * (g->delay ? g->steps : 1); j++) {
        if (!isfinite(values[j])) {
            return false;
        }
    }
    for (size_t j = 0; j < NN_CLASSES; j++) {
        if (!isfinite(logits[j])) {
            return false;
        }
    }
    return true;
}


unsigned spn_sensitivity_mask(const Spn_Sensitivity *s, double absolute,
        double relative) {
    double maximum = 0;
    for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
        maximum = fmax(maximum, s->maximum[i]);
    }
    double threshold = fmax(absolute, relative * maximum);
    unsigned mask = 0;
    if (s->finite) {
        for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
            if (s->maximum[i] > threshold) {
                mask |= 1u << i;
            }
        }
    }
    return mask;
}


Spn_Sensitivity spn_sensitivity_graph(const Fma_Graph *g,
        const Fma_Plan *plan, const float *p, const Dataset_Record *records,
        size_t count, bool perturb) {
    Spn_Sensitivity s = {.finite = true};
    double start = 0, end = 0;
    hal_clock(&start);

    for (size_t row = 0; row < count; row++) {
        const float *x = records[row].X;
        float values[FMA_NODES * 8], logits[NN_CLASSES];
        s.work.samples++;
        if (!trace(g, plan, p, x, values, logits, &s.work)) {
            s.finite = false;
            break;
        }
        for (size_t j = 0; j + 1 < NN_CLASSES; j++) {
            float dx[NN_INPUT_COUNT] = {0}, delta[NN_CLASSES] = {0};
            delta[j] = 1;
            delta[NN_CLASSES-1] = -1;
            fma_backward(g, plan, x, p, values, delta, NULL, dx);
            s.work.backward++;
            s.work.backward_nodes += g->node_count * (g->delay ? g->steps : 1);
            for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
                if (!isfinite(dx[i])) {
                    s.finite = false;
                } else {
                    s.maximum[i] = fmax(s.maximum[i], fabsf(dx[i]));
                    s.rms[i] += (double)dx[i]*dx[i];
                }
            }
        }
        if (perturb) {
            for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
                float changed[NN_INPUT_COUNT];
                for (size_t j = 0; j < NN_INPUT_COUNT; j++) {
                    changed[j] = x[j];
                }
                float plus[NN_CLASSES], minus[NN_CLASSES];
                changed[i] = x[i] + 0.01f;
                bool ok = trace(g, plan, p, changed, values, plus, &s.work);
                changed[i] = x[i] - 0.01f;
                ok = trace(g, plan, p, changed, values, minus, &s.work) && ok;
                s.work.samples += 2;
                if (!ok) {
                    s.finite = false;
                    continue;
                }
                for (size_t k = 0; k+1 < NN_CLASSES; k++) {
                    double a = (double)plus[k]-plus[NN_CLASSES-1];
                    double b = (double)minus[k]-minus[NN_CLASSES-1];
                    double value = fabs(a-b)/0.02;
                    s.perturbation[i] = fmax(s.perturbation[i], value);
                    s.zero_differences[i] += a == b;
                }
            }
        }
        if (!s.finite) {
            break;
        }
    }

    double maximum = 0;
    for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
        s.rms[i] = sqrt(s.rms[i]/(2.0*count));
        maximum = fmax(maximum, s.maximum[i]);
    }
    s.threshold = fmax(1e-6, 1e-4*maximum);
    s.mask = spn_sensitivity_mask(&s, 1e-6, 1e-4);
    s.nonzero = spn_sensitivity_mask(&s, 0, 0);
    hal_clock(&end);
    s.work.seconds = end-start;
    return s;
}


Spn_Sensitivity spn_sensitivity(const Spn_Network *self,
        const Dataset_Record *records, size_t count, bool perturb) {
    Fma_Graph g = spn_graph(self);
    Fma_Plan plan = spn_plan(self);
    return spn_sensitivity_graph(&g, &plan, self->p, records, count, perturb);
}
