/** @file spn_simplify.c */
#include <math.h>
#include <string.h>
#include "spn/spn_simplify.h"
#include "fma/fma_optimizer.h"
#include "nn/detail/dense.h"
#include "hal/hal.h"


const char *spn_rewrite_name(Spn_Rewrite_Kind kind) {
    static const char *names[] = {"zero_product","identity","constant_fold",
        "duplicate"};
    return names[kind];
}


static void replace(Spn_Network *n, Spn_Id from, Spn_Id to) {
    for (size_t j = 0; j < NN_CLASSES; j++) {
        if (n->outputs[j] == from) {
            n->outputs[j] = to;
        }
    }
    for (size_t i = 0; i < n->nodes_count; i++) {
        Spn_Node *v = &n->nodes[i];
        if (v->a == from) {
            v->a = to;
        }
        if (v->b == from) {
            v->b = to;
        }
        if (v->c == from) {
            v->c = to;
        }
    }
}


/** @brief Choose the first exact rule in deterministic topological order. */
static bool rewrite(Spn_Network *n, Spn_Rewrite *r, const char **error) {
    for (size_t t = 0; t < n->nodes_count; t++) {
        Spn_Node v = n->nodes[n->order[t]];
        bool protected = false;
        for (size_t j=0;j<n->nodes_count;j++) {
            Spn_Node w=n->nodes[j];
            Spn_Id ref=v.id|SPN_DELAY;
            protected |= w.a==ref || w.b==ref || w.c==ref;
        }
        if (protected || ((v.a|v.b|v.c)&SPN_DELAY)) continue;
        float a = 0, b = 0, c = 0;
        bool ca = spn_constant_value(n,v.a,&a);
        bool cb = spn_constant_value(n,v.b,&b);
        bool cc = spn_constant_value(n,v.c,&c);
        r->removed = v.id;

        if ((ca && a == 0) || (cb && b == 0)) {
            r->kind = SPN_ZERO_PRODUCT;
            r->replacement = v.c;
            return true;
        }

        if (cc && c == 0 && ((ca && a == 1) || (cb && b == 1))) {
            r->kind = SPN_IDENTITY;
            r->replacement = ca && a == 1 ? v.b : v.a;
            return true;
        }

        if (ca && cb && cc) {
            r->kind = SPN_CONSTANT_FOLD;
            float value = fmaf(a,b,c);
            if (!isfinite(value)) {
                *error = "constant_nonfinite";
            } else if (!spn_constant_intern(n,value,&r->replacement)) {
                *error = "constant_capacity";
            }
            return true;
        }

        for (size_t k = 0; k < t; k++) {
            Spn_Node old = n->nodes[n->order[k]];
            if (old.a == v.a && old.b == v.b && old.c == v.c) {
                r->kind = SPN_DUPLICATE;
                r->replacement = old.id;
                return true;
            }
        }
    }

    return false;
}


static bool close_value(double a, double b, double *gap) {
    if (!isfinite(a) || !isfinite(b)) {
        return false;
    }
    double difference = fabs(a-b);
    *gap = fmax(*gap, difference);
    return difference <= 1e-6 + 1e-5*fmax(fabs(a),fabs(b));
}


static bool evaluate(const Spn_Network *n, const Dataset_Record *row,
        float *logits, float *gradient, double *loss,
        Spn_Diagnostic_Work *work) {
    Fma_Graph g = spn_graph(n);
    Fma_Plan plan = spn_plan(n);
    float values[SPN_NODES * 8], delta[NN_CLASSES];
    fma_trace(&g,&plan,row->X,n->p,values,logits);
    work->samples++;
    work->forward++;
    work->forward_fma += spn_work(n);
    for (size_t j = 0; j < spn_work(n); j++) {
        if (!isfinite(values[j])) {
            return false;
        }
    }
    for (size_t j = 0; j < NN_CLASSES; j++) {
        if (!isfinite(logits[j])) {
            return false;
        }
    }
    *loss = nn_loss(logits,row->Y,delta);
    if (!isfinite(*loss)) {
        return false;
    }
    fma_backward(&g,&plan,row->X,n->p,values,delta,gradient,NULL);
    work->backward++;
    work->backward_nodes += spn_work(n);
    for (size_t j = 0; j < n->param_count; j++) {
        if (!isfinite(gradient[j])) {
            return false;
        }
    }
    return true;
}


static bool equivalent(const Spn_Optimizer *original, const Spn_Optimizer *next,
        const Dataset *data, Spn_Simplify_Report *report) {
    const Spn_Network *a = &original->network, *b = &next->network;
    size_t map[SPN_PARAMS];

    for (size_t j = 0; j < a->param_count; j++) {
        size_t i = spn_parameter_index(b,a->ids[j]);
        map[j] = i;
        if (i != SIZE_MAX && (a->p[j] != b->p[i]
                || memcmp(a->initial[j],b->initial[i],sizeof(a->initial[j]))
                || memcmp(&original->adam[j],&next->adam[i],sizeof(Spn_Adam)))) {
            report->reason = "parameter_state";
            return false;
        }
    }

    float low[NN_INPUT_COUNT], high[NN_INPUT_COUNT];
    for (size_t j = 0; j < NN_INPUT_COUNT; j++) {
        low[j] = high[j] = data->records[0].X[j];
        for (size_t i = 1; i < IRIS_TRAIN_COUNT; i++) {
            low[j] = fminf(low[j],data->records[i].X[j]);
            high[j] = fmaxf(high[j],data->records[i].X[j]);
        }
    }

    uint64_t rng = UINT64_C(0x20dd128b97fc55e1);
    for (size_t i = 0; i < IRIS_TRAIN_COUNT+IRIS_VALIDATION_COUNT+16; i++) {
        Dataset_Record probe = {0};
        const Dataset_Record *row;
        if (i < IRIS_TRAIN_COUNT+IRIS_VALIDATION_COUNT) {
            row = &data->records[i];
        } else {
            for (size_t j = 0; j < NN_INPUT_COUNT; j++) {
                float draw = (float)(nn_random_next(&rng)>>40)*0x1p-24f;
                probe.X[j] = low[j]+draw*(high[j]-low[j]);
            }
            probe.Y[i%NN_CLASSES] = 1;
            row = &probe;
            report->probes++;
        }

        float la[NN_CLASSES], lb[NN_CLASSES];
        float ga[SPN_PARAMS] = {0}, gb[SPN_PARAMS] = {0};
        double ce_a, ce_b;
        if (!evaluate(a,row,la,ga,&ce_a,&report->work)
                || !evaluate(b,row,lb,gb,&ce_b,&report->work)) {
            report->reason = "nonfinite";
            return false;
        }
        if (nn_argmax(la) != nn_argmax(lb)) {
            report->reason = "class";
            return false;
        }
        for (size_t j = 0; j < NN_CLASSES; j++) {
            if (!close_value(la[j],lb[j],&report->logit_gap)) {
                report->reason = "logit";
                return false;
            }
            if (!close_value((double)la[j]-la[2],(double)lb[j]-lb[2],
                    &report->contrast_gap)) {
                report->reason = "contrast";
                return false;
            }
        }
        if (a->delayed || b->delayed) {
            for (unsigned t=1;t<=a->steps;t++) {
                Spn_Network aa=*a,bb=*b;
                aa.steps=bb.steps=t;
                float va[SPN_NODES*8], vb[SPN_NODES*8], za[3],zb[3];
                Fma_Graph ga=spn_graph(&aa),gb=spn_graph(&bb);
                Fma_Plan pa=spn_plan(&aa),pb=spn_plan(&bb);
                fma_trace(&ga,&pa,row->X,aa.p,va,za);
                fma_trace(&gb,&pb,row->X,bb.p,vb,zb);
                report->work.forward+=2;
                report->work.samples+=2;
                report->work.forward_fma+=spn_work(&aa)+spn_work(&bb);
                for (size_t j=0;j<3;j++) {
                    if (!close_value(za[j],zb[j],&report->logit_gap)) {
                        report->reason="temporal_logit"; return false;
                    }
                }
                for (size_t j=0;j<a->nodes_count;j++) {
                    Spn_Id id=a->nodes[j].id|SPN_DELAY;
                    bool delayed=false;
                    for (size_t k=0;k<a->nodes_count;k++) {
                        Spn_Node w=a->nodes[k];
                        delayed|=w.a==id || w.b==id || w.c==id;
                    }
                    if (!delayed) continue;
                    size_t dest=spn_node_index(b,a->nodes[j].id);
                    if (dest==SIZE_MAX) continue; /* dead component */
                    size_t ia=(aa.delayed?t-1:0)*aa.nodes_count+j;
                    size_t ib=(bb.delayed?t-1:0)*bb.nodes_count+dest;
                    if (!close_value(va[ia],vb[ib],&report->logit_gap)) {
                        report->reason="temporal_state"; return false;
                    }
                }
            }
        }
        if (!close_value(ce_a,ce_b,&report->ce_gap)) {
            report->reason = "cross_entropy";
            return false;
        }
        for (size_t j = 0; j < a->param_count; j++) {
            float expected = map[j] == SIZE_MAX ? 0 : gb[map[j]];
            if (!close_value(ga[j],expected,&report->gradient_gap)) {
                report->reason = "gradient";
                return false;
            }
        }
    }

    return true;
}


Spn_Simplify_Report spn_simplify(Spn_Optimizer *self, const Dataset *data,
        size_t limit) {
    Spn_Simplify_Report report = {.reason = "unchanged"};
    Spn_Optimizer next = *self;
    double start = 0, end = 0;
    hal_clock(&start);
    const char *error = NULL;
    Spn_Rewrite r;

    if (!spn_prepare(&next.network,limit)) {
        report.reason = "raw_limit_or_graph";
        goto finish;
    }

    while (report.count < SPN_NODES && rewrite(&next.network,&r,&error)) {
        if (error != NULL) {
            report.reason = error;
            goto finish;
        }
        size_t nodes = next.network.nodes_count;
        size_t parameters = next.network.param_count;
        replace(&next.network,r.removed,r.replacement);
        if (!spn_compact(&next,limit) || next.network.nodes_count >= nodes) {
            report.reason = "invalid_rewrite";
            goto finish;
        }
        r.nodes_removed = nodes-next.network.nodes_count;
        r.parameters_removed = parameters-next.network.param_count;
        report.rewrites[report.count++] = r;
    }

    if (report.count != 0 && !equivalent(self,&next,data,&report)) {
        goto finish;
    }

    *self = next;
    report.accepted = true;
    report.reason = report.count ? "equivalent" : "unchanged";

finish:
    hal_clock(&end);
    report.work.seconds = end-start;
    return report;
}
