/** @file spn_r2.c */
#include <math.h>
#include <inttypes.h>
#include "spn/spn_r2.h"
#include "nn/detail/random.h"
#include "hal/hal.h"


void r2_work_add(Spn_Diagnostic_Work *sum, Spn_Diagnostic_Work work) {
    sum->samples += work.samples;
    sum->forward += work.forward;
    sum->backward += work.backward;
    sum->forward_fma += work.forward_fma;
    sum->backward_nodes += work.backward_nodes;
    sum->seconds += work.seconds;
}


static void report_sensitivity(const Spn_Sensitivity *s, size_t cp,
        size_t attempt, const char *point, const char *version,
        const char *split, bool perturb) {
    double max = 0;
    for (size_t j = 0; j < NN_INPUT_COUNT; j++) {
        max = fmax(max,s->maximum[j]);
    }

    for (size_t j = 0; j < NN_INPUT_COUNT; j++) {
        double absolute = fabs(s->maximum[j]-s->perturbation[j]);
        double relative = absolute/fmax(1e-12,s->maximum[j]);
        printf("r2_sensitivity,%zu,%zu,%s,%s,%s,%zu,%.9g,%.9g,%.9g,"
                "%.9g,%u,%u,%d,%d,%.9g,%.9g,%.9g,%zu\n", cp,attempt,
                point,version,split,j,s->maximum[j],s->rms[j],
                max > 0 ? s->maximum[j]/max : 0,s->threshold,s->mask,
                s->nonzero,s->finite,perturb,perturb ? s->perturbation[j] : NAN,
                perturb ? absolute : NAN,perturb ? relative : NAN,
                s->zero_differences[j]);
    }

    static const double absolute[] = {1e-7,1e-6,1e-5};
    static const double relative[] = {0,1e-5,1e-4,1e-3};
    for (size_t a = 0; a < 3; a++) {
        for (size_t r = 0; r < 4; r++) {
            printf("r2_threshold,%zu,%zu,%s,%s,%s,%.9g,%.9g,%u\n",cp,
                    attempt,point,version,split,absolute[a],relative[r],
                    spn_sensitivity_mask(s,absolute[a],relative[r]));
        }
    }
}


static void measure(const Spn_Network *n, const Dataset *data,
        Spn_Sensitivity s[2], bool perturb, R2_Context *context) {
    s[0] = spn_sensitivity(n,data->records,IRIS_TRAIN_COUNT,perturb);
    s[1] = spn_sensitivity(n,data->records+IRIS_TRAIN_COUNT,
            IRIS_VALIDATION_COUNT,perturb);
    r2_work_add(&context->sensitivity,s[0].work);
    r2_work_add(&context->sensitivity,s[1].work);
}


R2_Observation r2_observe(R2_Context *context, Spn_Optimizer *model,
        const Dataset *data, size_t limit, size_t cp, size_t attempt,
        const char *point, bool apply, bool perturb) {
    Spn_Optimizer copy = *model;
    const Spn_Network *raw = &model->network;
    Spn_Sensitivity before[2], after[2];
    measure(raw,data,before,perturb,context);
    Spn_Simplify_Report report = spn_simplify(&copy,data,limit);
    r2_work_add(&context->rewrite,report.work);
    context->probes += report.probes;
    context->attempts += report.count != 0 || !report.accepted;
    context->accepted += report.accepted && report.count != 0;
    context->rejected += !report.accepted;
    const Spn_Network *clean = &copy.network;
    bool changed = report.accepted && report.count != 0;

    if (changed) {
        measure(clean,data,after,perturb,context);
    } else {
        after[0] = before[0];
        after[1] = before[1];
    }

    printf("r2_equivalence,%zu,%zu,%s,%d,%d,%zu,%s,%.9g,%.9g,%.9g,%.9g,"
            "%zu,%zu,%zu,%zu,%zu,%zu,%.9g,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n",
            cp,attempt,point,apply,report.accepted,report.count,report.reason,
            report.logit_gap,report.contrast_gap,report.ce_gap,
            report.gradient_gap,report.probes,report.work.samples,
            report.work.forward,report.work.backward,report.work.forward_fma,
            report.work.backward_nodes,report.work.seconds,raw->param_count,
            clean->param_count,raw->nodes_count,clean->nodes_count,
            spn_memory(raw),spn_memory(clean),raw->plan.slots,clean->plan.slots);

    if (changed) {
        context->removed_nodes += raw->nodes_count-clean->nodes_count;
        context->removed_params += raw->param_count-clean->param_count;
    }
    for (size_t j = 0; j < report.count; j++) {
        Spn_Rewrite r = report.rewrites[j];
        printf("r2_rewrite,%zu,%zu,%s,%zu,%s,%" PRIu32 ",%" PRIu32
                ",%zu,%zu,%d,%d\n",cp,attempt,point,j,
                spn_rewrite_name(r.kind),r.removed,r.replacement,
                r.nodes_removed,r.parameters_removed,report.accepted,apply);
    }
    if (changed) {
        for (size_t j = 0; j < raw->param_count; j++) {
            if (spn_parameter_index(clean,raw->ids[j]) == SIZE_MAX) {
                printf("r2_removed,%zu,%zu,%s,parameter,%" PRIu32 ",%d\n",
                        cp,attempt,point,raw->ids[j],apply);
            }
        }
        for (size_t j = 0; j < raw->nodes_count; j++) {
            if (spn_node_index(clean,raw->nodes[j].id) == SIZE_MAX) {
                printf("r2_removed,%zu,%zu,%s,node,%" PRIu32 ",%d\n",
                        cp,attempt,point,raw->nodes[j].id,apply);
            }
        }
    }
    static const char *splits[] = {"train","val"};
    for (size_t j = 0; j < 2; j++) {
        report_sensitivity(&before[j],cp,attempt,point,"original",splits[j],
                perturb);
        report_sensitivity(&after[j],cp,attempt,point,"simplified",splits[j],
                perturb);
    }

    const Spn_Sensitivity *used = apply && changed ? after : before;
    R2_Observation observation = {.raw_mask = raw->plan.features,
        .clean_mask = clean->plan.features, .train_mask = used[0].mask,
        .val_mask = used[1].mask, .finite = used[0].finite && used[1].finite,
        .changed = apply && changed};
    printf("r2_mask,%zu,%zu,%s,%u,%u,%u,%u,%u,%u,%u,%u,%d,%d\n",cp,
            attempt,point,observation.raw_mask,observation.clean_mask,
            before[0].mask,before[1].mask,after[0].mask,after[1].mask,
            observation.train_mask,observation.val_mask,observation.finite,
            observation.changed);

    if (observation.changed) {
        *model = copy;
    }
    return observation;
}


bool r2_functional(const R2_Context *context, R2_Observation observation) {
    return context == NULL || !context->functional || (observation.finite
            && observation.train_mask == 15 && observation.val_mask == 15);
}


void r2_totals(const R2_Context *context) {
    if (context == NULL) {
        return;
    }
    const Spn_Diagnostic_Work work[] = {context->sensitivity,context->rewrite,
        context->quality};
    static const char *names[] = {"sensitivity","rewrite","quality"};
    for (size_t j = 0; j < 3; j++) {
        printf("r2_work,%s,%zu,%zu,%zu,%zu,%zu,%.9g\n",names[j],
                work[j].samples,work[j].forward,work[j].backward,
                work[j].forward_fma,work[j].backward_nodes,work[j].seconds);
    }
    printf("r2_totals,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n",context->probes,
            context->attempts,context->accepted,context->rejected,
            context->removed_nodes,context->removed_params,
            sizeof(R2_Context)+2*sizeof(Spn_Optimizer)+sizeof(Spn_Simplify_Report)
                    +4*sizeof(Spn_Sensitivity)+2*SPN_NODES*sizeof(float)
                    +2*SPN_PARAMS*sizeof(float),
            context->training_forward_fma,context->training_backward_nodes);
}


bool r2_locked(Spn_Optimizer *self, const char *original, const char *target,
        uint64_t seed) {
    Spn_Optimizer source;
    if (!spn_load(&source,original) || !spn_load(self,target)) {
        return false;
    }

    for (size_t i = 0; i < source.network.param_count; i++) {
        float draw = (float)(nn_random_next(&seed)>>40)*0x1p-24f;
        source.network.p[i] = source.network.initial[i][0]
                +(2*draw-1)*source.network.initial[i][1];
    }
    for (size_t j = 0; j < self->network.param_count; j++) {
        size_t i = spn_parameter_index(&source.network,self->network.ids[j]);
        if (i == SIZE_MAX) {
            return false;
        }
        self->network.p[j] = source.network.p[i];
        self->adam[j] = (Spn_Adam){.beta1=1,.beta2=1};
    }
    return true;
}


static void posthoc_predict(const void *model, const float *x, float *logits) {
    spn_logits(model,x,logits);
}


bool r2_inspect_file(const char *path, const char *directory, Dataset *data) {
    Spn_Optimizer model;
    char original[512], simplified[512];
    int a = snprintf(original,sizeof(original),"%s/original.graph",directory);
    int b = snprintf(simplified,sizeof(simplified),"%s/simplified.graph",directory);
    if (a <= 0 || b <= 0 || (size_t)a >= sizeof(original)
            || (size_t)b >= sizeof(simplified) || !spn_load(&model,path)
            || !spn_save(&model,original)) {
        return false;
    }
    R2_Context context = {.simplify=true};
    Spn_Optimizer before_model = model;
    double start = 0, end = 0;
    hal_clock(&start);
    Spn_Score before = spn_score(&model.network,data,IRIS_TRAIN_COUNT,
            IRIS_VALIDATION_COUNT);
    hal_clock(&end);
    r2_work_add(&context.quality,(Spn_Diagnostic_Work){
        .samples=IRIS_VALIDATION_COUNT,.forward=IRIS_VALIDATION_COUNT,
        .forward_fma=IRIS_VALIDATION_COUNT*model.network.nodes_count,
        .seconds=end-start});
    r2_observe(&context,&model,data,SPN_PARAMS,0,0,"posthoc",true,true);
    hal_clock(&start);
    Spn_Score after = spn_score(&model.network,data,IRIS_TRAIN_COUNT,
            IRIS_VALIDATION_COUNT);
    hal_clock(&end);
    r2_work_add(&context.quality,(Spn_Diagnostic_Work){
        .samples=IRIS_VALIDATION_COUNT,.forward=IRIS_VALIDATION_COUNT,
        .forward_fma=IRIS_VALIDATION_COUNT*model.network.nodes_count,
        .seconds=end-start});
    printf("r2_posthoc,%.9g,%zu,%.9g,%zu\n",before.loss,before.correct,
            after.loss,after.correct);
    r2_totals(&context);
    return spn_save(&model,simplified)
            && benchmark_inference(posthoc_predict,&before_model.network,data,
                    "original")
            && benchmark_inference(posthoc_predict,&model.network,data,
                    "simplified");
}
