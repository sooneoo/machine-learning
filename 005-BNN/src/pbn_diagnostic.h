/** @file pbn_diagnostic.h
 *  @brief Checkpoint diagnostics evaluated outside the training timer.
 */
#ifndef PBN_DIAGNOSTIC_H
#define PBN_DIAGNOSTIC_H

static const char pbn_coefficient_header[] =
        "epoch,split,layer,neuron,c0,c1,c2,c3,a0,a1,a2,a3,dc0,dc1,dc2,dc3,"
        "min_z,max_z,min_h,max_h,mean_abs_dL_dh\n";
static const char pbn_activation_header[] =
        "epoch,split,layer,neuron,z,activation,slope,observed_min_z,"
        "observed_max_z,extrapolated,in_observed_range\n";
static const char pbn_stability_header[] =
        "epoch,split,layer,max_abs_z,max_abs_h,gradient_l2,gradient_max_abs,"
        "coefficient_min,coefficient_max\n";

typedef struct {
    double squared;
    double maximum;
} Gradient_Norm;


/** @brief Accumulate the norm of the mean gradient, in FP64 for reporting. */
static void add_norm(Gradient_Norm *norm, const float *values, size_t count,
        double inverse_count) {
    for (size_t i = 0; i < count; i++) {
        double value = values[i] * inverse_count;
        norm->squared += value * value;
        norm->maximum = fmax(norm->maximum, fabs(value));
    }
}


static void write_layer_norms(FILE *file, size_t epoch, const char *split,
        const FF_Network *g, const float (*coefficients)[NN_COEFFICIENTS],
        const float (*coefficient_gradient)[NN_COEFFICIENTS],
        const PBN_Observation *observations, size_t count) {
    double inverse = 1.0 / (double)count;

    for (size_t layer = 0; layer <= NN_STEPS + 1; layer++) {
        Gradient_Norm norm = {0};

        if (layer == NN_STEPS + 1) {
            add_norm(&norm, g->decoder_weights,
                    NN_CLASSES * NN_HIDDEN_COUNT, inverse);
            add_norm(&norm, g->decoder_bias, NN_CLASSES, inverse);
            fprintf(file, "%zu,%s,%zu,,,%.9g,%.9g,,\n", epoch, split, layer,
                    sqrt(norm.squared), norm.maximum);
            continue;
        }

        if (layer == 0) {
            add_norm(&norm, g->encoder_weights,
                    NN_HIDDEN_COUNT * NN_INPUT_COUNT, inverse);
            add_norm(&norm, g->encoder_bias, NN_HIDDEN_COUNT, inverse);
        }
#if NN_DEPTH > 0
        else {
            add_norm(&norm, g->hidden_weights[layer - 1],
                    NN_HIDDEN_COUNT * NN_HIDDEN_COUNT, inverse);
            add_norm(&norm, g->input_weights[layer - 1],
                    NN_HIDDEN_COUNT * NN_HIDDEN_COUNT, inverse);
            add_norm(&norm, g->hidden_bias[layer - 1], NN_HIDDEN_COUNT,
                    inverse);
        }
#endif

        float max_z = 0.0f;
        float max_h = 0.0f;
        float min_c = INFINITY;
        float max_c = -INFINITY;

        for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
            size_t i = layer * NN_HIDDEN_COUNT + j;
            const PBN_Observation *o = &observations[i];
            max_z = fmaxf(max_z,
                    fmaxf(fabsf(o->minimum_affine), fabsf(o->maximum_affine)));
            max_h = fmaxf(max_h,
                    fmaxf(fabsf(o->minimum_state), fabsf(o->maximum_state)));
            if (coefficients != NULL) {
                add_norm(&norm, coefficient_gradient[i], NN_COEFFICIENTS,
                        inverse);

                for (size_t c = 0; c < NN_COEFFICIENTS; c++) {
                    min_c = fminf(min_c, coefficients[i][c]);
                    max_c = fmaxf(max_c, coefficients[i][c]);
                }
            }
        }

        fprintf(file, "%zu,%s,%zu,%.9g,%.9g,%.9g,%.9g", epoch,
                split, layer, max_z, max_h, sqrt(norm.squared), norm.maximum);

        if (coefficients != NULL) {
            fprintf(file, ",%.9g,%.9g\n", min_c, max_c);
        } else {
            fputs(",,\n", file);
        }
    }
}


static bool write_pbn_diagnostics(const Experiment *experiment, size_t epoch,
        FILE *coefficients, FILE *activations, FILE *stability) {
    if (coefficients == NULL && activations == NULL && stability == NULL) {
        return true;
    }

    const PBN_Network *model = experiment->pure;
    PBN_Network gradient;
    PBN_Observation observations[NN_ACTIVATIONS];

    for (size_t split_index = 0; split_index < 2; split_index++) {
        const char *split = split_index == 0 ? "training" : "validation";
        size_t count = split_index == 0
                ? IRIS_TRAIN_COUNT : IRIS_VALIDATION_COUNT;
        const Dataset_Record *records = experiment->dataset->records
                + split_index * IRIS_TRAIN_COUNT;

        if (!isfinite(pbn_optimizer_observe(model, records, count, &gradient,
                observations)) || !pbn_network_finite(&gradient)) {
            fprintf(stderr, "Nonfinite checkpoint diagnostics at epoch %zu.\n",
                    epoch);
            return false;
        }

        if (stability != NULL) {
            write_layer_norms(stability, epoch, split, &gradient.affine,
                    model->coefficients,
                    (const float (*)[NN_COEFFICIENTS])gradient.coefficients,
                    observations, count);
        }

        for (size_t i = 0; i < NN_ACTIVATIONS; i++) {
            const PBN_Observation *o = &observations[i];
            const float *c = model->coefficients[i];
            const float *g = gradient.coefficients[i];
            size_t layer = i / NN_HIDDEN_COUNT;
            size_t neuron = i % NN_HIDDEN_COUNT;

            if (coefficients != NULL) {
                float a[NN_COEFFICIENTS];
                pbn_power(c, a);
                fprintf(coefficients, "%zu,%s,%zu,%zu,%.9g,%.9g,%.9g,%.9g,"
                        "%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,"
                        "%.9g,%.9g,%.9g\n", epoch, split, layer, neuron,
                        c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3],
                        g[0] / count, g[1] / count, g[2] / count, g[3] / count,
                        o->minimum_affine, o->maximum_affine, o->minimum_state,
                        o->maximum_state, o->absolute_gradient / count);
            }

            if (activations != NULL
                    && (epoch == 0 || epoch == experiment->config.epochs)) {
                for (int j = -20; j <= 20; j++) {
                    float z = 0.25f * (float)j;
                    fprintf(activations, "%zu,%s,%zu,%zu,%.9g,%.9g,%.9g,"
                            "%.9g,%.9g,%d,%d\n", epoch, split, layer, neuron,
                            z, pbn_activation(z, c), pbn_slope(z, c),
                            o->minimum_affine, o->maximum_affine,
                            z < 0.0f || z > 1.0f, z >= o->minimum_affine
                                    && z <= o->maximum_affine);
                }
            }
        }
    }

    return (coefficients == NULL || !ferror(coefficients))
            && (activations == NULL || !ferror(activations))
            && (stability == NULL || !ferror(stability));
}


/** @brief Measure reference networks with the same gradient norm definition. */
static bool write_reference_norms(const Experiment *experiment, size_t epoch,
        FILE *stability) {
    if (stability == NULL) {
        return true;
    }

    for (size_t part = 0; part < 2; part++) {
        const char *split = part == 0 ? "training" : "validation";
        size_t count = part == 0 ? IRIS_TRAIN_COUNT : IRIS_VALIDATION_COUNT;
        const Dataset_Record *records = experiment->dataset->records
                + part * IRIS_TRAIN_COUNT;
        PBN_Observation ranges[NN_ACTIVATIONS];

        if (experiment->variant == BEZIER) {
            B_Network gradient;
            B_Observation observed[NN_ACTIVATIONS];
            const B_Network *model = experiment->bezier;

            if (!isfinite(b_optimizer_observe(model, records, count, &gradient,
                    observed))) {
                return false;
            }

            for (size_t i = 0; i < NN_ACTIVATIONS; i++) {
                ranges[i] = (PBN_Observation){
                    .minimum_affine = observed[i].minimum_affine,
                    .maximum_affine = observed[i].maximum_affine,
                    .minimum_state = observed[i].minimum_state,
                    .maximum_state = observed[i].maximum_state
                };
            }

            write_layer_norms(stability, epoch, split, &gradient.affine,
                    model->coefficients,
                    (const float (*)[NN_COEFFICIENTS])gradient.coefficients,
                    ranges, count);
        } else {
            FF_Optimizer scratch = {.model = *experiment->forward};

            if (!isfinite(ff_optimizer_fixed(&scratch, records, count))) {
                return false;
            }

            for (size_t i = 0; i < NN_ACTIVATIONS; i++) {
                ranges[i] = (PBN_Observation){
                    .minimum_affine = INFINITY, .maximum_affine = -INFINITY,
                    .minimum_state = INFINITY, .maximum_state = -INFINITY
                };
            }

            for (size_t row = 0; row < count; row++) {
                NN_Trace trace;
                float affine[NN_ACTIVATIONS];
                ff_network_observe(experiment->forward, records[row].X, &trace,
                        affine);

                for (size_t k = 0; k <= NN_STEPS; k++) {
                    for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
                        size_t i = k * NN_HIDDEN_COUNT + j;
                        PBN_Observation *r = &ranges[i];
                        float h = trace.state[k][j];
                        r->minimum_affine = fminf(r->minimum_affine, affine[i]);
                        r->maximum_affine = fmaxf(r->maximum_affine, affine[i]);
                        r->minimum_state = fminf(r->minimum_state, h);
                        r->maximum_state = fmaxf(r->maximum_state, h);
                    }
                }
            }

            write_layer_norms(stability, epoch, split, &scratch.gradient,
                    NULL, NULL, ranges, count);
        }
    }

    return !ferror(stability);
}


#endif
