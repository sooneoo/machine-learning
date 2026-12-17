/** @file diagnostic.h
 *  @brief Runner-private exports, evaluated outside all inference timings.
 */
#ifndef BNN_DIAGNOSTIC_H
#define BNN_DIAGNOSTIC_H

static const char coefficient_header[] =
        "epoch,layer,neuron,c0,c1,c2,c3,dc0,dc1,dc2,dc3,min_z,max_z,"
        "min_h,max_h,mean_abs_dL_dh,saturation\n";
static const char activation_header[] =
        "epoch,layer,neuron,z,t,activation,slope,observed_min_z,"
        "observed_max_z\n";


static FILE *open_diagnostics(const char *path, const char *header) {
    if (path == NULL) {
        return NULL;
    }

    FILE *file = fopen(path, "w");

    if (file == NULL) {
        perror(path);
        return NULL;
    }

    if (fputs(header, file) == EOF) {
        fclose(file);
        return NULL;
    }

    return file;
}


static bool close_diagnostics(FILE *file) {
    return file == NULL || fclose(file) == 0;
}


/** @brief Inspect packed float parameters without aliasing across arrays. */
static bool model_finite(const Experiment *experiment) {
    const unsigned char *bytes;
    size_t count;

    if (experiment->variant == PURE) {
        return pbn_network_finite(experiment->pure);
    }

    if (experiment->variant == FORWARD) {
        bytes = (const unsigned char *)experiment->forward;
        count = sizeof(FF_Network) / sizeof(float);
    } else {
        bytes = (const unsigned char *)experiment->bezier;
        count = sizeof(B_Network) / sizeof(float);
    }

    for (size_t i = 0; i < count; i++) {
        float value;
        memcpy(&value, bytes + i * sizeof(float), sizeof(value));

        if (!isfinite(value)) {
            return false;
        }
    }

    return true;
}


static bool write_coefficients(const Experiment *experiment, FILE *file,
        size_t epoch) {
    if (file == NULL) {
        return true;
    }

    B_Network gradient;
    B_Observation observations[NN_ACTIVATIONS];

    if (!isfinite(b_optimizer_observe(experiment->bezier,
            experiment->dataset->records, IRIS_TRAIN_COUNT,
            &gradient, observations))) {
        return false;
    }

    for (size_t i = 0; i < NN_ACTIVATIONS; i++) {
        const float *c = experiment->bezier->coefficients[i];
        const float *g = gradient.coefficients[i];
        const B_Observation *o = &observations[i];
        fprintf(file, "%zu,%zu,%zu,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,"
                "%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n", epoch,
                i / NN_HIDDEN_COUNT, i % NN_HIDDEN_COUNT, c[0], c[1], c[2],
                c[3], g[0] / IRIS_TRAIN_COUNT, g[1] / IRIS_TRAIN_COUNT,
                g[2] / IRIS_TRAIN_COUNT, g[3] / IRIS_TRAIN_COUNT,
                o->minimum_affine, o->maximum_affine, o->minimum_state,
                o->maximum_state, o->absolute_gradient / IRIS_TRAIN_COUNT,
                (double)o->saturated / IRIS_TRAIN_COUNT);
    }

    return !ferror(file);
}


static bool write_activations(const Experiment *experiment, FILE *file,
        size_t epoch) {
    if (file == NULL || (epoch != 0 && epoch != experiment->config.epochs)) {
        return true;
    }

    B_Network scratch;
    B_Observation observations[NN_ACTIVATIONS];

    if (!isfinite(b_optimizer_observe(experiment->bezier,
            experiment->dataset->records, IRIS_TRAIN_COUNT,
            &scratch, observations))) {
        return false;
    }

    for (size_t i = 0; i < NN_ACTIVATIONS; i++) {
        const float *c = experiment->bezier->coefficients[i];

        for (int j = -20; j <= 20; j++) {
            float z = 0.25f * (float)j;
            float q = tanhf(z);
            fprintf(file, "%zu,%zu,%zu,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                    epoch, i / NN_HIDDEN_COUNT, i % NN_HIDDEN_COUNT, z,
                    (q + 1.0f) * 0.5f, nn_bezier(q, c), nn_bezier_slope(q, c),
                    observations[i].minimum_affine,
                    observations[i].maximum_affine);
        }
    }

    return !ferror(file);
}


static void trace_vector(FILE *file, const float *values, size_t count) {
    for (size_t i = 0; i < count; i++) {
        fprintf(file, "%s%.9g", i == 0 ? "," : " ", values[i]);
    }
}


/** @brief Decode each intermediate state of the same validation records. */
static bool analyze_inference(const Experiment *experiment, FILE *file) {
    if (file == NULL) {
        return true;
    }

    fputs("source_row,layer,target,prediction,loss,features,preactivations,"
            "state,logits,probabilities,t,coefficients\n", file);
    const Dataset *dataset = experiment->dataset;
    const Dataset_Record *records = dataset->records + IRIS_TRAIN_COUNT;
    const bool reference = experiment->variant == FORWARD;
    const bool pure = experiment->variant == PURE;
    const FF_Network *affine_model = reference ? experiment->forward
            : pure ? &experiment->pure->affine : &experiment->bezier->affine;
    size_t taken[NN_CLASSES] = {0};

    for (size_t i = 0; i < IRIS_VALIDATION_COUNT; i++) {
        size_t label = nn_argmax(records[i].Y);

        if (taken[label]++ >= TRACE_EXAMPLES_PER_CLASS) {
            continue;
        }

        union {
            B_Trace hybrid;
            PBN_Trace pure;
        } trace;
        float affine[NN_ACTIVATIONS];
        const NN_Trace *forward = &trace.hybrid.forward;
        const float *preactivation = affine;

        if (reference) {
            ff_network_observe(experiment->forward, records[i].X,
                    &trace.hybrid.forward, affine);
        } else if (pure) {
            pbn_network_trace(experiment->pure, records[i].X, &trace.pure);
            forward = &trace.pure.forward;
            preactivation = trace.pure.z;
        } else {
            b_network_trace(experiment->bezier, records[i].X, &trace.hybrid,
                    affine);
        }

        for (size_t k = 0; k <= NN_STEPS; k++) {
            float logits[NN_CLASSES];
            float probabilities[NN_CLASSES];
            float maximum;
            size_t offset = k * NN_HIDDEN_COUNT;
            ff_network_decode(affine_model, forward->state[k], logits);
            float sum = nn_softmax(logits, probabilities, &maximum);
            float loss = (maximum - logits[label]) + logf(sum);

            if (!isfinite(loss)) {
                return false;
            }

            fprintf(file, "%zu,%zu,%zu,%zu,%.9g",
                    dataset->source_row[IRIS_TRAIN_COUNT + i], k, label,
                    nn_argmax(logits), loss);
            trace_vector(file, records[i].X, NN_INPUT_COUNT);
            trace_vector(file, preactivation + offset, NN_HIDDEN_COUNT);
            trace_vector(file, forward->state[k], NN_HIDDEN_COUNT);
            trace_vector(file, logits, NN_CLASSES);
            trace_vector(file, probabilities, NN_CLASSES);

            if (reference) {
                fputs(",,", file);
            } else {
                float t[NN_HIDDEN_COUNT];

                for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
                    t[j] = pure ? preactivation[offset + j]
                            : (trace.hybrid.q[offset + j] + 1.0f) * 0.5f;
                }

                trace_vector(file, t, NN_HIDDEN_COUNT);
                fputc(',', file);

                for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
                    const float *c = pure
                            ? experiment->pure->coefficients[offset + j]
                            : experiment->bezier->coefficients[offset + j];
                    fprintf(file, "%s%.9g %.9g %.9g %.9g", j ? " " : "",
                            c[0], c[1], c[2], c[3]);
                }
            }

            fputc('\n', file);
        }
    }

    return !ferror(file);
}

#endif
