/** @file dataset.c
 *  @brief UCI Iris parsing, stratified split and training-only normalization.
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "dataset/dataset.h"
#include "nn/detail/random.h"

enum { PER_CLASS = IRIS_COUNT / NN_CLASSES };

/** @brief Fisher-Yates shuffle using rejection to remove modulo bias. */
static void shuffle(size_t *order, size_t count, uint64_t *state) {
    for (size_t i = count; i > 1; i--) {
        uint64_t draw;
        const uint64_t bound = (UINT64_C(0) - (uint64_t)i) % i;

        do {
            draw = nn_random_next(state);
        } while (draw < bound);

        size_t j = (size_t)(draw % i);
        size_t hold = order[i - 1];
        order[i - 1] = order[j];
        order[j] = hold;
    }
}


/** @brief Parse one feature row and match an exact UCI species label. */
static bool parse_record(const char *line, Dataset_Record *record,
        size_t *category) {
    static const char *const labels[] = {
        "Iris-setosa", "Iris-versicolor", "Iris-virginica"
    };
    char label[32];
    int end = 0;

    if (sscanf(line, "%f,%f,%f,%f,%31[^\r\n]%n", &record->X[0],
            &record->X[1], &record->X[2], &record->X[3], label, &end) != 5
            || strspn(line + end, "\r\n") != strlen(line + end)) {
        return false;
    }

    for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
        if (!isfinite(record->X[i]) || record->X[i] <= 0.0f) {
            return false;
        }
    }

    for (size_t i = 0; i < NN_CLASSES; i++) {
        if (strcmp(label, labels[i]) == 0) {
            *category = i;
            record->Y[i] = 1.0f;
            return true;
        }
    }

    return false;
}


/** @brief Fit population moments on the train split and transform all rows. */
static bool standardize(Dataset *self) {
    for (size_t col = 0; col < NN_INPUT_COUNT; col++) {
        float sum = 0.0f;
        float variance = 0.0f;

        for (size_t row = 0; row < IRIS_TRAIN_COUNT; row++) {
            sum += self->records[row].X[col];
        }

        float mean = sum / IRIS_TRAIN_COUNT;

        for (size_t row = 0; row < IRIS_TRAIN_COUNT; row++) {
            float diff = self->records[row].X[col] - mean;
            variance += diff * diff;
        }

        float deviation = sqrtf(variance / IRIS_TRAIN_COUNT);

        if (!isfinite(deviation) || deviation <= 0.0f) {
            return false;
        }

        self->mean[col] = mean;
        self->deviation[col] = deviation;

        for (size_t row = 0; row < IRIS_COUNT; row++) {
            self->records[row].X[col] =
                    (self->records[row].X[col] - mean) / deviation;
        }
    }

    return true;
}


bool dataset_load(Dataset *self, const char *path, uint64_t split_seed,
        uint64_t shuffle_seed) {
    Dataset_Record raw[IRIS_COUNT] = {0};
    size_t by_class[NN_CLASSES][PER_CLASS];
    size_t counts[NN_CLASSES] = {0};
    size_t rows = 0;
    char line[128];
    FILE *file = fopen(path, "r");

    if (file == NULL) {
        return false;
    }

    while (fgets(line, sizeof(line), file) != NULL) {
        if (strspn(line, " \t\r\n") == strlen(line)) {
            continue;
        }

        size_t label;

        if (rows == IRIS_COUNT || !parse_record(line, &raw[rows], &label)
                || counts[label] == PER_CLASS) {
            fclose(file);
            return false;
        }

        by_class[label][counts[label]++] = rows++;
    }

    bool read_ok = !ferror(file);
    int status = fclose(file);

    if (!read_ok || status != 0 || rows != IRIS_COUNT) {
        return false;
    }

    for (size_t label = 0; label < NN_CLASSES; label++) {
        shuffle(by_class[label], PER_CLASS, &split_seed);

        for (size_t i = 0; i < PER_CLASS; i++) {
            size_t destination;
            size_t source = by_class[label][i];

            if (i < 30) {
                destination = label * 30 + i;
            } else if (i < 40) {
                destination = IRIS_TRAIN_COUNT + label * 10 + i - 30;
            } else {
                destination = IRIS_TRAIN_COUNT + IRIS_VALIDATION_COUNT
                        + label * 10 + i - 40;
            }

            self->source_row[destination] = source;
            self->records[destination] = raw[source];
        }
    }

    self->shuffle_state = shuffle_seed;
    self->cursor = 0;

    for (size_t i = 0; i < IRIS_TRAIN_COUNT; i++) {
        self->order[i] = i;
    }

    return standardize(self);
}


void dataset_shuffle(Dataset *self) {
    shuffle(self->order, IRIS_TRAIN_COUNT, &self->shuffle_state);
    self->cursor = 0;
}


const Dataset_Record *dataset_record(Dataset *self) {
    return &self->records[self->order[self->cursor++]];
}
