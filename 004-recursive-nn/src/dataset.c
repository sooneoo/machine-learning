/** @file dataset.c
 *  @brief Generate a functional graph and follow its successor edges.
 */
#include "dataset/dataset.h"
#include "nn/detail/random.h"

_Static_assert(NN_NODES == 16 && NN_MAX_HOPS == 4,
        "Power-of-two draws below depend on the fixed experiment sizes");

Dataset_Record *dataset_record(Dataset *self) {
    unsigned int successor[NN_NODES];
    Dataset_Record *record = &self->record;
    const unsigned int start = (unsigned int)(nn_random_next(&self->rng_state)
            >> 60);
    const unsigned int hops = 1u + (unsigned int)(
            nn_random_next(&self->rng_state) >> 62);
    unsigned int end = start;

    *record = (Dataset_Record){0};

    for (unsigned int node = 0; node < NN_NODES; node++) {
        successor[node] = (unsigned int)(
                nn_random_next(&self->rng_state) >> 60
        );
        record->X[node * NN_NODES + successor[node]] = 1.0f;
    }

    for (unsigned int step = 0; step < hops; step++) {
        end = successor[end];
    }

    record->X[NN_NODES * NN_NODES + start] = 1.0f;
    record->X[NN_INPUT_COUNT - 1] = (float)hops / NN_MAX_HOPS;
    record->Y[end] = 1.0f;
    return record;
}
