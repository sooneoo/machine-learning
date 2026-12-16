/** @file dataset.h
 *  @brief Allocation-free generation of labeled pointer-chasing records.
 */
#ifndef DATASET_DATASET_H
#define DATASET_DATASET_H

#include <stdint.h>

enum {
    NN_NODES = 16,
    NN_INPUT_COUNT = NN_NODES * NN_NODES + NN_NODES + 1,
    NN_MAX_HOPS = 16
};

/** @brief Encoded graph, start and hop count, with a one-hot target. */
typedef struct {
    float X[NN_INPUT_COUNT]; /**< Row-major edges, start, then scaled hops. */
    float Y[NN_NODES];      /**< One-hot destination after all hops. */
} Dataset_Record;

/** @brief Generator initialized by setting rng_state to the chosen seed. */
typedef struct {
    uint64_t rng_state;    /**< Private random stream for this instance. */
    unsigned int min_hops; /**< Inclusive minimum hop count. */
    unsigned int max_hops; /**< Inclusive maximum, at most NN_MAX_HOPS. */
    Dataset_Record record; /**< Storage overwritten by each draw. */
} Dataset;

/**
 * @brief Generate and label one record in the caller's dataset.
 * @param self Live dataset with an initialized random state.
 * @return Borrowed address of self->record. Contents last until the next draw
 *         from self, and the address is valid only while self is live.
 */
Dataset_Record *dataset_record(Dataset *self);

#endif
