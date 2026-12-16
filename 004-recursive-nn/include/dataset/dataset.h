/** @file dataset.h
 *  @brief Allocation-free Iris loading, stratification and batching order.
 */
#ifndef DATASET_DATASET_H
#define DATASET_DATASET_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    NN_INPUT_COUNT = 4,
    NN_CLASSES = 3,
    IRIS_TRAIN_COUNT = 90,
    IRIS_VALIDATION_COUNT = 30,
    IRIS_TEST_COUNT = 30,
    IRIS_COUNT = 150
};

#define IRIS_DEFAULT_PATH ".cache/data/iris.data"

/** @brief Standardized features and one-hot Iris species. */
typedef struct {
    float X[NN_INPUT_COUNT];
    float Y[NN_CLASSES];
} Dataset_Record;

/** @brief Owned records in split order and an independent train permutation. */
typedef struct {
    Dataset_Record records[IRIS_COUNT];
    size_t source_row[IRIS_COUNT]; /**< Zero-based row among nonempty lines. */
    size_t order[IRIS_TRAIN_COUNT];
    size_t cursor;
    uint64_t shuffle_state;
    float mean[NN_INPUT_COUNT];
    float deviation[NN_INPUT_COUNT];
} Dataset;

/**
 * @brief Load UCI Iris, create stratified splits and standardize all records.
 * @param self Writable caller storage. Discard its contents on failure.
 * @param path UCI iris.data file.
 * @param split_seed Fixed seed for the class-stratified split.
 * @param shuffle_seed Independent initial state for epoch permutations.
 * @return True on success, false on I/O errors or malformed data.
 */
bool dataset_load(Dataset *self, const char *path, uint64_t split_seed,
        uint64_t shuffle_seed);

/** @brief Start a new epoch in a reproducibly shuffled order. */
void dataset_shuffle(Dataset *self);

/**
 * @brief Borrow the next training record without changing stored data.
 * @param self Live dataset with at least one unconsumed training record.
 * @return Record owned by self, valid until the dataset is reloaded or dies.
 */
const Dataset_Record *dataset_record(Dataset *self);

#endif
