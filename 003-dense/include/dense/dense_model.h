/** @file dense_model.h
 *  @brief Fixed 2-to-2-to-1 network for the XOR experiment.
 */

#ifndef DENSE_DENSE_MODEL_H
#define DENSE_DENSE_MODEL_H

enum {
    DENSE_INPUT_COUNT = 2,
    DENSE_HIDDEN_COUNT = 2,
    DENSE_OUTPUT_COUNT = 1
};

/** @brief Value-owned parameters for the two dense layers. */
typedef struct {
    float hidden_weights[DENSE_HIDDEN_COUNT][DENSE_INPUT_COUNT];
    float hidden_biases[DENSE_HIDDEN_COUNT];
    float output_weights[DENSE_OUTPUT_COUNT][DENSE_HIDDEN_COUNT];
    float output_biases[DENSE_OUTPUT_COUNT];
} DenseModel;

/**
 * @brief Initialize each weight and bias from the current C random stream.
 * @return Model with parameters in [0, 1].
 * @note Set the desired seed with srand() before calling this function.
 */
DenseModel dense_model(void);

/**
 * @brief Evaluate the fixed network with ReLU in both layers.
 * @param self Model with valid, finite parameters.
 * @param x Two finite input values.
 * @return The single ReLU prediction.
 */
float dense_model_forward(const DenseModel *self,
        const float x[DENSE_INPUT_COUNT]);

#endif
