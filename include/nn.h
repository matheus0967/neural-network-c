/*
 * nn.h - A small multilayer perceptron (MLP) written from scratch in C11.
 *
 * No external dependencies: only the C standard library and libm.
 *
 * Architecture
 * ------------
 *   - Any number of layers: {input, hidden..., output}
 *   - Hidden activation: tanh (default), ReLU or sigmoid.
 *   - Output modes:
 *       NN_OUTPUT_SIGMOID_MSE - sigmoid outputs, mean squared error.
 *                               Good for binary / regression problems.
 *       NN_OUTPUT_SOFTMAX_CE  - softmax probabilities, cross-entropy.
 *                               Good for multi-class problems (MNIST).
 *   - Weight initialization: Xavier/Glorot uniform, or He uniform when
 *     the hidden activation is ReLU.
 *   - Training: stochastic gradient descent with backpropagation and
 *     optional momentum.
 *   - Randomness comes from a deterministic xorshift64* generator, so the
 *     same seed always produces the same network and the same training.
 *   - Trained networks can be saved to / loaded from a binary file.
 */
#ifndef NN_H
#define NN_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    NN_ACT_TANH = 0,
    NN_ACT_RELU = 1,
    NN_ACT_SIGMOID = 2
} NNActivation;

typedef enum {
    NN_OUTPUT_SIGMOID_MSE = 0,
    NN_OUTPUT_SOFTMAX_CE = 1
} NNOutput;

typedef struct NeuralNetwork {
    size_t layer_count;      /* number of layers, input and output included */
    size_t *sizes;           /* neurons per layer: sizes[0] is the input    */
    NNActivation hidden_activation;
    NNOutput output_type;
    double momentum;         /* 0 = plain SGD, typical value 0.9            */
    double **activations;    /* activations[l][i] = output of neuron i      */
    double **biases;         /* biases[l][i], for l >= 1                    */
    double **deltas;         /* backpropagation error term per neuron       */
    double ***weights;       /* weights[l][i][j]: layer l-1 neuron j ->     */
                             /* layer l neuron i, for l >= 1                */
    double **bias_velocities;    /* momentum state, same shape as biases    */
    double ***weight_velocities; /* momentum state, same shape as weights   */
} NeuralNetwork;

/*
 * Create a network with the default configuration (tanh hidden layers,
 * sigmoid output, MSE loss). `sizes` describes every layer, e.g.
 * {2, 8, 1} is 2 inputs, one hidden layer of 8 neurons and 1 output.
 * Returns NULL on invalid arguments or allocation failure.
 */
NeuralNetwork *nn_create(const size_t *sizes, size_t layer_count, uint64_t seed);

/*
 * Create a network with a chosen hidden activation and output mode.
 * Example for MNIST: nn_create_ex({784, 128, 10}, 3, seed,
 *                                 NN_ACT_RELU, NN_OUTPUT_SOFTMAX_CE).
 * Returns NULL on invalid arguments or allocation failure.
 */
NeuralNetwork *nn_create_ex(const size_t *sizes, size_t layer_count,
                            uint64_t seed, NNActivation hidden_activation,
                            NNOutput output_type);

/* Free all memory owned by the network. Safe to call with NULL. */
void nn_free(NeuralNetwork *net);

/*
 * Set the momentum coefficient (0 <= momentum < 1, typical 0.9).
 * Momentum keeps a velocity per parameter, which speeds up training
 * and helps escape shallow local minima.
 * Returns 0 on success, -1 on invalid arguments (including NaN/infinity).
 */
int nn_set_momentum(NeuralNetwork *net, double momentum);

/*
 * Run a forward pass. `input` must hold sizes[0] values.
 * Returns a pointer to the output layer (sizes[layer_count - 1] values),
 * owned by the network and valid until the next forward/training call.
 * With softmax output the values are probabilities that sum to 1.
 * Returns NULL on invalid arguments, including non-finite input values.
 */
const double *nn_forward(NeuralNetwork *net, const double *input);

/*
 * Train on one sample with backpropagation + SGD.
 * Returns the loss (MSE or cross-entropy) measured BEFORE the update,
 * or -1.0 on invalid arguments, including a non-finite learning rate,
 * input or target. A rejected call leaves the weights unchanged.
 */
double nn_train_sample(NeuralNetwork *net, const double *input,
                       const double *target, double learning_rate);

/*
 * Loss for one sample (MSE or cross-entropy), without changing weights.
 * Returns -1.0 on invalid arguments, including non-finite values.
 */
double nn_loss(NeuralNetwork *net, const double *input, const double *target);

/* Total number of trainable parameters (weights + biases). */
size_t nn_parameter_count(const NeuralNetwork *net);

/*
 * Save the architecture and all weights/biases to a binary file.
 * The format is meant for the same machine (raw doubles), which is
 * enough to train once and predict later. Returns 0 on success.
 */
int nn_save(const NeuralNetwork *net, const char *path);

/* Load a network saved with nn_save. Returns NULL on any error. */
NeuralNetwork *nn_load(const char *path);

#endif /* NN_H */
