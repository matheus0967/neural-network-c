#include "nn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* Deterministic random numbers (xorshift64*)                          */
/* ------------------------------------------------------------------ */

typedef struct {
    uint64_t state;
} Rng;

static uint64_t rng_next(Rng *rng)
{
    uint64_t x = rng->state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng->state = x;
    return x * UINT64_C(2685821657736338717);
}

/* Uniform double in [0, 1). */
static double rng_uniform(Rng *rng)
{
    return (double)(rng_next(rng) >> 11) * (1.0 / 9007199254740992.0);
}

/* ------------------------------------------------------------------ */
/* Activation functions                                                */
/* ------------------------------------------------------------------ */

static double sigmoid(double x)
{
    /* Numerically stable form: avoids exp() overflow for large |x|. */
    if (x >= 0.0) {
        return 1.0 / (1.0 + exp(-x));
    }
    double e = exp(x);
    return e / (1.0 + e);
}

static double activate(NNActivation kind, double z)
{
    switch (kind) {
    case NN_ACT_RELU:
        return z > 0.0 ? z : 0.0;
    case NN_ACT_SIGMOID:
        return sigmoid(z);
    case NN_ACT_TANH:
    default:
        return tanh(z);
    }
}

/* Derivative expressed through the activation value a = f(z). */
static double activate_derivative(NNActivation kind, double a)
{
    switch (kind) {
    case NN_ACT_RELU:
        return a > 0.0 ? 1.0 : 0.0;
    case NN_ACT_SIGMOID:
        return a * (1.0 - a);
    case NN_ACT_TANH:
    default:
        return 1.0 - a * a;
    }
}

/* ------------------------------------------------------------------ */
/* Allocation helpers                                                  */
/* ------------------------------------------------------------------ */

static double *alloc_doubles(size_t count)
{
    return (double *)calloc(count, sizeof(double));
}

static void free_matrix(double **matrix, size_t rows)
{
    if (matrix == NULL) {
        return;
    }
    for (size_t i = 0; i < rows; i++) {
        free(matrix[i]);
    }
    free(matrix);
}

static void free_layer_vectors(double **vectors, size_t layer_count)
{
    if (vectors == NULL) {
        return;
    }
    for (size_t l = 0; l < layer_count; l++) {
        free(vectors[l]);
    }
    free(vectors);
}

void nn_free(NeuralNetwork *net)
{
    if (net == NULL) {
        return;
    }
    if (net->weights != NULL) {
        for (size_t l = 1; l < net->layer_count; l++) {
            free_matrix(net->weights[l], net->sizes[l]);
        }
        free(net->weights);
    }
    if (net->weight_velocities != NULL) {
        for (size_t l = 1; l < net->layer_count; l++) {
            free_matrix(net->weight_velocities[l], net->sizes[l]);
        }
        free(net->weight_velocities);
    }
    free_layer_vectors(net->activations, net->layer_count);
    free_layer_vectors(net->biases, net->layer_count);
    free_layer_vectors(net->bias_velocities, net->layer_count);
    free_layer_vectors(net->deltas, net->layer_count);
    free(net->sizes);
    free(net);
}

NeuralNetwork *nn_create_ex(const size_t *sizes, size_t layer_count,
                            uint64_t seed, NNActivation hidden_activation,
                            NNOutput output_type)
{
    if (sizes == NULL || layer_count < 2 || layer_count > 64) {
        return NULL;
    }
    if (hidden_activation != NN_ACT_TANH && hidden_activation != NN_ACT_RELU &&
        hidden_activation != NN_ACT_SIGMOID) {
        return NULL;
    }
    if (output_type != NN_OUTPUT_SIGMOID_MSE &&
        output_type != NN_OUTPUT_SOFTMAX_CE) {
        return NULL;
    }
    for (size_t l = 0; l < layer_count; l++) {
        if (sizes[l] == 0) {
            return NULL;
        }
    }

    NeuralNetwork *net = (NeuralNetwork *)calloc(1, sizeof(NeuralNetwork));
    if (net == NULL) {
        return NULL;
    }
    net->layer_count = layer_count;
    net->hidden_activation = hidden_activation;
    net->output_type = output_type;
    net->momentum = 0.0;

    net->sizes = (size_t *)malloc(layer_count * sizeof(size_t));
    net->activations = (double **)calloc(layer_count, sizeof(double *));
    net->biases = (double **)calloc(layer_count, sizeof(double *));
    net->bias_velocities = (double **)calloc(layer_count, sizeof(double *));
    net->deltas = (double **)calloc(layer_count, sizeof(double *));
    net->weights = (double ***)calloc(layer_count, sizeof(double **));
    net->weight_velocities = (double ***)calloc(layer_count, sizeof(double **));
    if (net->sizes == NULL || net->activations == NULL || net->biases == NULL ||
        net->bias_velocities == NULL || net->deltas == NULL ||
        net->weights == NULL || net->weight_velocities == NULL) {
        nn_free(net);
        return NULL;
    }
    memcpy(net->sizes, sizes, layer_count * sizeof(size_t));

    Rng rng;
    rng.state = seed != 0 ? seed : UINT64_C(0x9E3779B97F4A7C15);

    for (size_t l = 0; l < layer_count; l++) {
        net->activations[l] = alloc_doubles(sizes[l]);
        net->deltas[l] = alloc_doubles(sizes[l]);
        if (net->activations[l] == NULL || net->deltas[l] == NULL) {
            nn_free(net);
            return NULL;
        }
        if (l == 0) {
            continue; /* input layer: no biases or incoming weights */
        }
        net->biases[l] = alloc_doubles(sizes[l]);
        net->bias_velocities[l] = alloc_doubles(sizes[l]);
        net->weights[l] = (double **)calloc(sizes[l], sizeof(double *));
        net->weight_velocities[l] =
            (double **)calloc(sizes[l], sizeof(double *));
        if (net->biases[l] == NULL || net->bias_velocities[l] == NULL ||
            net->weights[l] == NULL || net->weight_velocities[l] == NULL) {
            nn_free(net);
            return NULL;
        }

        /*
         * Weight initialization keeps the signal variance roughly
         * constant from layer to layer:
         *   Xavier/Glorot: U(-limit, limit), limit = sqrt(6/(in+out))
         *   He (for ReLU): limit = sqrt(6/in)
         */
        int is_hidden = (l < layer_count - 1);
        double limit;
        if (is_hidden && hidden_activation == NN_ACT_RELU) {
            limit = sqrt(6.0 / (double)sizes[l - 1]);
        } else {
            limit = sqrt(6.0 / (double)(sizes[l - 1] + sizes[l]));
        }
        for (size_t i = 0; i < sizes[l]; i++) {
            net->weights[l][i] = alloc_doubles(sizes[l - 1]);
            net->weight_velocities[l][i] = alloc_doubles(sizes[l - 1]);
            if (net->weights[l][i] == NULL ||
                net->weight_velocities[l][i] == NULL) {
                nn_free(net);
                return NULL;
            }
            for (size_t j = 0; j < sizes[l - 1]; j++) {
                net->weights[l][i][j] = (2.0 * rng_uniform(&rng) - 1.0) * limit;
            }
            net->biases[l][i] = 0.0;
        }
    }
    return net;
}

NeuralNetwork *nn_create(const size_t *sizes, size_t layer_count, uint64_t seed)
{
    return nn_create_ex(sizes, layer_count, seed, NN_ACT_TANH,
                        NN_OUTPUT_SIGMOID_MSE);
}

/* NaN comparisons are always false, so range checks alone would let
   NaN (and infinity) through and poison every weight on the next
   training step. Reject non-finite values explicitly. */
static int all_finite(const double *values, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(values[i])) {
            return 0;
        }
    }
    return 1;
}

int nn_set_momentum(NeuralNetwork *net, double momentum)
{
    if (net == NULL || !isfinite(momentum) || momentum < 0.0 ||
        momentum >= 1.0) {
        return -1;
    }
    net->momentum = momentum;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Forward pass                                                        */
/* ------------------------------------------------------------------ */

const double *nn_forward(NeuralNetwork *net, const double *input)
{
    if (net == NULL || input == NULL || !all_finite(input, net->sizes[0])) {
        return NULL;
    }
    memcpy(net->activations[0], input, net->sizes[0] * sizeof(double));

    for (size_t l = 1; l < net->layer_count; l++) {
        int is_output = (l == net->layer_count - 1);
        for (size_t i = 0; i < net->sizes[l]; i++) {
            const double *w = net->weights[l][i];
            const double *prev = net->activations[l - 1];
            /* Four partial sums: lets the CPU pipeline/vectorize the
               dot product instead of waiting on one accumulator. */
            double sum0 = net->biases[l][i];
            double sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
            size_t j = 0;
            size_t fan_in = net->sizes[l - 1];
            for (; j + 4 <= fan_in; j += 4) {
                sum0 += w[j] * prev[j];
                sum1 += w[j + 1] * prev[j + 1];
                sum2 += w[j + 2] * prev[j + 2];
                sum3 += w[j + 3] * prev[j + 3];
            }
            for (; j < fan_in; j++) {
                sum0 += w[j] * prev[j];
            }
            double z = (sum0 + sum1) + (sum2 + sum3);
            if (is_output) {
                /* Store the logit for now; transformed below. */
                net->activations[l][i] = z;
            } else {
                net->activations[l][i] = activate(net->hidden_activation, z);
            }
        }
        if (is_output) {
            double *out = net->activations[l];
            if (net->output_type == NN_OUTPUT_SOFTMAX_CE) {
                /* Softmax, subtracting the max logit for stability:
                   p_i = exp(z_i - max) / sum_j exp(z_j - max). */
                double max_z = out[0];
                for (size_t i = 1; i < net->sizes[l]; i++) {
                    if (out[i] > max_z) {
                        max_z = out[i];
                    }
                }
                double sum = 0.0;
                for (size_t i = 0; i < net->sizes[l]; i++) {
                    out[i] = exp(out[i] - max_z);
                    sum += out[i];
                }
                for (size_t i = 0; i < net->sizes[l]; i++) {
                    out[i] /= sum;
                }
            } else {
                for (size_t i = 0; i < net->sizes[l]; i++) {
                    out[i] = sigmoid(out[i]);
                }
            }
        }
    }
    return net->activations[net->layer_count - 1];
}

double nn_loss(NeuralNetwork *net, const double *input, const double *target)
{
    if (net == NULL || input == NULL || target == NULL ||
        !all_finite(target, net->sizes[net->layer_count - 1])) {
        return -1.0;
    }
    const double *output = nn_forward(net, input);
    if (output == NULL) {
        return -1.0;
    }
    size_t out_size = net->sizes[net->layer_count - 1];
    if (net->output_type == NN_OUTPUT_SOFTMAX_CE) {
        /* Cross-entropy: -sum(target * log(probability)). */
        double loss = 0.0;
        for (size_t i = 0; i < out_size; i++) {
            double p = output[i] < 1e-15 ? 1e-15 : output[i];
            loss -= target[i] * log(p);
        }
        return loss;
    }
    double sum = 0.0;
    for (size_t i = 0; i < out_size; i++) {
        double error = output[i] - target[i];
        sum += error * error;
    }
    return sum / (double)out_size;
}

/* ------------------------------------------------------------------ */
/* Backpropagation + SGD (with optional momentum)                      */
/* ------------------------------------------------------------------ */

double nn_train_sample(NeuralNetwork *net, const double *input,
                       const double *target, double learning_rate)
{
    if (net == NULL || input == NULL || target == NULL ||
        !isfinite(learning_rate) || learning_rate <= 0.0 ||
        !all_finite(target, net->sizes[net->layer_count - 1])) {
        return -1.0;
    }

    const double *output = nn_forward(net, input);
    if (output == NULL) {
        return -1.0;
    }
    size_t last = net->layer_count - 1;
    size_t out_size = net->sizes[last];

    /* Loss before the update, and output-layer deltas. */
    double loss;
    if (net->output_type == NN_OUTPUT_SOFTMAX_CE) {
        /* For softmax + cross-entropy the gradient w.r.t. the logits
           simplifies beautifully to (probability - target). */
        loss = 0.0;
        for (size_t i = 0; i < out_size; i++) {
            double p = output[i] < 1e-15 ? 1e-15 : output[i];
            loss -= target[i] * log(p);
            net->deltas[last][i] = output[i] - target[i];
        }
    } else {
        /* d(MSE)/d(output) = 2 * (output - target) / out_size,
           sigmoid'(z) = output * (1 - output). */
        loss = 0.0;
        for (size_t i = 0; i < out_size; i++) {
            double error = output[i] - target[i];
            loss += error * error;
            net->deltas[last][i] =
                (2.0 * error / (double)out_size) * output[i] * (1.0 - output[i]);
        }
        loss /= (double)out_size;
    }

    /* Hidden-layer deltas, from the last hidden layer back to layer 1.
       Accumulated row by row so memory access stays contiguous. */
    for (size_t l = last; l-- > 1;) {
        double *deltas = net->deltas[l];
        for (size_t j = 0; j < net->sizes[l]; j++) {
            deltas[j] = 0.0;
        }
        for (size_t i = 0; i < net->sizes[l + 1]; i++) {
            double delta_next = net->deltas[l + 1][i];
            const double *w = net->weights[l + 1][i];
            for (size_t j = 0; j < net->sizes[l]; j++) {
                deltas[j] += w[j] * delta_next;
            }
        }
        for (size_t j = 0; j < net->sizes[l]; j++) {
            deltas[j] *= activate_derivative(net->hidden_activation,
                                             net->activations[l][j]);
        }
    }

    /* Gradient descent step with momentum:
       velocity = momentum * velocity - lr * gradient
       weight  += velocity                                          */
    double mu = net->momentum;
    for (size_t l = 1; l < net->layer_count; l++) {
        for (size_t i = 0; i < net->sizes[l]; i++) {
            double delta = net->deltas[l][i];
            double *w = net->weights[l][i];
            double *v = net->weight_velocities[l][i];
            const double *prev = net->activations[l - 1];
            for (size_t j = 0; j < net->sizes[l - 1]; j++) {
                v[j] = mu * v[j] - learning_rate * delta * prev[j];
                w[j] += v[j];
            }
            net->bias_velocities[l][i] =
                mu * net->bias_velocities[l][i] - learning_rate * delta;
            net->biases[l][i] += net->bias_velocities[l][i];
        }
    }
    return loss;
}

size_t nn_parameter_count(const NeuralNetwork *net)
{
    if (net == NULL) {
        return 0;
    }
    size_t total = 0;
    for (size_t l = 1; l < net->layer_count; l++) {
        total += net->sizes[l] * net->sizes[l - 1]; /* weights */
        total += net->sizes[l];                     /* biases  */
    }
    return total;
}

/* ------------------------------------------------------------------ */
/* Save / load                                                         */
/* ------------------------------------------------------------------ */

static const char NN_MAGIC[8] = {'N', 'N', 'C', '1', 0, 0, 0, 0};

int nn_save(const NeuralNetwork *net, const char *path)
{
    if (net == NULL || path == NULL) {
        return -1;
    }
    FILE *file = fopen(path, "wb");
    if (file == NULL) {
        return -1;
    }
    uint32_t version = 1;
    uint32_t layer_count = (uint32_t)net->layer_count;
    uint32_t hidden = (uint32_t)net->hidden_activation;
    uint32_t output = (uint32_t)net->output_type;
    int ok = fwrite(NN_MAGIC, 1, sizeof(NN_MAGIC), file) == sizeof(NN_MAGIC) &&
             fwrite(&version, sizeof(version), 1, file) == 1 &&
             fwrite(&layer_count, sizeof(layer_count), 1, file) == 1 &&
             fwrite(&hidden, sizeof(hidden), 1, file) == 1 &&
             fwrite(&output, sizeof(output), 1, file) == 1;
    for (size_t l = 0; ok && l < net->layer_count; l++) {
        uint32_t size = (uint32_t)net->sizes[l];
        ok = fwrite(&size, sizeof(size), 1, file) == 1;
    }
    for (size_t l = 1; ok && l < net->layer_count; l++) {
        for (size_t i = 0; ok && i < net->sizes[l]; i++) {
            ok = fwrite(net->weights[l][i], sizeof(double), net->sizes[l - 1],
                        file) == net->sizes[l - 1];
        }
        ok = ok && fwrite(net->biases[l], sizeof(double), net->sizes[l],
                          file) == net->sizes[l];
    }
    if (fclose(file) != 0) {
        ok = 0;
    }
    return ok ? 0 : -1;
}

NeuralNetwork *nn_load(const char *path)
{
    if (path == NULL) {
        return NULL;
    }
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }
    char magic[8];
    uint32_t version = 0, layer_count = 0, hidden = 0, output = 0;
    int ok = fread(magic, 1, sizeof(magic), file) == sizeof(magic) &&
             memcmp(magic, NN_MAGIC, sizeof(magic)) == 0 &&
             fread(&version, sizeof(version), 1, file) == 1 && version == 1 &&
             fread(&layer_count, sizeof(layer_count), 1, file) == 1 &&
             layer_count >= 2 && layer_count <= 64 &&
             fread(&hidden, sizeof(hidden), 1, file) == 1 && hidden <= 2 &&
             fread(&output, sizeof(output), 1, file) == 1 && output <= 1;
    if (!ok) {
        fclose(file);
        return NULL;
    }

    size_t *sizes = (size_t *)malloc(layer_count * sizeof(size_t));
    if (sizes == NULL) {
        fclose(file);
        return NULL;
    }
    size_t total_params = 0;
    for (uint32_t l = 0; ok && l < layer_count; l++) {
        uint32_t size = 0;
        ok = fread(&size, sizeof(size), 1, file) == 1 && size >= 1 &&
             size <= 1000000;
        sizes[l] = size;
        if (ok && l > 0) {
            total_params += (size_t)size * sizes[l - 1] + size;
            ok = total_params <= 200000000; /* sanity limit: 200M params */
        }
    }
    NeuralNetwork *net = NULL;
    if (ok) {
        net = nn_create_ex(sizes, layer_count, 1, (NNActivation)hidden,
                           (NNOutput)output);
    }
    free(sizes);
    if (net == NULL) {
        fclose(file);
        return NULL;
    }
    for (size_t l = 1; ok && l < net->layer_count; l++) {
        for (size_t i = 0; ok && i < net->sizes[l]; i++) {
            ok = fread(net->weights[l][i], sizeof(double), net->sizes[l - 1],
                       file) == net->sizes[l - 1] &&
                 all_finite(net->weights[l][i], net->sizes[l - 1]);
        }
        ok = ok && fread(net->biases[l], sizeof(double), net->sizes[l],
                         file) == net->sizes[l] &&
             all_finite(net->biases[l], net->sizes[l]);
    }
    fclose(file);
    if (!ok) {
        nn_free(net);
        return NULL;
    }
    return net;
}
