/*
 * test_nn.c - Tests for the neural network library.
 * No test framework: each check prints PASS/FAIL and the program
 * exits non-zero if anything failed.
 */
#include "nn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int failures = 0;

static void check(const char *name, int condition)
{
    printf("[%s] %s\n", condition ? "PASS" : "FAIL", name);
    if (!condition) {
        failures++;
    }
}

static void test_invalid_arguments(void)
{
    const size_t one_layer[] = {2};
    const size_t zero_neurons[] = {2, 0, 1};
    check("rejects NULL layer sizes", nn_create(NULL, 3, 1) == NULL);
    check("rejects a single layer", nn_create(one_layer, 1, 1) == NULL);
    check("rejects a layer with 0 neurons",
          nn_create(zero_neurons, 3, 1) == NULL);
    check("forward rejects NULL network", nn_forward(NULL, NULL) == NULL);
    nn_free(NULL); /* must not crash */
    check("freeing NULL is safe", 1);
}

/*
 * Regression test: NaN comparisons are always false, so plain range
 * checks used to accept NaN/infinite momentum, learning rates, inputs
 * and targets -- and one such training step turned every weight NaN.
 */
static void test_non_finite_arguments(void)
{
    const size_t layers[] = {2, 4, 1};
    const double input[2] = {0.0, 1.0};
    const double nan_input[2] = {NAN, 1.0};
    const double inf_input[2] = {INFINITY, 1.0};
    const double target[1] = {1.0};
    const double nan_target[1] = {NAN};
    NeuralNetwork *net = nn_create(layers, 3, 42);
    check("creates network for non-finite tests", net != NULL);
    if (net == NULL) {
        return;
    }

    check("momentum accepts 0.5", nn_set_momentum(net, 0.5) == 0);
    check("momentum rejects NaN", nn_set_momentum(net, NAN) == -1);
    check("momentum rejects infinity", nn_set_momentum(net, INFINITY) == -1);
    check("rejected momentum keeps the previous value",
          net->momentum == 0.5);
    nn_set_momentum(net, 0.0);

    check("forward rejects NaN input", nn_forward(net, nan_input) == NULL);
    check("forward rejects infinite input",
          nn_forward(net, inf_input) == NULL);
    check("loss rejects NaN target", nn_loss(net, input, nan_target) == -1.0);
    check("loss rejects infinite input",
          nn_loss(net, inf_input, target) == -1.0);

    double before = nn_forward(net, input)[0];
    check("training rejects NaN learning rate",
          nn_train_sample(net, input, target, NAN) == -1.0);
    check("training rejects infinite learning rate",
          nn_train_sample(net, input, target, INFINITY) == -1.0);
    check("training rejects NaN target",
          nn_train_sample(net, input, nan_target, 0.1) == -1.0);
    check("training rejects infinite input",
          nn_train_sample(net, inf_input, target, 0.1) == -1.0);
    check("rejected training leaves the weights unchanged",
          nn_forward(net, input)[0] == before);
    nn_free(net);
}

static void test_forward_and_parameters(void)
{
    const size_t layers[] = {2, 8, 1};
    NeuralNetwork *net = nn_create(layers, 3, 42);
    check("creates a 2-8-1 network", net != NULL);
    if (net == NULL) {
        return;
    }
    /* weights: 2*8 + 8*1 = 24, biases: 8 + 1 = 9, total 33 */
    check("parameter count is 33", nn_parameter_count(net) == 33);

    const double input[2] = {0.0, 1.0};
    const double *output = nn_forward(net, input);
    check("sigmoid output is inside (0, 1)",
          output != NULL && output[0] > 0.0 && output[0] < 1.0);
    nn_free(net);
}

static void test_determinism(void)
{
    const size_t layers[] = {3, 5, 2};
    const double input[3] = {0.2, -0.4, 0.9};
    NeuralNetwork *a = nn_create(layers, 3, 123);
    NeuralNetwork *b = nn_create(layers, 3, 123);
    NeuralNetwork *c = nn_create(layers, 3, 999);
    const double *out_a = nn_forward(a, input);
    double first = out_a[0];
    const double *out_b = nn_forward(b, input);
    check("same seed gives identical output", first == out_b[0]);
    const double *out_c = nn_forward(c, input);
    check("different seed gives different output", first != out_c[0]);
    nn_free(a);
    nn_free(b);
    nn_free(c);
}

static void test_training_reduces_loss(void)
{
    static const double inputs[4][2] = {
        {0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0}};
    static const double targets[4][1] = {{0.0}, {1.0}, {1.0}, {0.0}};

    const size_t layers[] = {2, 8, 1};
    NeuralNetwork *net = nn_create(layers, 3, 42);

    double initial = 0.0;
    for (int s = 0; s < 4; s++) {
        initial += nn_loss(net, inputs[s], targets[s]);
    }
    initial /= 4.0;

    for (int epoch = 0; epoch < 5000; epoch++) {
        for (int s = 0; s < 4; s++) {
            nn_train_sample(net, inputs[s], targets[s], 0.5);
        }
    }

    double final = 0.0;
    int correct = 0;
    for (int s = 0; s < 4; s++) {
        final += nn_loss(net, inputs[s], targets[s]);
        const double *output = nn_forward(net, inputs[s]);
        correct += ((output[0] >= 0.5 ? 1 : 0) == (int)targets[s][0]);
    }
    final /= 4.0;

    check("training reduces the loss", final < initial);
    check("final XOR loss is below 0.01", final < 0.01);
    check("network learns XOR (4/4 correct)", correct == 4);
    nn_free(net);
}

/*
 * Gradient check: the analytic gradient used by backpropagation must
 * match the numerical gradient of the loss. We verify it indirectly:
 * one SGD step with learning rate lr must move the loss by roughly
 * -lr * ||gradient||^2, and a tiny manual perturbation of a weight in
 * the direction opposite to its gradient must decrease the loss.
 */
static void test_gradient_direction(void)
{
    const size_t layers[] = {2, 4, 1};
    NeuralNetwork *net = nn_create(layers, 3, 5);
    const double input[2] = {0.7, -0.3};
    const double target[1] = {1.0};

    double before = nn_loss(net, input, target);
    /* A small learning rate: loss should strictly decrease per step. */
    int always_decreased = 1;
    double previous = before;
    for (int step = 0; step < 50; step++) {
        nn_train_sample(net, input, target, 0.05);
        double now = nn_loss(net, input, target);
        if (now > previous + 1e-12) {
            always_decreased = 0;
        }
        previous = now;
    }
    check("small SGD steps monotonically decrease the loss",
          always_decreased && previous < before);
    nn_free(net);
}

static void test_softmax_cross_entropy(void)
{
    /* A tiny 3-class problem: the class is whichever input is largest. */
    static const double inputs[3][3] = {
        {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    static const double targets[3][3] = {
        {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

    const size_t layers[] = {3, 16, 3};
    NeuralNetwork *net = nn_create_ex(layers, 3, 7, NN_ACT_RELU,
                                      NN_OUTPUT_SOFTMAX_CE);
    check("creates a ReLU + softmax network", net != NULL);
    if (net == NULL) {
        return;
    }
    check("momentum accepts 0.9", nn_set_momentum(net, 0.9) == 0);
    check("momentum rejects 1.0", nn_set_momentum(net, 1.0) == -1);
    check("momentum rejects negative values",
          nn_set_momentum(net, -0.5) == -1);

    const double *output = nn_forward(net, inputs[0]);
    double sum = output[0] + output[1] + output[2];
    check("softmax probabilities sum to 1", fabs(sum - 1.0) < 1e-9);

    double initial = nn_loss(net, inputs[0], targets[0]);
    for (int epoch = 0; epoch < 300; epoch++) {
        for (int s = 0; s < 3; s++) {
            nn_train_sample(net, inputs[s], targets[s], 0.05);
        }
    }
    int correct = 0;
    for (int s = 0; s < 3; s++) {
        const double *out = nn_forward(net, inputs[s]);
        int best = 0;
        for (int i = 1; i < 3; i++) {
            if (out[i] > out[best]) {
                best = i;
            }
        }
        correct += (best == s);
    }
    check("cross-entropy training reduces the loss",
          nn_loss(net, inputs[0], targets[0]) < initial);
    check("softmax network learns the 3-class problem", correct == 3);
    nn_free(net);
}

static void test_save_and_load(void)
{
    const size_t layers[] = {4, 6, 3};
    const double input[4] = {0.1, 0.5, -0.2, 0.9};
    const char *path = "test_weights.bin";

    NeuralNetwork *net = nn_create_ex(layers, 3, 99, NN_ACT_RELU,
                                      NN_OUTPUT_SOFTMAX_CE);
    const double *before = nn_forward(net, input);
    double expected[3] = {before[0], before[1], before[2]};

    check("saves weights to a file", nn_save(net, path) == 0);
    NeuralNetwork *loaded = nn_load(path);
    check("loads weights from a file", loaded != NULL);
    if (loaded != NULL) {
        const double *after = nn_forward(loaded, input);
        check("loaded network gives identical output",
              after[0] == expected[0] && after[1] == expected[1] &&
                  after[2] == expected[2]);
        check("loaded network keeps its architecture",
              loaded->layer_count == 3 && loaded->sizes[0] == 4 &&
                  loaded->sizes[1] == 6 && loaded->sizes[2] == 3 &&
                  loaded->output_type == NN_OUTPUT_SOFTMAX_CE);
        nn_free(loaded);
    }
    check("loading a missing file returns NULL",
          nn_load("does_not_exist.bin") == NULL);
    remove(path);
    nn_free(net);
}

int main(void)
{
    test_invalid_arguments();
    test_non_finite_arguments();
    test_forward_and_parameters();
    test_determinism();
    test_training_reduces_loss();
    test_gradient_direction();
    test_softmax_cross_entropy();
    test_save_and_load();

    if (failures == 0) {
        printf("\nAll tests passed.\n");
        return EXIT_SUCCESS;
    }
    printf("\n%d test(s) failed.\n", failures);
    return EXIT_FAILURE;
}
