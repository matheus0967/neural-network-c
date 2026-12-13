/*
 * circle_classifier.c - A non-linear classification problem.
 *
 * Points inside a circle of radius 0.55 belong to class 1, points
 * outside belong to class 0. No straight line can separate the two
 * classes, so the hidden layers have to learn a curved decision
 * boundary. The program reports accuracy on a held-out test set that
 * the network never trained on, and draws the learned boundary as
 * ASCII art.
 */
#include "nn.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define TRAIN_SAMPLES 800
#define TEST_SAMPLES 400
#define EPOCHS 300

/* Same xorshift64* family as the library, kept local to the example. */
static uint64_t rng_state = UINT64_C(0x123456789ABCDEF);

static double random_uniform(void) /* [0, 1) */
{
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return (double)((x * UINT64_C(2685821657736338717)) >> 11) *
           (1.0 / 9007199254740992.0);
}

static void make_sample(double point[2], double *label)
{
    point[0] = random_uniform() * 2.0 - 1.0; /* x in [-1, 1] */
    point[1] = random_uniform() * 2.0 - 1.0; /* y in [-1, 1] */
    double distance = sqrt(point[0] * point[0] + point[1] * point[1]);
    *label = distance < 0.55 ? 1.0 : 0.0;
}

int main(void)
{
    static double train_x[TRAIN_SAMPLES][2];
    static double train_y[TRAIN_SAMPLES];
    static double test_x[TEST_SAMPLES][2];
    static double test_y[TEST_SAMPLES];

    for (int i = 0; i < TRAIN_SAMPLES; i++) {
        make_sample(train_x[i], &train_y[i]);
    }
    for (int i = 0; i < TEST_SAMPLES; i++) {
        make_sample(test_x[i], &test_y[i]);
    }

    const size_t layers[] = {2, 16, 16, 1};
    NeuralNetwork *net = nn_create(layers, 4, 7);
    if (net == NULL) {
        fprintf(stderr, "Failed to create the network.\n");
        return EXIT_FAILURE;
    }

    printf("Circle classifier - 2 -> 16 -> 16 -> 1, %zu parameters\n",
           nn_parameter_count(net));
    printf("Training on %d points, testing on %d unseen points\n\n",
           TRAIN_SAMPLES, TEST_SAMPLES);

    for (int epoch = 1; epoch <= EPOCHS; epoch++) {
        double total_loss = 0.0;
        for (int i = 0; i < TRAIN_SAMPLES; i++) {
            total_loss += nn_train_sample(net, train_x[i], &train_y[i], 0.1);
        }
        if (epoch == 1 || epoch % 100 == 0) {
            printf("Epoch %4d   mean loss: %.6f\n", epoch,
                   total_loss / TRAIN_SAMPLES);
        }
    }

    int correct = 0;
    for (int i = 0; i < TEST_SAMPLES; i++) {
        const double *output = nn_forward(net, test_x[i]);
        int predicted = output[0] >= 0.5 ? 1 : 0;
        correct += (predicted == (int)test_y[i]);
    }
    printf("\nTest accuracy: %d/%d (%.1f%%)\n\n", correct, TEST_SAMPLES,
           100.0 * (double)correct / TEST_SAMPLES);

    printf("Learned decision boundary (# = inside the circle):\n");
    for (int row = 0; row < 21; row++) {
        for (int col = 0; col < 41; col++) {
            double point[2] = {col / 20.0 - 1.0, 1.0 - row / 10.0};
            const double *output = nn_forward(net, point);
            putchar(output[0] >= 0.5 ? '#' : '.');
        }
        putchar('\n');
    }

    nn_free(net);
    return EXIT_SUCCESS;
}
