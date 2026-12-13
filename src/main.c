/*
 * main.c - Teaching a neural network the XOR function.
 *
 * XOR is the classic problem a single perceptron cannot solve, because
 * the classes are not linearly separable. A network with one hidden
 * layer can: the hidden neurons build new features, and the output
 * neuron combines them.
 *
 *     A  B | XOR
 *     0  0 |  0
 *     0  1 |  1
 *     1  0 |  1
 *     1  1 |  0
 */
#include "nn.h"

#include <stdio.h>
#include <stdlib.h>

int main(void)
{
    static const double inputs[4][2] = {
        {0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0}};
    static const double targets[4][1] = {{0.0}, {1.0}, {1.0}, {0.0}};

    const size_t layers[] = {2, 8, 1}; /* 2 inputs, 8 hidden, 1 output */
    NeuralNetwork *net = nn_create(layers, 3, 42);
    if (net == NULL) {
        fprintf(stderr, "Failed to create the network.\n");
        return EXIT_FAILURE;
    }

    printf("Neural network in pure C - learning XOR\n");
    printf("Architecture: 2 -> 8 (tanh) -> 1 (sigmoid), %zu parameters\n\n",
           nn_parameter_count(net));

    const int epochs = 5000;
    const double learning_rate = 0.5;
    for (int epoch = 1; epoch <= epochs; epoch++) {
        double total_loss = 0.0;
        for (int s = 0; s < 4; s++) {
            total_loss += nn_train_sample(net, inputs[s], targets[s],
                                          learning_rate);
        }
        if (epoch == 1 || epoch % 1000 == 0) {
            printf("Epoch %5d   mean loss: %.6f\n", epoch, total_loss / 4.0);
        }
    }

    printf("\nResults after training:\n");
    printf("  A  B | expected | predicted | class\n");
    int correct = 0;
    for (int s = 0; s < 4; s++) {
        const double *output = nn_forward(net, inputs[s]);
        int predicted_class = output[0] >= 0.5 ? 1 : 0;
        int expected_class = (int)targets[s][0];
        correct += (predicted_class == expected_class);
        printf("  %.0f  %.0f |    %d     |   %.4f  |   %d\n", inputs[s][0],
               inputs[s][1], expected_class, output[0], predicted_class);
    }
    printf("\nAccuracy: %d/4\n", correct);

    nn_free(net);
    return correct == 4 ? EXIT_SUCCESS : EXIT_FAILURE;
}
