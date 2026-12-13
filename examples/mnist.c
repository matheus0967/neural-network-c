/*
 * mnist.c - Handwritten digit recognition on MNIST, in pure C.
 *
 * Architecture: 784 (28x28 pixels) -> 128 (ReLU) -> 10 (softmax),
 * trained with backpropagation, cross-entropy loss, SGD + momentum.
 * That is 101,770 parameters learned from 60,000 training images,
 * then measured on 10,000 test images the network never saw.
 *
 * First download the dataset (about 11 MB compressed):
 *     python scripts/download_mnist.py
 * Then:
 *     make mnist                  train + evaluate + save weights
 *     ./build/mnist --predict 0   classify test image #0 with the
 *                                 saved weights and draw it as ASCII
 *
 * Options:
 *     --epochs N     training epochs        (default 10)
 *     --hidden N     hidden neurons         (default 128)
 *     --lr X         initial learning rate  (default 0.001)
 *     --data DIR     dataset directory      (default data)
 *     --weights FILE weights file           (default mnist_weights.bin)
 *     --seed N       random seed            (default 42)
 *     --predict IDX  predict one test image instead of training
 */
#include "nn.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define IMAGE_SIZE 784 /* 28 x 28 */
#define CLASSES 10

typedef struct {
    uint8_t *images; /* count * IMAGE_SIZE bytes, values 0..255 */
    uint8_t *labels; /* count bytes, values 0..9                */
    size_t count;
} Dataset;

/* ------------------------------------------------------------------ */
/* IDX file loading (the MNIST binary format, big-endian headers)     */
/* ------------------------------------------------------------------ */

static int read_be_u32(FILE *file, uint32_t *value)
{
    unsigned char bytes[4];
    if (fread(bytes, 1, 4, file) != 4) {
        return -1;
    }
    *value = ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) |
             ((uint32_t)bytes[2] << 8) | (uint32_t)bytes[3];
    return 0;
}

static int join_path(char *buffer, size_t buffer_size, const char *dir,
                     const char *name)
{
    size_t dir_len = strlen(dir);
    const char *separator =
        (dir_len > 0 && dir[dir_len - 1] != '/' && dir[dir_len - 1] != '\\')
            ? "/"
            : "";
    int written = snprintf(buffer, buffer_size, "%s%s%s", dir, separator, name);
    return (written < 0 || (size_t)written >= buffer_size) ? -1 : 0;
}

static int load_dataset(const char *dir, const char *image_name,
                        const char *label_name, Dataset *dataset)
{
    char path[1024];
    uint32_t magic = 0, count = 0, rows = 0, cols = 0;

    if (join_path(path, sizeof(path), dir, image_name) != 0) {
        return -1;
    }
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "Cannot open %s\n", path);
        return -1;
    }
    int ok = read_be_u32(file, &magic) == 0 && magic == 2051 &&
             read_be_u32(file, &count) == 0 && count > 0 &&
             read_be_u32(file, &rows) == 0 && rows == 28 &&
             read_be_u32(file, &cols) == 0 && cols == 28;
    if (!ok) {
        fprintf(stderr, "%s is not a valid MNIST image file.\n", path);
        fclose(file);
        return -1;
    }
    dataset->count = count;
    dataset->images = (uint8_t *)malloc((size_t)count * IMAGE_SIZE);
    if (dataset->images == NULL ||
        fread(dataset->images, 1, (size_t)count * IMAGE_SIZE, file) !=
            (size_t)count * IMAGE_SIZE) {
        fprintf(stderr, "Failed to read images from %s\n", path);
        fclose(file);
        return -1;
    }
    fclose(file);

    if (join_path(path, sizeof(path), dir, label_name) != 0) {
        return -1;
    }
    file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "Cannot open %s\n", path);
        return -1;
    }
    uint32_t label_count = 0;
    ok = read_be_u32(file, &magic) == 0 && magic == 2049 &&
         read_be_u32(file, &label_count) == 0 && label_count == count;
    if (!ok) {
        fprintf(stderr, "%s is not a valid MNIST label file.\n", path);
        fclose(file);
        return -1;
    }
    dataset->labels = (uint8_t *)malloc(count);
    if (dataset->labels == NULL ||
        fread(dataset->labels, 1, count, file) != count) {
        fprintf(stderr, "Failed to read labels from %s\n", path);
        fclose(file);
        return -1;
    }
    fclose(file);
    return 0;
}

static void free_dataset(Dataset *dataset)
{
    free(dataset->images);
    free(dataset->labels);
    dataset->images = NULL;
    dataset->labels = NULL;
    dataset->count = 0;
}

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

static void image_to_input(const Dataset *dataset, size_t index,
                           double input[IMAGE_SIZE])
{
    const uint8_t *pixels = dataset->images + index * IMAGE_SIZE;
    for (int i = 0; i < IMAGE_SIZE; i++) {
        input[i] = pixels[i] / 255.0; /* normalize to [0, 1] */
    }
}

static int argmax(const double *values, int count)
{
    int best = 0;
    for (int i = 1; i < count; i++) {
        if (values[i] > values[best]) {
            best = i;
        }
    }
    return best;
}

static double evaluate(NeuralNetwork *net, const Dataset *dataset)
{
    double input[IMAGE_SIZE];
    size_t correct = 0;
    for (size_t i = 0; i < dataset->count; i++) {
        image_to_input(dataset, i, input);
        const double *output = nn_forward(net, input);
        if (argmax(output, CLASSES) == dataset->labels[i]) {
            correct++;
        }
    }
    return 100.0 * (double)correct / (double)dataset->count;
}

static void draw_digit(const Dataset *dataset, size_t index)
{
    static const char shades[] = " .:-=+*#%@";
    const uint8_t *pixels = dataset->images + index * IMAGE_SIZE;
    for (int row = 0; row < 28; row++) {
        for (int col = 0; col < 28; col++) {
            int level = pixels[row * 28 + col] * 9 / 255;
            putchar(shades[level]);
            putchar(shades[level]); /* double width: pixels look square */
        }
        putchar('\n');
    }
}

static void show_prediction(NeuralNetwork *net, const Dataset *dataset,
                            size_t index)
{
    double input[IMAGE_SIZE];
    image_to_input(dataset, index, input);
    const double *output = nn_forward(net, input);
    int predicted = argmax(output, CLASSES);

    printf("\nTest image #%zu (true label: %d)\n\n", index,
           dataset->labels[index]);
    draw_digit(dataset, index);
    printf("\nPredicted: %d  %s\n\n", predicted,
           predicted == dataset->labels[index] ? "(correct)" : "(WRONG)");
    for (int digit = 0; digit < CLASSES; digit++) {
        int bar = (int)(output[digit] * 40.0 + 0.5);
        printf("  %d |", digit);
        for (int i = 0; i < bar; i++) {
            putchar('#');
        }
        printf(" %.2f%%\n", output[digit] * 100.0);
    }
}

/* Deterministic shuffle so every epoch sees a different order. */
static uint64_t shuffle_state;

static void shuffle(size_t *indices, size_t count, uint64_t seed)
{
    shuffle_state = seed != 0 ? seed : 1;
    for (size_t i = count; i-- > 1;) {
        uint64_t x = shuffle_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        shuffle_state = x;
        size_t j = (size_t)((x * UINT64_C(2685821657736338717)) % (i + 1));
        size_t tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
    }
}

/* ------------------------------------------------------------------ */
/* Main                                                                */
/* ------------------------------------------------------------------ */

typedef struct {
    int epochs;
    size_t hidden;
    double learning_rate;
    const char *data_dir;
    const char *weights_path;
    uint64_t seed;
    long predict_index; /* -1 = train */
} Options;

static void print_usage(const char *program)
{
    printf("Usage: %s [--epochs N] [--hidden N] [--lr X] [--data DIR]\n"
           "          [--weights FILE] [--seed N] [--predict INDEX]\n",
           program);
}

static int parse_options(int argc, char **argv, Options *options)
{
    options->epochs = 10;
    options->hidden = 128;
    options->learning_rate = 0.001;
    options->data_dir = "data";
    options->weights_path = "mnist_weights.bin";
    options->seed = 42;
    options->predict_index = -1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 1;
        }
        if (i + 1 >= argc) {
            fprintf(stderr, "Missing value for %s\n", argv[i]);
            return -1;
        }
        const char *value = argv[++i];
        if (strcmp(argv[i - 1], "--epochs") == 0) {
            options->epochs = atoi(value);
        } else if (strcmp(argv[i - 1], "--hidden") == 0) {
            options->hidden = (size_t)atol(value);
        } else if (strcmp(argv[i - 1], "--lr") == 0) {
            options->learning_rate = atof(value);
        } else if (strcmp(argv[i - 1], "--data") == 0) {
            options->data_dir = value;
        } else if (strcmp(argv[i - 1], "--weights") == 0) {
            options->weights_path = value;
        } else if (strcmp(argv[i - 1], "--seed") == 0) {
            options->seed = strtoull(value, NULL, 10);
        } else if (strcmp(argv[i - 1], "--predict") == 0) {
            options->predict_index = atol(value);
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i - 1]);
            print_usage(argv[0]);
            return -1;
        }
    }
    if (options->epochs < 1 || options->hidden < 1 ||
        options->learning_rate <= 0.0) {
        fprintf(stderr, "Invalid option values.\n");
        return -1;
    }
    return 0;
}

int main(int argc, char **argv)
{
    Options options;
    int parsed = parse_options(argc, argv, &options);
    if (parsed != 0) {
        return parsed > 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    Dataset test = {NULL, NULL, 0};
    if (load_dataset(options.data_dir, "t10k-images-idx3-ubyte",
                     "t10k-labels-idx1-ubyte", &test) != 0) {
        fprintf(stderr,
                "\nMNIST data not found. Download it first:\n"
                "  python scripts/download_mnist.py\n");
        return EXIT_FAILURE;
    }

    /* Predict-only mode: load saved weights, classify one test image. */
    if (options.predict_index >= 0) {
        if ((size_t)options.predict_index >= test.count) {
            fprintf(stderr, "Index must be between 0 and %zu.\n",
                    test.count - 1);
            free_dataset(&test);
            return EXIT_FAILURE;
        }
        NeuralNetwork *net = nn_load(options.weights_path);
        if (net == NULL) {
            fprintf(stderr,
                    "No trained weights at %s. Train first (run without "
                    "--predict).\n",
                    options.weights_path);
            free_dataset(&test);
            return EXIT_FAILURE;
        }
        printf("Loaded %zu parameters from %s\n", nn_parameter_count(net),
               options.weights_path);
        printf("Test accuracy: %.2f%% on %zu unseen images\n",
               evaluate(net, &test), test.count);
        show_prediction(net, &test, (size_t)options.predict_index);
        nn_free(net);
        free_dataset(&test);
        return EXIT_SUCCESS;
    }

    /* Training mode. */
    Dataset train = {NULL, NULL, 0};
    if (load_dataset(options.data_dir, "train-images-idx3-ubyte",
                     "train-labels-idx1-ubyte", &train) != 0) {
        free_dataset(&test);
        return EXIT_FAILURE;
    }

    const size_t layers[] = {IMAGE_SIZE, options.hidden, CLASSES};
    NeuralNetwork *net = nn_create_ex(layers, 3, options.seed, NN_ACT_RELU,
                                      NN_OUTPUT_SOFTMAX_CE);
    if (net == NULL) {
        fprintf(stderr, "Failed to create the network.\n");
        free_dataset(&train);
        free_dataset(&test);
        return EXIT_FAILURE;
    }
    nn_set_momentum(net, 0.9);

    printf("MNIST digit recognition - pure C, no ML libraries\n");
    printf("Architecture: 784 -> %zu (ReLU) -> 10 (softmax), %zu parameters\n",
           options.hidden, nn_parameter_count(net));
    printf("Training: %zu images | Test: %zu unseen images | "
           "SGD + momentum 0.9\n\n",
           train.count, test.count);

    size_t *order = (size_t *)malloc(train.count * sizeof(size_t));
    if (order == NULL) {
        nn_free(net);
        free_dataset(&train);
        free_dataset(&test);
        return EXIT_FAILURE;
    }
    for (size_t i = 0; i < train.count; i++) {
        order[i] = i;
    }

    double input[IMAGE_SIZE];
    double target[CLASSES];
    double learning_rate = options.learning_rate;
    clock_t total_start = clock();

    for (int epoch = 1; epoch <= options.epochs; epoch++) {
        clock_t epoch_start = clock();
        shuffle(order, train.count, options.seed + (uint64_t)epoch);
        double total_loss = 0.0;
        size_t online_correct = 0;

        for (size_t n = 0; n < train.count; n++) {
            size_t index = order[n];
            image_to_input(&train, index, input);
            for (int digit = 0; digit < CLASSES; digit++) {
                target[digit] = (digit == train.labels[index]) ? 1.0 : 0.0;
            }
            total_loss += nn_train_sample(net, input, target, learning_rate);
            /* Activations still hold the pre-update forward pass. */
            const double *output = net->activations[net->layer_count - 1];
            if (argmax(output, CLASSES) == train.labels[index]) {
                online_correct++;
            }
        }

        double test_accuracy = evaluate(net, &test);
        double seconds =
            (double)(clock() - epoch_start) / (double)CLOCKS_PER_SEC;
        printf("Epoch %2d/%d  loss %.4f  train %.2f%%  test %.2f%%  "
               "lr %.6f  (%.1fs)\n",
               epoch, options.epochs, total_loss / (double)train.count,
               100.0 * (double)online_correct / (double)train.count,
               test_accuracy, learning_rate, seconds);
        fflush(stdout);
        learning_rate *= 0.75; /* decay: big steps first, fine steps later */
    }

    double total_seconds =
        (double)(clock() - total_start) / (double)CLOCKS_PER_SEC;
    printf("\nFinal test accuracy: %.2f%% (%zu unseen images, %.1fs total)\n",
           evaluate(net, &test), test.count, total_seconds);

    if (nn_save(net, options.weights_path) == 0) {
        printf("Weights saved to %s - try: --predict 0\n",
               options.weights_path);
    } else {
        fprintf(stderr, "Warning: could not save weights to %s\n",
                options.weights_path);
    }

    show_prediction(net, &test, 0);

    free(order);
    nn_free(net);
    free_dataset(&train);
    free_dataset(&test);
    return EXIT_SUCCESS;
}
