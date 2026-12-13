# Neural Network in C

A multilayer perceptron (MLP) built **from scratch in pure C11** — no
machine-learning libraries, no external dependencies. Only the C standard
library and `libm`.

The goal of this project is to understand how a neural network really
works: every weight, every gradient and every update is written by hand.
It goes all the way from learning XOR to recognizing handwritten digits
on MNIST with **98.17% accuracy**.

## What it does

| Program | Problem | Result |
| --- | --- | --- |
| `xor` | Learn the XOR function (not linearly separable) | **4/4 correct**, loss 0.30 → 0.000037 |
| `circle_classifier` | Classify points inside vs. outside a circle | **99.2%** accuracy on 400 unseen test points |
| `mnist` | Recognize handwritten digits (MNIST) | **98.17%** accuracy on 10,000 unseen test images |

## MNIST digit recognition

Architecture: **784 → 128 (ReLU) → 10 (softmax)** — 101,770 parameters,
trained with backpropagation, cross-entropy loss, SGD + momentum and a
decaying learning rate. Weights are saved to a file, so after training
you can classify images instantly without retraining.

```bash
python scripts/download_mnist.py   # one-time dataset download (~11 MB)
make mnist                         # train 10 epochs + save weights
./build/mnist --predict 0          # classify test image #0, ASCII art
```

Real training run (single CPU core, no libraries):

```
Epoch  1/10  loss 0.2154  train 93.55%  test 96.57%
Epoch  2/10  loss 0.0905  train 97.27%  test 97.29%
Epoch  3/10  loss 0.0613  train 98.12%  test 97.66%
Epoch  5/10  loss 0.0343  train 99.03%  test 97.91%
Epoch  8/10  loss 0.0218  train 99.50%  test 98.20%
Epoch 10/10  loss 0.0188  train 99.66%  test 98.17%

Final test accuracy: 98.17% (10000 unseen images)
```

And the prediction view draws the digit and shows the probability of
each class:

```
Test image #0 (true label: 7)

            ::**++++::..
            ##%%%%%%%%%%******************..
            ::==::==++%%%%##%%%%%%%%%%%%%%==
                        ::  ::::::::  %%%%--
                                    ::%%##
                                    %%@@::
                                  ==%%%%..
                                ::%%%%::
                                ==%%**
                                ##%%::
                              ==%%**
                            ::%%%%::
                            ##%%++
                          ##%%##..
                        ..%%%%::
                      ..##%%==
                      ==%%%%..
                    ::%%%%%%..
                    ==%%%%##..
                    ==%%##

Predicted: 7  (correct)

  7 |######################################## 99.90%
  3 | 0.09%
  ... (all other digits ~0%)
```

Options: `--epochs`, `--hidden`, `--lr`, `--seed`, `--data`,
`--weights`, `--predict INDEX`. Try `--hidden 256` or `--epochs 20`
and see how the accuracy changes.

## XOR demo

```
$ make run
Neural network in pure C - learning XOR
Architecture: 2 -> 8 (tanh) -> 1 (sigmoid), 33 parameters

Epoch     1   mean loss: 0.304851
Epoch  1000   mean loss: 0.000238
Epoch  5000   mean loss: 0.000037

Results after training:
  A  B | expected | predicted | class
  0  0 |    0     |   0.0050  |   0
  0  1 |    1     |   0.9940  |   1
  1  0 |    1     |   0.9937  |   1
  1  1 |    0     |   0.0069  |   0

Accuracy: 4/4
```

## How it works

- **Architecture** — any number of layers, e.g. `{784, 128, 10}`.
  Hidden activation is configurable: `tanh`, `ReLU` or `sigmoid`.
- **Output modes** — sigmoid + mean squared error for binary problems,
  or **softmax + cross-entropy** for multi-class problems like MNIST.
  For softmax + cross-entropy, the output gradient simplifies to
  `probability − target`, which is both elegant and stable.
- **Initialization** — Xavier/Glorot uniform, or He uniform for ReLU
  layers, keeping the signal variance stable across layers.
- **Training** — backpropagation + stochastic gradient descent with
  optional **momentum** (velocity per parameter) and, in the MNIST
  example, a decaying learning rate and per-epoch shuffling.
- **Determinism** — randomness comes from a seeded xorshift64*
  generator, so the same seed always gives the same network and the
  same results. Experiments are reproducible and tests are reliable.
- **Persistence** — `nn_save` / `nn_load` store the architecture and
  all weights in a binary file: train once, predict later.

For each neuron, the forward pass computes:

```
z = bias + Σ (weight × previous activation)
activation = f(z)     f = tanh / ReLU / sigmoid, softmax at the output
```

Backpropagation then computes an error term (*delta*) for every neuron —
starting at the output and flowing backwards through the weights — and
each weight moves a small step against its gradient:

```
velocity = momentum × velocity − learning_rate × delta × previous activation
weight  += velocity
```

## Build and run

### Linux / macOS / WSL

```bash
make          # build all examples
make run      # XOR demo
make circle   # circle classifier
make mnist    # MNIST (download the dataset first, see above)
make test     # run the test suite (26 checks)
```

### Windows (CMake + Visual Studio)

```powershell
python scripts\download_mnist.py
cmake -S . -B build
cmake --build build --config Release
.\build\Release\xor.exe
.\build\Release\mnist.exe
.\build\Release\mnist.exe --predict 0
```

With MinGW/MSYS2, `make` works the same as on Linux.

## Using the library in your own code

```c
#include "nn.h"

int main(void)
{
    /* MNIST-style network: ReLU hidden layer, softmax output */
    const size_t layers[] = {784, 128, 10};
    NeuralNetwork *net = nn_create_ex(layers, 3, 42,
                                      NN_ACT_RELU, NN_OUTPUT_SOFTMAX_CE);
    nn_set_momentum(net, 0.9);

    /* input: 784 normalized pixels, target: one-hot label */
    nn_train_sample(net, input, target, 0.001);

    const double *probabilities = nn_forward(net, input);
    nn_save(net, "weights.bin");   /* train once, predict later */
    nn_free(net);
    return 0;
}
```

## Project structure

```
include/nn.h                 public API
src/nn.c                     the network: forward + backpropagation
src/main.c                   XOR demo
examples/circle_classifier.c non-linear classification + ASCII boundary
examples/mnist.c             MNIST training, evaluation, ASCII prediction
scripts/download_mnist.py    one-time dataset download (stdlib only)
tests/test_nn.c              26 checks, no test framework needed
Makefile                     make / make test / make run / make mnist
CMakeLists.txt               cross-platform build (incl. Windows/MSVC)
```

## Tests

`make test` covers invalid arguments, parameter counting, output range,
seed determinism, loss reduction, XOR convergence, softmax probabilities
summing to 1, cross-entropy training, momentum validation, and
save/load round-trips. The code is also clean under AddressSanitizer +
UndefinedBehaviorSanitizer.

## Roadmap

- [x] Save/load trained weights to a file
- [x] Momentum
- [x] Softmax output + cross-entropy loss for multi-class problems
- [x] ReLU activation option
- [x] Train on MNIST handwritten digits (784 → 128 → 10, 98.17%)
- [ ] Mini-batch training
- [ ] Data augmentation (small shifts/rotations) to push past 98.5%
- [ ] A small convolutional network (CNN) from scratch
- [ ] Draw your own digit and classify it

## Author

**Matheus Garcia** — Artificial Intelligence student at FIAP and Systems
Development student at ETEC, interested in AI engineering, intelligent
agents and automation.
[GitHub](https://github.com/matheus0967)

## License

MIT
