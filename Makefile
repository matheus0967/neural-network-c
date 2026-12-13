CC      ?= cc
CFLAGS  ?= -std=c11 -O3 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude
LDLIBS  += -lm

BUILD := build

all: $(BUILD)/xor $(BUILD)/circle_classifier $(BUILD)/mnist

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/nn.o: src/nn.c include/nn.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD)/xor: src/main.c $(BUILD)/nn.o
	$(CC) $(CPPFLAGS) $(CFLAGS) $^ -o $@ $(LDLIBS)

$(BUILD)/circle_classifier: examples/circle_classifier.c $(BUILD)/nn.o
	$(CC) $(CPPFLAGS) $(CFLAGS) $^ -o $@ $(LDLIBS)

$(BUILD)/mnist: examples/mnist.c $(BUILD)/nn.o
	$(CC) $(CPPFLAGS) $(CFLAGS) $^ -o $@ $(LDLIBS)

$(BUILD)/test_nn: tests/test_nn.c $(BUILD)/nn.o
	$(CC) $(CPPFLAGS) $(CFLAGS) $^ -o $@ $(LDLIBS)

test: $(BUILD)/test_nn
	./$(BUILD)/test_nn

run: $(BUILD)/xor
	./$(BUILD)/xor

circle: $(BUILD)/circle_classifier
	./$(BUILD)/circle_classifier

mnist: $(BUILD)/mnist
	./$(BUILD)/mnist

clean:
	rm -rf $(BUILD)

.PHONY: all test run circle mnist clean
