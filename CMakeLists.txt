cmake_minimum_required(VERSION 3.16)
project(neural_network_c C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/W4)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_library(nn src/nn.c)
target_include_directories(nn PUBLIC include)
if(NOT MSVC)
    target_link_libraries(nn PUBLIC m)
endif()

add_executable(xor src/main.c)
target_link_libraries(xor PRIVATE nn)

add_executable(circle_classifier examples/circle_classifier.c)
target_link_libraries(circle_classifier PRIVATE nn)

add_executable(mnist examples/mnist.c)
target_link_libraries(mnist PRIVATE nn)

enable_testing()
add_executable(test_nn tests/test_nn.c)
target_link_libraries(test_nn PRIVATE nn)
add_test(NAME test_nn COMMAND test_nn)
