#include "test-utils.h"
#include <cstdarg>
#include <cstdio>
#include <iomanip>
#include <iostream>

void test_log(const char *fmt, ...) {
  va_list args;
  va_start(args, fmt);
  fprintf(stderr, "[TEST] ");
  vfprintf(stderr, fmt, args);
  fprintf(stderr, "\n");
  va_end(args);
}

void transpose(const float *src, float *dst, int rows, int cols) {
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      dst[j * rows + i] = src[i * cols + j];
    }
  }
}

std::default_random_engine &get_random_engine() {
  static std::default_random_engine engine(std::random_device{}());
  return engine;
}

VVI8 generate_random_int8_input(int batch_size, int in_features) {
  std::uniform_int_distribution<int> dist(std::numeric_limits<int8_t>::min(),
                                          std::numeric_limits<int8_t>::max());

  VVI8 input(batch_size, std::vector<int8_t>(in_features));
  for (int i = 0; i < batch_size; ++i) {
    for (int j = 0; j < in_features; ++j) {
      input[i][j] = static_cast<int8_t>(dist(get_random_engine()));
    }
  }
  return input;
}

// Generate ternary weights {-1, 0, 1}
VVI generate_random_ternary_weights_int(int out_features, int in_features) {

  std::uniform_int_distribution<int> dist(0, 2);
  VVI weights(out_features, std::vector<int>(in_features));

  for (int i = 0; i < out_features; ++i) {
    for (int j = 0; j < in_features; ++j) {
      int val = dist(get_random_engine());
      weights[i][j] = val - 1;
    }
  }
  return weights;
}

VVI matmul_int(const VVI8 &input, const VVI &weights) {
  int N = input.size();
  int K = input[0].size();
  int M = weights.size();
  int K_weights = weights[0].size();

  if (K != K_weights) {
    std::cerr << "Error: Matrix inner dimensions do not match for matmul!"
              << std::endl;
    return {};
  }

  VVI output(N, std::vector<int>(M, 0));

  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < M; ++j) {
      int sum = 0;
      for (int k = 0; k < K; ++k) {
        sum += static_cast<int>(input[i][k]) * weights[j][k];
      }
      output[i][j] = sum;
    }
  }

  return output;
}

void print_matrix(const VVI8 &matrix) {
  for (const auto &row : matrix) {
    for (int8_t val : row) {
      std::cout << std::setw(5) << static_cast<int>(val);
    }
    std::cout << std::endl;
  }
}

void print_matrix(const VVI &matrix) {
  for (const auto &row : matrix) {
    for (int val : row) {
      std::cout << std::setw(5) << val;
    }
    std::cout << std::endl;
  }
}
