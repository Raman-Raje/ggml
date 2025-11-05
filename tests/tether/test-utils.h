#include <cstdint>
#include <random>
#include <vector>

// --- Type Aliases ---
using VVI = std::vector<std::vector<int>>;
using VVI8 = std::vector<std::vector<int8_t>>;

std::default_random_engine &get_random_engine();

VVI8 generate_random_int8_input(int batch_size, int in_features);

VVI generate_random_ternary_weights_int(int out_features, int in_features);

void transpose(const float *src, float *dst, int rows, int cols);

// Simple logging function
void test_log(const char *fmt, ...);

VVI matmul_int(const VVI8 &input, const VVI &weights);

void print_matrix(const VVI8 &matrix);

void print_matrix(const VVI &matrix);
