#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "test-utils.h"

#include <cstdarg>
#include <iomanip>
#include <iostream>
#include <vector>

#ifdef GGML_USE_VULKAN
#include "ggml-vulkan.h"
#endif

struct ggml_model_t {
  ggml_context *ctx;
  ggml_context *ctx0;
  ggml_cgraph *gf;
  ggml_backend_t backend = nullptr;
  ggml_backend_buffer_t buffer = nullptr;
  ggml_gallocr_t allocr;
};

struct test_model {
  ggml_model_t ggm;
  struct ggml_tensor *A;
  struct ggml_tensor *B;
};

void alloc_model(ggml_model_t &model) {
  model.buffer = ggml_backend_alloc_ctx_tensors(model.ctx, model.backend);
  model.allocr =
      ggml_gallocr_new(ggml_backend_get_default_buffer_type(model.backend));
}

ggml_backend_t make_backend() {
  ggml_backend_t backend = NULL;

#ifdef GGML_USE_VULKAN
  backend = ggml_backend_vk_init(0);
  GGML_ASSERT(backend != NULL);
#endif

  if (!backend) {
    backend = ggml_backend_cpu_init();
  }

  return backend;
}

void model_ctx_init(ggml_model_t &model, const int num_tensors) {
  struct ggml_init_params params {
    .mem_size = ggml_tensor_overhead() * num_tensors, .mem_buffer = NULL,
    .no_alloc = true,
  };
  model.ctx = ggml_init(params);
}

void initialize_model(ggml_model_t &model, const int num_tensors) {

  model_ctx_init(model, num_tensors);
  model.backend = make_backend();

  static std::vector<uint8_t> buf(
      ggml_tensor_overhead() * GGML_DEFAULT_GRAPH_SIZE + ggml_graph_overhead());
  struct ggml_init_params params0 = {
      .mem_size = buf.size(),
      .mem_buffer = buf.data(),
      .no_alloc = true,
  };

  model.ctx0 = ggml_init(params0);
  model.gf = ggml_new_graph(model.ctx0);
}

struct ggml_tensor *compute_graph(ggml_model_t &model) {
  ggml_gallocr_alloc_graph(model.allocr, model.gf);
  ggml_backend_graph_compute(model.backend, model.gf);
  return ggml_graph_node(model.gf, -1);
}

void free_model(const ggml_model_t &model) {
  ggml_gallocr_free(model.allocr);
  ggml_free(model.ctx);
  ggml_backend_buffer_free(model.buffer);
  ggml_backend_free(model.backend);
  ggml_free(model.ctx0);
}

void initialize_tensors(test_model &model, float *A_data, float *B_data, int M,
                        int K, int N) {

  model.A = ggml_new_tensor_2d(model.ggm.ctx, GGML_TYPE_Q8_0, K, M);
  model.B = ggml_new_tensor_2d(model.ggm.ctx, GGML_TYPE_TQ2_0, K, N);

  alloc_model(model.ggm);
  ggml_backend_tensor_set(model.A, A_data, 0, ggml_nbytes(model.A));
  ggml_backend_tensor_set(model.B, B_data, 0, ggml_nbytes(model.B));
}

void build_matmul_graph(const test_model &model) {
  struct ggml_tensor *out =
      ggml_bitlinear_mul_mat(model.ggm.ctx0, model.A, model.B);
  ggml_build_forward_expand(model.ggm.gf, out);
}

void test_bitlinear(const std::string &test_name, int M, int K, int N) {
  auto int8_input = generate_random_int8_input(M, K);
  auto ternary_weights = generate_random_ternary_weights_int(N, K);

  // Flatten input
  std::vector<float> input_flat(M * K);
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < K; ++j)
      input_flat[i * K + j] = static_cast<float>(int8_input[i][j]);

  // Flatten and transpose weights
  std::vector<float> weight_flat(N * K);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < K; ++j)
      weight_flat[j * N + i] = static_cast<float>(ternary_weights[i][j]);

  // Expected output
  auto expected = matmul_int(int8_input, ternary_weights);
  std::vector<float> expected_flat(M * N);
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j)
      expected_flat[i * N + j] = static_cast<float>(expected[i][j]);

  test_model model;
  initialize_model(model.ggm, 2);
  initialize_tensors(model, input_flat.data(), weight_flat.data(), M, K, N);

  build_matmul_graph(model);
  ggml_gallocr_reserve(model.ggm.allocr, model.ggm.gf);

  struct ggml_tensor *result = compute_graph(model.ggm);
  std::vector<float> out_data(ggml_nelements(result));
  ggml_backend_tensor_get(result, out_data.data(), 0, ggml_nbytes(result));

  std::vector<float> final_out(M * N);
  transpose(out_data.data(), final_out.data(), M, N);

  float epsilon = 1e-3f;
  bool passed = true;
  for (int i = 0; i < M * N; ++i) {
    if (std::fabs(final_out[i] - expected_flat[i]) > epsilon) {
      passed = false;
      std::cerr << "Mismatch at index " << i << ": got " << final_out[i]
                << ", expected " << expected_flat[i] << "\n";
    }
  }

  printf("MatMul %s test %s!\n", test_name.c_str(),
         passed ? "PASSED" : "FAILED");

  free_model(model.ggm);
}

int main(int argc, const char *argv[]) {
  test_log("---- Running Vulkan Bitlinear Test ----");
  test_bitlinear("Bitlinear", 2, 1, 16);
  test_log("---- Done ----");
  return 0;
}