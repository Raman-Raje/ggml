#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "test-utils.h"

#include <cstdarg>
#include <iomanip>
#include <iostream>

#ifdef GGML_USE_VULKAN
#include "ggml-vulkan.h"
#endif


void test_vulkan_setup() {

  // the backend to perform the computation (CPU, OpenCL, METAL)
  ggml_backend_t backend = NULL;

#ifdef GGML_USE_VULKAN
  backend = ggml_backend_vk_init(0);

  if (backend) {
    test_log("Vulkan backend is enabled");
  } else {
    test_log("Vulkan backend is not enabled");
  }
#endif
  ggml_backend_free(backend);
}

int main(int argc, const char *argv[]) {
  test_log("---- Running Vulkan Backend Setup Test ----");
  test_vulkan_setup();
  test_log("---- Done ----");
  return 0;
}