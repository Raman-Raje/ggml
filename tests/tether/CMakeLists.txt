set(TETHER_TESTS
    test-vulkan.cpp
    test-bitlinear.cpp
)

# Shared test utility source
set(TEST_UTILS
    test-utils.cpp
)

# Create one executable and test entry per test file
foreach(test_src IN LISTS TETHER_TESTS)
    get_filename_component(test_name ${test_src} NAME_WE)

    add_executable(${test_name} ${test_src} ${TEST_UTILS})
    target_link_libraries(${test_name} PRIVATE ggml OpenCL)
    target_include_directories(${test_name} PRIVATE ${CMAKE_SOURCE_DIR}/include)
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()
