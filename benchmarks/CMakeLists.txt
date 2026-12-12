add_executable(pvs_benchmark benchmark_comparison.cpp)
target_link_libraries(pvs_benchmark PRIVATE pvs)

if(BUILD_TESTING)
    add_test(NAME benchmark_smoke COMMAND pvs_benchmark 131 8 3 2 2)
endif()
