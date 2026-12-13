add_executable(pvs_benchmark benchmark_comparison.cpp)
target_link_libraries(pvs_benchmark PRIVATE pvs)

if(BUILD_TESTING)
    add_test(NAME benchmark_smoke COMMAND pvs_benchmark 131 8 3 2 2)
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/smoke-dataset.csv" "1,0\n0,1\n1,1\n")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/smoke-queries.csv" "1,0\n0,1\n")
    add_test(NAME benchmark_csv_smoke COMMAND pvs_benchmark --csv
        "${CMAKE_CURRENT_BINARY_DIR}/smoke-dataset.csv"
        "${CMAKE_CURRENT_BINARY_DIR}/smoke-queries.csv" 2 2 2)
endif()
