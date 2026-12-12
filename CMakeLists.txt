cmake_minimum_required(VERSION 3.16)
project(ParallelVectorSearch LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(pvs STATIC
    src/core/dataset.cpp
    src/core/similarity.cpp
    src/core/topk.cpp
    src/core/vector.cpp
    src/search/serial_search.cpp
    src/search/search.cpp
    src/search/parallel_search.cpp
)
target_include_directories(pvs PUBLIC include)
target_compile_features(pvs PUBLIC cxx_std_17)
target_link_libraries(pvs PRIVATE OpenMP::OpenMP_CXX)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
