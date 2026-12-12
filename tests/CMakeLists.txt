function(pvs_add_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE pvs)

    # Keep assertions active in Release test binaries.
    if(MSVC)
        target_compile_options(${name} PRIVATE /UNDEBUG)
    else()
        target_compile_options(${name} PRIVATE -UNDEBUG)
    endif()

    add_test(NAME ${name} COMMAND ${name})
endfunction()

pvs_add_test(test_vector)
pvs_add_test(test_similarity)
pvs_add_test(test_dataset)
pvs_add_test(test_io)
pvs_add_test(test_serial_search)
pvs_add_test(test_topk)
pvs_add_test(test_parallel_search)
