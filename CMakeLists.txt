cmake_minimum_required(VERSION 3.20)
project(diffsinger_cpp LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(MSVC)
    add_compile_options(/utf-8 /W3)
endif()

option(DIFFSINGER_BUILD_TESTS "Build tests" ON)
option(DIFFSINGER_BUILD_CLI "Build diffsinger-cli" ON)

include(cmake/Dependencies.cmake)

file(GLOB_RECURSE DIFFSINGER_CORE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/common/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/core/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/models/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/*.cpp")

add_library(diffsinger_core STATIC ${DIFFSINGER_CORE_SOURCES})
target_include_directories(diffsinger_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
    PUBLIC ${DIFFSINGER_GGML_INCLUDES})
target_link_libraries(diffsinger_core PUBLIC ${DIFFSINGER_GGML_LIBS})

if(DIFFSINGER_BUILD_CLI)
    add_executable(diffsinger-cli "${CMAKE_CURRENT_SOURCE_DIR}/src/api/cli_main.cpp")
    target_link_libraries(diffsinger-cli PRIVATE diffsinger_core)
    if(WIN32 AND DIFFSINGER_GGML_LIB_DIR)
        file(GLOB_RECURSE DIFFSINGER_GGML_DLLS "${DIFFSINGER_GGML_LIB_DIR}/*.dll")
        if(DIFFSINGER_GGML_DLLS)
            add_custom_command(TARGET diffsinger-cli POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different ${DIFFSINGER_GGML_DLLS} "$<TARGET_FILE_DIR:diffsinger-cli>")
        endif()
    endif()
endif()

if(DIFFSINGER_BUILD_TESTS)
    enable_testing()
    add_executable(test_duration "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_duration.cpp")
    target_link_libraries(test_duration PRIVATE diffsinger_core)
    add_test(NAME test_duration COMMAND test_duration)
endif()
add_executable(test_norm "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_norm.cpp")
target_link_libraries(test_norm PRIVATE diffsinger_core)
add_test(NAME test_norm COMMAND test_norm)
add_executable(test_transpose "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_transpose.cpp")
target_link_libraries(test_transpose PRIVATE diffsinger_core)
add_executable(test_lynxnet2 "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lynxnet2.cpp")
target_link_libraries(test_lynxnet2 PRIVATE diffsinger_core)
add_test(NAME test_lynxnet2 COMMAND test_lynxnet2)
add_executable(test_acoustic "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_acoustic.cpp")
target_link_libraries(test_acoustic PRIVATE diffsinger_core)
add_test(NAME test_acoustic COMMAND test_acoustic --model ${CMAKE_CURRENT_SOURCE_DIR}/models/acoustic_ref --case ${CMAKE_CURRENT_SOURCE_DIR}/testdata/acoustic0)
add_executable(test_pitch "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pitch.cpp")
target_link_libraries(test_pitch PRIVATE diffsinger_core)
add_executable(test_variance "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_variance.cpp")
target_link_libraries(test_variance PRIVATE diffsinger_core)
add_executable(test_engine_abi "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_engine_abi.cpp")
target_link_libraries(test_engine_abi PRIVATE diffsinger_core)
add_executable(test_vocoder "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vocoder.cpp")
target_link_libraries(test_vocoder PRIVATE diffsinger_core)
