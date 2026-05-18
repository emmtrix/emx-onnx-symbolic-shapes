cmake_minimum_required(VERSION 3.16)

project(otsl_c LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

add_library(otsl_c STATIC
  onnx.pb-c.c
  protobuf-c/protobuf-c.c
  otsl-c.c
)

target_include_directories(otsl_c
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/protobuf-c
)

add_executable(otsl-c-test-runner
  tools/otsl-c-test-runner.c
)

target_link_libraries(otsl-c-test-runner PRIVATE otsl_c)
