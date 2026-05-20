cmake_minimum_required(VERSION 3.16)

project(otsl_c LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

find_package(Python3 3.10 COMPONENTS Interpreter REQUIRED)

file(GLOB OTSL_SPEC_FILES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/../otsl/specs/*.otsl
)

set(OTSL_REPO_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(OTSL_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(OTSL_GENERATED_RULES_H ${OTSL_GENERATED_DIR}/otsl-generated-rules.h)
file(RELATIVE_PATH OTSL_GENERATOR_REL
  ${OTSL_REPO_ROOT}
  ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_otsl_c_rules.py
)
file(RELATIVE_PATH OTSL_GENERATED_RULES_REL
  ${OTSL_REPO_ROOT}
  ${OTSL_GENERATED_RULES_H}
)

add_custom_command(
  OUTPUT ${OTSL_GENERATED_RULES_H}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${OTSL_GENERATED_DIR}
  COMMAND ${Python3_EXECUTABLE}
          ${OTSL_GENERATOR_REL}
          --output ${OTSL_GENERATED_RULES_REL}
  DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_otsl_c_rules.py
    ${OTSL_SPEC_FILES}
  WORKING_DIRECTORY ${OTSL_REPO_ROOT}
  VERBATIM
)

add_library(otsl_c STATIC
  ${OTSL_GENERATED_RULES_H}
  onnx.pb-c.c
  protobuf-c/protobuf-c.c
  otsl-c.c
)

target_include_directories(otsl_c
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OTSL_GENERATED_DIR}
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/protobuf-c
)

add_executable(otsl-c-test-runner
  tools/otsl-c-test-runner.c
)

target_link_libraries(otsl-c-test-runner PRIVATE otsl_c)
