cmake_minimum_required(VERSION 3.24)
project(otsl_cpp LANGUAGES CXX)

# C++ interpreter for OTSL. It parses the OTSL specs and evaluates them on
# onnx's InferenceContext, so a spec can serve as the type and shape inference
# function of an onnx OpSchema.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# onnx is built from source, with its own protobuf (ONNX_BUILD_CUSTOM_PROTOBUF).
# OTSL_ONNX_SOURCE_DIR points at a local checkout; otherwise the release that
# matches the Python package pinned in requirements.txt is fetched.
set(OTSL_ONNX_SOURCE_DIR "" CACHE PATH "Local onnx source checkout")
set(OTSL_ONNX_VERSION "v1.23.2" CACHE STRING "onnx release to fetch")

set(ONNX_BUILD_CUSTOM_PROTOBUF ON CACHE BOOL "" FORCE)
set(ONNX_ML ON CACHE BOOL "" FORCE)
set(ONNX_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
set(ONNX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ONNX_INSTALL OFF CACHE BOOL "" FORCE)
set(ONNX_GEN_PB_TYPE_STUBS OFF CACHE BOOL "" FORCE)

if(OTSL_ONNX_SOURCE_DIR)
  add_subdirectory(${OTSL_ONNX_SOURCE_DIR} onnx EXCLUDE_FROM_ALL)
else()
  include(FetchContent)
  FetchContent_Declare(
    onnx
    GIT_REPOSITORY https://github.com/onnx/onnx.git
    GIT_TAG ${OTSL_ONNX_VERSION}
    GIT_SHALLOW TRUE
    EXCLUDE_FROM_ALL
  )
  FetchContent_MakeAvailable(onnx)
endif()

# The interpreter core (parser, evaluator, built-ins) does not depend on onnx.
add_library(otsl_core STATIC
  src/parser.cpp
  src/value.cpp
  src/types.cpp
  src/builtins.cpp
  src/control_flow.cpp
  src/interpreter.cpp
)
target_include_directories(otsl_core PUBLIC include)

# The adapter to onnx's InferenceContext and schema registry.
add_library(otsl_onnx STATIC src/onnx_inference.cpp)
target_link_libraries(otsl_onnx PUBLIC otsl_core onnx)

add_executable(otsl_infer tools/otsl_infer.cpp)
target_link_libraries(otsl_infer PRIVATE otsl_onnx)

if(MSVC)
  target_compile_options(otsl_core PRIVATE /W4 /utf-8)
  target_compile_options(otsl_onnx PRIVATE /W4 /utf-8)
else()
  target_compile_options(otsl_core PRIVATE -Wall -Wextra)
  target_compile_options(otsl_onnx PRIVATE -Wall -Wextra)
endif()
