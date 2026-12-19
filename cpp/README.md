# OTSL in C++

A C++ interpreter for OTSL that runs the specs inside onnx's own C++ shape
inference (RFC section 19, "Running Specs in onnx's C++ Inference").

- `otsl_core` (`include/otsl/{ast,parser,value,types,builtins,control_flow,interpreter}.h`):
  the lexer and parser, block conditions, the evaluator and the built-ins,
  with the numerical algebra of the Python numerical engine. It does not
  depend on onnx.
- `otsl_onnx` (`include/otsl/onnx_inference.h`): `OtslSchemaRegistry`, an
  `onnx::ISchemaRegistry` that hands out operator schemas whose type and
  shape inference and data propagation functions evaluate the specs on
  onnx's `InferenceContext` and `DataPropagationContext`; `SpecLibrary`
  loads `otsl/specs`, and `embedded_specs` reads the specs a model embeds
  for its custom operators.
- `otsl_infer`: a command line tool that runs `onnx::shape_inference::InferShapes`
  with the registry.

## Build

CMake 3.24 or newer and a C++17 compiler. onnx is built from source together
with its own copy of protobuf; by default CMake fetches the onnx release
that `requirements.txt` pins (`OTSL_ONNX_VERSION`). `-DOTSL_ONNX_SOURCE_DIR=<path>`
uses a local onnx checkout instead.

```
cmake -S cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp --config Release --target otsl_infer --parallel
```

The first build compiles protobuf and abseil and takes a while.

## Use

```
otsl_infer --specs otsl/specs model.onnx inferred.onnx
otsl_infer --specs otsl/specs --batch pairs.txt
```

`pairs.txt` holds one `input<TAB>output` pair per line. For every model the
tool prints one JSON line with the number of nodes whose spec ran
(`evaluated`), that no rule block covers (`no_block`) and that violate a
`require` (`invalid`), or an `error`; the nodes of a control-flow body count
every time the body is inferred. `--fallback-onnx` runs onnx's own inference
function where no rule block applies;
`--no-data-prop` turns data propagation, and with it the `value` results of
the specs, off.

In a program, wrap onnx's registry and pass it to `InferShapes`:

```cpp
otsl::SpecLibrary specs;
specs.load_directory("otsl/specs");
otsl::OtslSchemaRegistry registry(specs, otsl::embedded_specs(model, &warnings));
registry.namer().reserve(model);
onnx::ShapeInferenceOptions options(false, 0, /*enable_data_propagation=*/true);
onnx::shape_inference::DataValueMap values;
otsl::add_initializer_values(model.graph(), values);  // for control-flow bodies
onnx::shape_inference::InferShapes(model, &registry, options, &values);
```

## Test

`tests/test_cpp_interpreter.py` compares the interpreter with the numerical
engine on every official ONNX backend test and checks embedded specs. It is
skipped unless `OTSL_CPP_INFER` names the `otsl_infer` binary. The same
variable adds the interpreter as an engine to `tests/test_symbolic_dims.py`:

```
OTSL_CPP_INFER=build/cpp/otsl_infer python -m pytest tests/test_cpp_interpreter.py tests/test_symbolic_dims.py
```

Where the interpreter intentionally differs (floating-point values, the names
onnx gives to anonymous dimensions), the result is frozen in `tests/data/cpp_interpreter_status.json`;
regenerate it with `python -m tests.generate_cpp_interpreter_status`.

## Limits

- onnx's data propagation holds integers only, so a floating-point value that
  a node computes is not known to the nodes behind it (a constant one is).
- Control-flow bodies are inferred through onnx's `InferenceContextImpl`; on
  another implementation of `InferenceContext` their declared output types
  are used.
