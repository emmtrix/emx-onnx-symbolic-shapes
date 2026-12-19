// Built-in functions whose result depends only on their evaluated arguments.
#pragma once

#include <map>
#include <string>

#include "otsl/value.h"

namespace otsl {

using Builtin = Value (*)(const List& args);

// The built-ins by name (the _BUILTINS table of otsl/numerical_engine.py,
// without the ones on ONNX type values).
const std::map<std::string, Builtin>& builtins();

// NumPy-style broadcast of two shapes (_broadcast_two).
List broadcast_two(const List& s1, const List& s2);

}  // namespace otsl
