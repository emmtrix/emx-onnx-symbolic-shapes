// The built-ins that infer control-flow bodies: if_output_types,
// loop_output_types, scan_output_types and sequence_map_output_types of
// otsl/numerical_engine.py (RFC section 9). Each returns a list of types, one
// per node output, or an empty list when the node has no body.
#pragma once

#include <functional>

#include "otsl/interpreter.h"

namespace otsl {

Value if_output_types(const NodeContext& node);
// `iterations` gives the leading dimension of the scan outputs; it is asked
// at most once, and only for a scan output with a known rank.
Value loop_output_types(const NodeContext& node, const std::function<Value()>& iterations);
Value scan_output_types(const NodeContext& node);
Value sequence_map_output_types(const NodeContext& node);

}  // namespace otsl
