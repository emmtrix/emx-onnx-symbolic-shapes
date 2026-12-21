// Evaluation of one OTSL rule block on one node, mirroring _execute_spec in
// otsl/numerical_engine.py (RFC sections 7, 8, 12, 13, 17).
//
// The evaluator does not know onnx: the caller binds the node's inputs to
// the spec's input names (SpecInputs) and answers attribute queries
// (NodeContext). otsl/onnx_inference.h does that for onnx's InferenceContext.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "otsl/ast.h"
#include "otsl/types.h"
#include "otsl/value.h"

namespace otsl {

// What the built-ins see of one node attribute (_get_attribute_value & co.).
struct AttributeInfo {
  Value value;                       // INT, FLOAT, STRING and their lists, TYPE_PROTO; None otherwise
  int64_t value_type = 0;            // element type of the value (TENSOR: its data type)
  std::optional<List> value_shape;   // shape of the value as a tensor; none for e.g. graphs
  std::optional<List> values;        // flattened values; none if not available
  bool is_tensor = false;            // a TENSOR attribute
  int64_t tensor_type = 0;           //   its data type
  List tensor_shape;                 //   its dims
  std::optional<List> tensor_values;  //  its values (at most 64 elements)
};

class NodeContext {
 public:
  virtual ~NodeContext() = default;
  // The node attribute `name`, or null when the node has none of that name.
  virtual const AttributeInfo* attribute(const std::string& name) const = 0;
  // Number of node outputs, absent optional ones included.
  virtual int64_t output_count() const = 0;

  // Full types of the node inputs, none for an absent or unknown one, and
  // what the model already says about the node outputs.
  virtual std::vector<MaybeType> input_types() const { return {}; }
  virtual std::vector<MaybeType> output_types() const { return {}; }

  // Number of inputs and outputs of the graph in attribute `name`
  // (a control-flow body), or none when the node has no such graph.
  struct GraphSize {
    size_t inputs = 0;
    size_t outputs = 0;
  };
  virtual std::optional<GraphSize> graph_size(const std::string& /*name*/) const { return std::nullopt; }
  // Whether infer_graph infers the body; otherwise it gives the declared
  // output types.
  virtual bool infers_graphs() const { return false; }
  // Output types of the graph in attribute `name` whose inputs have
  // `input_types` (none: as declared), inferred in the scope of the node.
  // With `commit` the results are written into the graph, otherwise a copy
  // is inferred.
  virtual std::vector<Type> infer_graph(const std::string& /*name*/, const std::vector<MaybeType>& /*input_types*/,
                                        bool /*commit*/) const {
    return {};
  }
};

// The node's inputs bound to the spec's input names.
struct SpecInputs {
  // Shape of each input with a known shape; a variadic input maps to the
  // list of its shapes, None for an unknown one.
  std::map<std::string, Value> shapes;
  // Element type of each input with a known type; a list for a variadic one.
  std::map<std::string, Value> elem_types;
  // Full type of each input with a known type.
  std::map<std::string, Type> full_types;
  // Full types of the members of a variadic input: a list, None for an
  // unknown one.
  std::map<std::string, Value> variadic_types;
  // Flattened contents of each input whose value is known.
  std::map<std::string, Value> tensor_values;
  // Spec inputs the node provides.
  std::set<std::string> present_inputs;
  // Spec outputs the node produces; nullopt: all.
  std::optional<std::set<std::string>> present_outputs;
};

struct SpecResults {
  std::map<std::string, Value> shapes;  // a shape, or for a variadic output a list of them
  std::map<std::string, Value> types;   // an element type (int), or a list for a variadic output
  std::map<std::string, Value> values;  // flattened tensor contents
  std::map<std::string, Value> onnx_types;  // a full type, or a list of them: one per node output
};

// Issues the fresh names of the `?` literal. They are unique within one
// evaluation and recognizable (is_fresh_name), so that the caller can write
// them as dimensions without value or name.
class FreshNames {
 public:
  Value next();
  static bool is_fresh_name(const Value& v);
  size_t checkpoint() const { return count_; }
  void rollback(size_t checkpoint) { count_ = checkpoint; }

 private:
  size_t count_ = 0;
};

// Execute `spec`. With `partial_results` (model-level inference) a statement
// that fails with an EvalError fails on its own: a require is skipped, a
// result is not recorded, and a let fails every later use of its name.
// With `values_only` the results other than `value` are not evaluated.
// Throws ConstraintViolation for a falsy require or conflicting results, and
// without `partial_results` the first EvalError.
SpecResults execute_spec(const ShapeSpec& spec, const SpecInputs& inputs, const NodeContext& node,
                         bool partial_results = true, bool values_only = false);

// TensorProto.DataType value of an element type name ("FLOAT", "int64"), or -1.
int64_t elem_type_from_name(const std::string& name);

}  // namespace otsl
