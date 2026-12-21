#include "otsl/control_flow.h"

#include <algorithm>

namespace otsl {

namespace {

// Bound on the body inference passes that widen the Loop-carried shapes.
constexpr int kMaxLoopWidening = 16;

constexpr int64_t kInt64 = 7;
constexpr int64_t kBool = 9;

Value type_list(const std::vector<Type>& types) {
  List items;
  for (const auto& t : types) items.push_back(Value::type(t));
  return Value::list(std::move(items));
}

// A sequence of tensors about whose shape nothing is known.
bool is_unshaped_tensor_sequence(const MaybeType& type) {
  return type && type->is_sequence() && type->elem->is_tensor() && !type->elem->shape;
}

// The INTS attribute `name`, empty when absent.
List ints_attribute(const NodeContext& node, const std::string& name) {
  const AttributeInfo* attr = node.attribute(name);
  return attr && truth(attr->value) ? py_list(attr->value) : List();
}

// Infer a Loop body; `state` holds the types of the carried values.
//
// A carried tensor may change its shape from one iteration to the next, so
// the body is first inferred with the initial types and every carried
// dimension the body changes is made unknown, until the types are stable.
// On return `state` holds the stable types and `widened` marks the carried
// tensors with a known rank they were computed for.
std::vector<Type> loop_body_output_types(const NodeContext& node, std::vector<MaybeType>& state,
                                         std::vector<bool>& widened) {
  widened.assign(state.size(), false);
  auto body_inputs = [&state] {
    std::vector<MaybeType> types = {Type::tensor(kInt64, List()), Type::tensor(kBool, List())};
    types.insert(types.end(), state.begin(), state.end());
    return types;
  };
  if (!node.infers_graphs()) return node.infer_graph("body", {}, false);
  for (size_t k = 0; k < state.size(); ++k) widened[k] = state[k] && state[k]->is_tensor() && state[k]->shape;
  bool stable = false;
  for (int pass = 0; pass < kMaxLoopWidening && !stable; ++pass) {
    const std::vector<Type> outputs = node.infer_graph("body", body_inputs(), false);
    stable = true;
    for (size_t k = 0; k < state.size(); ++k) {
      if (!widened[k]) continue;
      Type next = union_types(*state[k], 1 + k < outputs.size() ? outputs[1 + k] : Type());
      if (next != *state[k]) {
        state[k] = std::move(next);
        stable = false;
      }
    }
  }
  if (!stable) {
    for (size_t k = 0; k < state.size(); ++k) {
      if (widened[k]) state[k] = strip_shapes(*state[k]);
    }
  }
  return node.infer_graph("body", body_inputs(), true);
}

}  // namespace

Value if_output_types(const NodeContext& node) {
  if (!node.graph_size("then_branch") || !node.graph_size("else_branch")) return Value::list();
  const std::vector<Type> then_types = node.infer_graph("then_branch", {}, true);
  const std::vector<Type> else_types = node.infer_graph("else_branch", {}, true);
  std::vector<Type> result;
  for (size_t k = 0; k < then_types.size() && k < else_types.size(); ++k) {
    result.push_back(union_types(then_types[k], else_types[k]));
  }
  return type_list(result);
}

Value loop_output_types(const NodeContext& node, const std::function<Value()>& iterations) {
  const auto body = node.graph_size("body");
  if (!body) return Value::list();
  std::vector<MaybeType> carried = node.input_types();
  carried.erase(carried.begin(), carried.begin() + static_cast<std::ptrdiff_t>(std::min<size_t>(2, carried.size())));
  const std::vector<MaybeType> declared = node.output_types();
  std::vector<MaybeType> state = carried;
  std::vector<bool> widened;
  const std::vector<Type> body_types = loop_body_output_types(node, state, widened);

  std::optional<Value> trips;
  std::vector<Type> result;
  for (size_t k = 0; k + 1 < body->outputs; ++k) {
    Type output = k + 1 < body_types.size() ? body_types[k + 1] : Type();
    if (k < carried.size()) {
      if (widened[k]) {
        // Zero or more iterations: the widened carried type holds both.
        output = union_types(*state[k], output);
      } else if (carried[k]) {
        const bool optional = carried[k]->is_optional();
        if (optional && k < declared.size() && is_unshaped_tensor_sequence(declared[k])) {
          output = *declared[k];
        } else if (!(optional && is_unshaped_tensor_sequence(output))) {
          output = merge_types(output, unwrap_optional_type(*carried[k]));
        }
      }
    } else if (output.is_tensor() && output.shape) {
      if (!trips) trips = iterations();
      insert_dim(output, 0, *trips);
    }
    result.push_back(std::move(output));
  }
  return type_list(result);
}

Value sequence_map_output_types(const NodeContext& node) {
  if (!node.graph_size("body")) return Value::list();
  std::vector<MaybeType> inputs = node.input_types();
  // A dimension name the body introduces may differ from element to element;
  // the names of the inputs hold for all of them.
  std::set<std::string> keep;
  for (auto& type : inputs) {
    if (!type) continue;
    if (type->is_sequence()) type = sequence_elem_type(*type);
    collect_dim_names(*type, keep);
  }
  std::vector<Type> result;
  for (const auto& type : node.infer_graph("body", inputs, true)) {
    result.push_back(wrap_sequence(forget_dim_names(type, keep)));
  }
  return type_list(result);
}

Value scan_output_types(const NodeContext& node) {
  const auto body = node.graph_size("body");
  if (!body) return Value::list();
  const AttributeInfo* attr = node.attribute("num_scan_inputs");
  if (!attr || !attr->value.is_int()) value_error("Scan requires the num_scan_inputs attribute");
  const int64_t num_scan_inputs = attr->value.int_value();
  std::vector<MaybeType> inputs = node.input_types();
  // Scan-8 has a leading sequence_lens input and a batch axis.
  const bool batched = inputs.size() == body->inputs + 1;
  if (batched) inputs.erase(inputs.begin());
  if (inputs.size() != body->inputs || num_scan_inputs < 0 ||
      num_scan_inputs > static_cast<int64_t>(inputs.size())) {
    value_error("Scan inputs do not match the body inputs");
  }
  const size_t state_count = inputs.size() - static_cast<size_t>(num_scan_inputs);
  if (body->outputs < state_count) value_error("Scan body has fewer outputs than state variables");

  // The first known dimension wins; a known integer beats a name. Two
  // different known integers make the Scan invalid.
  auto pick = [](const Value& current, const Value& candidate) {
    if (is_known(current) && is_known(candidate) && !py_eq(current, candidate)) {
      value_error("Scan dimension mismatch: " + current.repr() + " vs " + candidate.repr());
    }
    return current.is_none() || (!is_known(current) && is_known(candidate)) ? candidate : current;
  };
  const List input_axes = ints_attribute(node, "scan_input_axes");
  auto input_axis = [&](size_t k) { return k < input_axes.size() ? py_int(input_axes[k]) : 0; };

  Value sequence_length, batch;
  for (size_t j = 0; j < inputs.size(); ++j) {
    const auto shape = inputs[j] ? type_shape(*inputs[j]) : std::nullopt;
    if (!shape) continue;
    const int64_t rank = static_cast<int64_t>(shape->size());
    if (batched && rank > 0) batch = pick(batch, (*shape)[0]);
    if (j < state_count) continue;
    int64_t axis = batched ? 1 : input_axis(j - state_count);
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) {
      value_error("scan axis " + std::to_string(axis) + " out of range for rank " + std::to_string(rank));
    }
    sequence_length = pick(sequence_length, (*shape)[static_cast<size_t>(axis)]);
  }

  // The body sees one slice per step: states without the batch axis
  // (Scan-8), scan inputs without their scan axis.
  std::vector<MaybeType> body_inputs;
  for (size_t j = 0; j < inputs.size(); ++j) {
    std::vector<int64_t> axes;
    if (batched) axes.push_back(0);
    if (j >= state_count) axes.push_back(batched ? 1 : input_axis(j - state_count));
    body_inputs.push_back(drop_dims(inputs[j], axes));
  }

  const List output_axes = ints_attribute(node, "scan_output_axes");
  std::vector<Type> result = node.infer_graph("body", body_inputs, true);
  for (size_t j = 0; j < result.size(); ++j) {
    Type& output = result[j];
    if (j < state_count) {
      if (batched) insert_dim(output, 0, batch);
      if (inputs[j]) output = merge_types(output, *inputs[j]);
    } else {
      const size_t k = j - state_count;
      insert_dim(output, !batched && k < output_axes.size() ? py_int(output_axes[k]) : 0, sequence_length);
      if (batched) insert_dim(output, 0, batch);
    }
  }
  return type_list(result);
}

}  // namespace otsl
