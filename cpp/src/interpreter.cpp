// The OTSL evaluator: expressions, the built-ins that read the node, and the
// execution of the statements of a rule block. A port of _EvalEnv,
// _eval_expr, _eval_func and _execute_spec in otsl/numerical_engine.py.
#include "otsl/interpreter.h"

#include <algorithm>
#include <cctype>
#include <set>

#include "otsl/builtins.h"
#include "otsl/control_flow.h"

namespace otsl {

namespace {

// Fresh `?` names start with a byte no model dimension name uses in practice;
// the onnx adapter writes them as dimensions without value or name.
constexpr char kFreshPrefix = '\x01';

constexpr int64_t kUndefined = 0;
constexpr int64_t kMaxValueElements = 64;

const std::map<std::string, int64_t>& data_type_names() {
  static const std::map<std::string, int64_t> names = {
      {"UNDEFINED", 0}, {"FLOAT", 1}, {"UINT8", 2}, {"INT8", 3}, {"UINT16", 4}, {"INT16", 5},
      {"INT32", 6}, {"INT64", 7}, {"STRING", 8}, {"BOOL", 9}, {"FLOAT16", 10}, {"DOUBLE", 11},
      {"UINT32", 12}, {"UINT64", 13}, {"COMPLEX64", 14}, {"COMPLEX128", 15}, {"BFLOAT16", 16},
      {"FLOAT8E4M3FN", 17}, {"FLOAT8E4M3FNUZ", 18}, {"FLOAT8E5M2", 19}, {"FLOAT8E5M2FNUZ", 20},
      {"UINT4", 21}, {"INT4", 22}, {"FLOAT4E2M1", 23}, {"FLOAT8E8M0", 24}, {"UINT2", 25}, {"INT2", 26},
      {"FLOAT6E2M3", 27}, {"FLOAT6E3M2", 28},
  };
  return names;
}

// Bare identifiers naming element types (_TYPE_NAME_CONSTANTS).
const std::map<std::string, int64_t>& type_name_constants() {
  static const std::map<std::string, int64_t> names = {
      {"undefined", 0}, {"float", 1}, {"float16", 10}, {"double", 11}, {"int64", 7}, {"int32", 6},
      {"int16", 5}, {"int8", 3}, {"uint8", 2}, {"uint16", 4}, {"uint32", 12}, {"uint64", 13},
      {"bool", 9}, {"bfloat16", 16}, {"complex64", 14}, {"complex128", 15}, {"string", 8},
  };
  return names;
}

Value to_elem_type(const Value& v) {
  if (v.is_str()) {
    std::string upper = v.str_value();
    std::transform(upper.begin(), upper.end(), upper.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    const int64_t t = elem_type_from_name(upper);
    if (upper == "UNDEFINED" || t < 0) value_error("unknown element type name " + v.repr());
    return Value::integer(t);
  }
  return Value::integer(py_int(v));
}

class Evaluator {
 public:
  Evaluator(const SpecInputs& inputs, const NodeContext& node) : in_(inputs), node_(node) {}

  Value eval(const ExprPtr& expr);

  void bind(const std::string& name, Value value) {
    failed_.erase(name);
    lets_[name] = std::move(value);
  }

  void fail(const std::string& name, const EvalError& error) {
    lets_.erase(name);
    failed_.erase(name);
    failed_.emplace(name, error);
  }

  FreshNames& fresh() { return fresh_; }

 private:
  // Identifier lookup: let bindings, node attributes, input shapes, type names.
  Value lookup(const std::string& name) const {
    auto failed = failed_.find(name);
    if (failed != failed_.end()) throw failed->second;
    auto let = lets_.find(name);
    if (let != lets_.end()) return let->second;
    if (const AttributeInfo* attr = node_.attribute(name)) return attr->value;
    auto shape = in_.shapes.find(name);
    if (shape != in_.shapes.end()) return shape->second;
    auto type = type_name_constants().find(name);
    if (type != type_name_constants().end()) return Value::integer(type->second);
    throw EvalError("NameError", "Undefined variable: '" + name + "'");
  }

  bool has_variable(const std::string& name) const {
    return failed_.count(name) || lets_.count(name) || node_.attribute(name) || in_.shapes.count(name) ||
           type_name_constants().count(name);
  }

  Value call(const Expr& call);
  std::string input_arg_name(const Expr& call) const {
    if (call.args.empty() || call.args[0]->kind != Expr::Kind::Identifier) {
      type_error(call.text + "() expects an input name");
    }
    return call.args[0]->text;
  }
  Value arg_or(const Expr& call, size_t i, Value fallback) {
    return call.args.size() > i ? eval(call.args[i]) : std::move(fallback);
  }
  const AttributeInfo* attribute_named(const Value& name) const {
    return name.is_str() ? node_.attribute(name.str_value()) : nullptr;
  }
  Value type_of(const ExprPtr& arg);
  // full_type(arg): null when the type is not known.
  const Type* full_type_of(const Expr& call) const {
    if (call.args.empty()) index_error("list index out of range");
    if (call.args[0]->kind != Expr::Kind::Identifier) return nullptr;
    auto it = in_.full_types.find(call.args[0]->text);
    return it == in_.full_types.end() ? nullptr : &it->second;
  }

  const SpecInputs& in_;
  const NodeContext& node_;
  std::map<std::string, Value> lets_;
  std::map<std::string, EvalError> failed_;
  FreshNames fresh_;
};

Value as_list_value(const Value& v) {
  return v.is_list() ? v : Value::list({v});
}

Value Evaluator::type_of(const ExprPtr& arg) {
  if (arg->kind == Expr::Kind::Identifier) {
    auto it = in_.elem_types.find(arg->text);
    if (it != in_.elem_types.end() && !it->second.is_none()) return it->second;
  } else if (arg->kind == Expr::Kind::Index && arg->args[0]->kind == Expr::Kind::Identifier) {
    auto it = in_.elem_types.find(arg->args[0]->text);
    if (it != in_.elem_types.end() && it->second.is_list()) {
      const Value idx = eval(arg->args[1]);
      const List& types = it->second.items();
      if (py_compare("<=", Value::integer(0), idx) &&
          py_lt(idx, Value::integer(static_cast<int64_t>(types.size())))) {
        return types[static_cast<size_t>(py_int(idx))];
      }
    }
  }
  return Value::integer(kUndefined);
}

Value Evaluator::call(const Expr& c) {
  const std::string& name = c.text;
  if (name == "type") {
    if (c.args.empty()) index_error("list index out of range");
    return type_of(c.args[0]);
  }
  if (name == "full_type") {
    if (!c.args.empty() && c.args[0]->kind == Expr::Kind::Identifier) {
      auto it = in_.variadic_types.find(c.args[0]->text);
      if (it != in_.variadic_types.end()) return it->second;
    }
    const Type* tp = full_type_of(c);
    return tp ? Value::type(*tp) : Value();
  }
  if (name == "unwrap_optional_type") {
    const Type* tp = full_type_of(c);
    return tp ? Value::type(unwrap_optional_type(*tp)) : Value();
  }
  if (name == "sequence_elem_shape") {
    const Type* tp = full_type_of(c);
    auto shape = tp && tp->is_sequence() ? type_shape(sequence_elem_type(*tp)) : std::nullopt;
    if (!shape) value_error("sequence element shape is unknown");
    return Value::list(*shape);
  }
  if (name == "sequence_elem_type") {
    const Value fallback = arg_or(c, 1, Value::integer(kUndefined));
    const Type* tp = full_type_of(c);
    const int64_t t = tp && tp->is_sequence() ? type_elem_type(*tp->elem) : kUndefined;
    return Value::integer(t != kUndefined ? t : py_int(fallback));
  }
  if (name == "map_value_type") {
    const Value fallback = arg_or(c, 1, Value::integer(kUndefined));
    const Type* tp = full_type_of(c);
    const int64_t t = tp && tp->is_map() ? type_elem_type(*tp->elem) : kUndefined;
    return Value::integer(t != kUndefined ? t : py_int(fallback));
  }
  if (name == "if_output_types") return if_output_types(node_);
  if (name == "loop_output_types") {
    if (c.args.empty()) return loop_output_types(node_, [this] { return fresh_.next(); });
    const Value iterations = eval(c.args[0]);
    return loop_output_types(node_, [&iterations] { return iterations; });
  }
  if (name == "scan_output_types") return scan_output_types(node_);
  if (name == "sequence_map_output_types") return sequence_map_output_types(node_);
  if (name == "output_count") return Value::integer(node_.output_count());
  if (name == "attribute") {
    if (c.args.empty()) index_error("list index out of range");
    const Value attr_name = eval(c.args[0]);
    const Value fallback = arg_or(c, 1, Value());
    if (!attr_name.is_str() && !attr_name.is_number() && !attr_name.is_none()) type_error("unhashable type: 'list'");
    const AttributeInfo* attr = attribute_named(attr_name);
    return attr ? attr->value : fallback;
  }
  if (name == "input_present") return Value::boolean(in_.present_inputs.count(input_arg_name(c)) > 0);
  if (name == "value_known") return Value::boolean(in_.tensor_values.count(input_arg_name(c)) > 0);
  if (name == "known_value") {
    const std::string input = input_arg_name(c);
    auto it = in_.tensor_values.find(input);
    if (it == in_.tensor_values.end()) value_error("value of input '" + input + "' is not known");
    return Value::list(py_list(it->second));
  }
  if (name == "tensor_value") {
    auto it = in_.tensor_values.find(input_arg_name(c));
    return it == in_.tensor_values.end() ? Value() : Value::list(py_list(it->second));
  }
  if (name == "input_type") {
    if (c.args.empty()) index_error("list index out of range");
    const Value input = eval(c.args[0]);
    const Value fallback = arg_or(c, 1, Value::integer(kUndefined));
    if (input.is_str()) {
      auto it = in_.elem_types.find(input.str_value());
      if (it != in_.elem_types.end()) return it->second;
    }
    return fallback;
  }
  if (name == "tensor_attribute_type" || name == "tensor_attribute_shape" || name == "tensor_attribute_values") {
    if (c.args.empty()) index_error("list index out of range");
    const AttributeInfo* attr = attribute_named(eval(c.args[0]));
    if (name == "tensor_attribute_type") {
      const Value fallback = arg_or(c, 1, Value::integer(kUndefined));
      return attr && attr->is_tensor ? Value::integer(attr->tensor_type) : fallback;
    }
    const Value fallback = arg_or(c, 1, Value::list());
    if (name == "tensor_attribute_shape") {
      return attr && attr->is_tensor ? Value::list(attr->tensor_shape) : Value::list(to_shape(fallback));
    }
    if (attr && attr->is_tensor && attr->tensor_values) return Value::list(*attr->tensor_values);
    return as_list_value(fallback);
  }
  if (name == "attribute_value_type" || name == "attribute_value_shape" || name == "attribute_values") {
    if (c.args.empty()) index_error("list index out of range");
    const AttributeInfo* attr = attribute_named(eval(c.args[0]));
    if (name == "attribute_value_type") {
      const Value fallback = arg_or(c, 1, Value::integer(kUndefined));
      return attr ? Value::integer(attr->value_type) : fallback;
    }
    const Value fallback = arg_or(c, 1, Value::list());
    if (name == "attribute_value_shape") {
      return attr && attr->value_shape ? Value::list(*attr->value_shape) : Value::list(to_shape(fallback));
    }
    if (attr && attr->values) return Value::list(*attr->values);
    return as_list_value(fallback);
  }
  if (name == "shape_value" && !c.args.empty() && c.args[0]->kind == Expr::Kind::Identifier) {
    const std::string& input = c.args[0]->text;
    auto value = in_.tensor_values.find(input);
    if (value != in_.tensor_values.end()) return Value::list(py_list(value->second));
    if (in_.present_inputs.count(input)) {
      // A provided input whose contents are not known: the element count
      // follows from its static shape (_unknown_tensor_value).
      auto shape = in_.shapes.find(input);
      bool known = shape != in_.shapes.end() && shape->second.is_list();
      // The element count as in the Python engine: 0 with a zero dimension,
      // none for a negative product; its magnitude saturates above the limit.
      bool zero = false;
      bool negative = false;
      int64_t magnitude = 1;
      if (known) {
        for (const auto& d : shape->second.items()) {
          if (!is_known(d)) {
            known = false;
            break;
          }
          const int64_t n = d.int_value();
          if (n == 0) zero = true;
          if (n < 0) negative = !negative;
          const int64_t m = n < -kMaxValueElements || n > kMaxValueElements ? kMaxValueElements + 1 : (n < 0 ? -n : n);
          magnitude = std::min<int64_t>(magnitude * m, kMaxValueElements + 1);
        }
      }
      if (!known) value_error("value and element count of input '" + input + "' are unknown");
      if (zero || negative) return Value::list();
      if (magnitude > kMaxValueElements) value_error("input '" + input + "' is too large to be a shape tensor");
      return Value::list(List(static_cast<size_t>(magnitude), Value()));
    }
    if (!has_variable(input)) return Value::list();
  }
  auto builtin = builtins().find(name);
  if (builtin == builtins().end()) throw EvalError("NameError", "Unknown function: '" + name + "'");
  List args;
  for (const auto& a : c.args) args.push_back(eval(a));
  return builtin->second(args);
}

Value Evaluator::eval(const ExprPtr& expr) {
  switch (expr->kind) {
    case Expr::Kind::Number:
      return Value::integer(expr->number);
    case Expr::Kind::Unknown:
      return fresh_.next();
    case Expr::Kind::Identifier:
      return lookup(expr->text);
    case Expr::Kind::String:
      return Value::str(expr->text);
    case Expr::Kind::Shape: {
      List items;
      for (const auto& d : expr->args) items.push_back(eval(d));
      return Value::list(items);
    }
    case Expr::Kind::Index: {
      const Value obj = eval(expr->args[0]);
      const Value idx = eval(expr->args[1]);
      return py_getitem(obj, idx);
    }
    case Expr::Kind::BinOp: {
      const Value left = eval(expr->args[0]);
      const Value right = eval(expr->args[1]);
      const std::string& op = expr->text;
      if (op == "+") return dim_add(left, right);
      if (op == "-") return dim_sub(left, right);
      if (op == "*") return dim_mul(left, right);
      if (op == "and") return truth(left) ? right : left;
      if (op == "or") return truth(left) ? left : right;
      return dim_compare(op, left, right);
    }
    case Expr::Kind::Call:
      return call(*expr);
    case Expr::Kind::If:
      return truth(eval(expr->args[0])) ? eval(expr->args[1]) : eval(expr->args[2]);
  }
  type_error("Unknown expression type");
}

void store(std::map<std::string, Value>& results, const std::string& target, const std::string& field,
           Value value) {
  auto it = results.find(target);
  if (it != results.end() && !py_eq(it->second, value)) {
    throw ConstraintViolation("Conflicting assignments for " + target + "." + field);
  }
  results[target] = std::move(value);
}

void store_variadic(const Statement& stmt, const Value& val, SpecResults& results, int64_t output_count) {
  Value new_value;
  std::map<std::string, Value>* target;
  if (stmt.field == "shape") {
    if (!val.is_list()) type_error(stmt.name + ".shape needs a list of shapes");
    List shapes;
    for (const auto& item : val.items()) shapes.push_back(item.is_none() ? Value() : Value::list(to_shape(item)));
    new_value = Value::list(shapes);
    target = &results.shapes;
  } else if (stmt.field == "type") {
    if (val.is_list()) {
      List types;
      for (const auto& item : val.items()) types.push_back(to_elem_type(item));
      new_value = Value::list(types);
    } else {
      new_value = to_elem_type(val);
    }
    target = &results.types;
  } else {
    type_error(stmt.name + "." + stmt.field + " is not supported for a variadic output");
  }
  if (new_value.is_list() && static_cast<int64_t>(new_value.items().size()) != output_count) {
    throw ConstraintViolation(stmt.name + "." + stmt.field + " has " + std::to_string(new_value.items().size()) +
                              " entries for " + std::to_string(output_count) + " node outputs");
  }
  store(*target, stmt.name, stmt.field, std::move(new_value));
}

}  // namespace

Value FreshNames::next() {
  return Value::str(std::string(1, kFreshPrefix) + "unk" + std::to_string(count_++));
}

bool FreshNames::is_fresh_name(const Value& v) {
  return v.is_str() && !v.str_value().empty() && v.str_value()[0] == kFreshPrefix;
}

int64_t elem_type_from_name(const std::string& name) {
  auto it = data_type_names().find(name);
  return it == data_type_names().end() ? -1 : it->second;
}

SpecResults execute_spec(const ShapeSpec& spec, const SpecInputs& inputs, const NodeContext& node,
                         bool partial_results, bool values_only) {
  Evaluator env(inputs, node);
  SpecResults results;

  auto run_statement = [&](const Statement& stmt) {
    switch (stmt.kind) {
      case Statement::Kind::Let:
        env.bind(stmt.name, env.eval(stmt.expr));
        return;
      case Statement::Kind::Require:
        if (!truth(env.eval(stmt.expr))) {
          throw ConstraintViolation("Constraint violated at line " + std::to_string(stmt.line));
        }
        return;
      case Statement::Kind::Result:
        break;
    }
    if (inputs.present_outputs && !inputs.present_outputs->count(stmt.name)) return;
    if (values_only && stmt.field != "value") return;
    if (spec.variadic_output) {
      store_variadic(stmt, env.eval(stmt.expr), results, node.output_count());
      return;
    }
    if (stmt.field == "shape") {
      store(results.shapes, stmt.name, "shape", Value::list(to_shape(env.eval(stmt.expr))));
    } else if (stmt.field == "type") {
      store(results.types, stmt.name, "type", to_elem_type(env.eval(stmt.expr)));
    } else if (stmt.field == "value") {
      const Value val = env.eval(stmt.expr);
      if (val.is_none()) return;
      store(results.values, stmt.name, "value", as_list_value(val));
    } else if (stmt.field == "onnx_type") {
      // A type, or a list with the types of all node outputs; anything else
      // (an unknown type) records nothing.
      const Value val = env.eval(stmt.expr);
      const bool types = val.is_list() && !val.items().empty() &&
                         std::all_of(val.items().begin(), val.items().end(), [](const Value& v) { return v.is_type(); });
      if (val.is_type() || types) store(results.onnx_types, stmt.name, "onnx_type", val);
    }
  };

  for (const auto& stmt : spec.statements) {
    if (!partial_results) {
      run_statement(stmt);
      continue;
    }
    const size_t checkpoint = env.fresh().checkpoint();
    try {
      run_statement(stmt);
    } catch (const EvalError& error) {
      env.fresh().rollback(checkpoint);
      if (stmt.kind == Statement::Kind::Let) env.fail(stmt.name, error);
    }
  }
  return results;
}

}  // namespace otsl
