#include "otsl/onnx_inference.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

#include "onnx/shape_inference/implementation.h"
#include "otsl/interpreter.h"
#include "otsl/parser.h"

namespace otsl {

namespace {

constexpr int64_t kMaxValueElements = 64;

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

// The standard ONNX domains (normalized): their operators cannot be embedded.
const std::set<std::string> kStandardDomains = {"", "ai.onnx.ml", "ai.onnx.preview.training", "ai.onnx.training"};

// --- reading onnx values -------------------------------------------------------

template <typename T>
T read_raw(const std::string& raw, size_t index) {
  T v;
  std::memcpy(&v, raw.data() + index * sizeof(T), sizeof(T));
  return v;
}

double half_to_double(uint16_t h) {
  const int sign = (h >> 15) & 1;
  const int exponent = (h >> 10) & 0x1f;
  const int mantissa = h & 0x3ff;
  double v;
  if (exponent == 0) {
    v = std::ldexp(mantissa, -24);
  } else if (exponent == 31) {
    v = mantissa ? std::nan("") : INFINITY;
  } else {
    v = std::ldexp(mantissa + 1024, exponent - 25);
  }
  return sign ? -v : v;
}

// Flattened contents of a small tensor (_get_tensor_values); none when it has
// more than 64 elements or an element type the interpreter does not read.
std::optional<List> tensor_values(const onnx::TensorProto& t) {
  if (t.data_location() == onnx::TensorProto::EXTERNAL) return std::nullopt;
  int64_t count = 1;
  for (int64_t d : t.dims()) {
    if (d < 0) return std::nullopt;
    if (d == 0) count = 0;
  }
  for (int64_t d : t.dims()) {
    if (count == 0) break;
    if (d > kMaxValueElements) return std::nullopt;
    count *= d;
    if (count > kMaxValueElements) return std::nullopt;
  }
  const size_t n = static_cast<size_t>(count);
  const std::string& raw = t.raw_data();
  const bool has_raw = t.has_raw_data();
  List out;
  auto from_ints = [&](auto tag, auto field_size, auto field_at, bool as_bool) -> std::optional<List> {
    using T = decltype(tag);
    if (has_raw) {
      if (raw.size() != n * sizeof(T)) return std::nullopt;
      for (size_t k = 0; k < n; ++k) {
        const int64_t v = static_cast<int64_t>(read_raw<T>(raw, k));
        out.push_back(as_bool ? Value::boolean(v != 0) : Value::integer(v));
      }
    } else {
      if (static_cast<size_t>(field_size()) != n) return std::nullopt;
      for (size_t k = 0; k < n; ++k) {
        const int64_t v = static_cast<int64_t>(static_cast<T>(field_at(static_cast<int>(k))));
        out.push_back(as_bool ? Value::boolean(v != 0) : Value::integer(v));
      }
    }
    return out;
  };
  auto int32_size = [&] { return t.int32_data_size(); };
  auto int32_at = [&](int k) { return t.int32_data(k); };
  switch (t.data_type()) {
    case onnx::TensorProto::INT64:
      return from_ints(int64_t{}, [&] { return t.int64_data_size(); }, [&](int k) { return t.int64_data(k); }, false);
    case onnx::TensorProto::UINT64:
    case onnx::TensorProto::UINT32: {
      if (t.data_type() == onnx::TensorProto::UINT32) {
        return from_ints(uint32_t{}, [&] { return t.uint64_data_size(); }, [&](int k) { return t.uint64_data(k); },
                         false);
      }
      // A uint64 above the int64 range is not read.
      auto values = from_ints(uint64_t{}, [&] { return t.uint64_data_size(); },
                              [&](int k) { return t.uint64_data(k); }, false);
      if (values) {
        for (const auto& v : *values) {
          if (v.int_value() < 0) return std::nullopt;
        }
      }
      return values;
    }
    case onnx::TensorProto::INT32:
      return from_ints(int32_t{}, int32_size, int32_at, false);
    case onnx::TensorProto::INT16:
      return from_ints(int16_t{}, int32_size, int32_at, false);
    case onnx::TensorProto::INT8:
      return from_ints(int8_t{}, int32_size, int32_at, false);
    case onnx::TensorProto::UINT16:
      return from_ints(uint16_t{}, int32_size, int32_at, false);
    case onnx::TensorProto::UINT8:
      return from_ints(uint8_t{}, int32_size, int32_at, false);
    case onnx::TensorProto::BOOL:
      return from_ints(uint8_t{}, int32_size, int32_at, true);
    case onnx::TensorProto::FLOAT:
      if (has_raw) {
        if (raw.size() != n * sizeof(float)) return std::nullopt;
        for (size_t k = 0; k < n; ++k) out.push_back(Value::real(read_raw<float>(raw, k)));
      } else {
        if (static_cast<size_t>(t.float_data_size()) != n) return std::nullopt;
        for (size_t k = 0; k < n; ++k) out.push_back(Value::real(t.float_data(static_cast<int>(k))));
      }
      return out;
    case onnx::TensorProto::DOUBLE:
      if (has_raw) {
        if (raw.size() != n * sizeof(double)) return std::nullopt;
        for (size_t k = 0; k < n; ++k) out.push_back(Value::real(read_raw<double>(raw, k)));
      } else {
        if (static_cast<size_t>(t.double_data_size()) != n) return std::nullopt;
        for (size_t k = 0; k < n; ++k) out.push_back(Value::real(t.double_data(static_cast<int>(k))));
      }
      return out;
    case onnx::TensorProto::FLOAT16:
      if (has_raw) {
        if (raw.size() != n * sizeof(uint16_t)) return std::nullopt;
        for (size_t k = 0; k < n; ++k) out.push_back(Value::real(half_to_double(read_raw<uint16_t>(raw, k))));
      } else {
        if (static_cast<size_t>(t.int32_data_size()) != n) return std::nullopt;
        for (size_t k = 0; k < n; ++k) {
          out.push_back(Value::real(half_to_double(static_cast<uint16_t>(t.int32_data(static_cast<int>(k))))));
        }
      }
      return out;
    case onnx::TensorProto::BFLOAT16: {
      // The upper 16 bits of a float32.
      auto bf16 = [](uint16_t b) {
        const uint32_t bits = static_cast<uint32_t>(b) << 16;
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        return static_cast<double>(f);
      };
      if (has_raw) {
        if (raw.size() != n * sizeof(uint16_t)) return std::nullopt;
        for (size_t k = 0; k < n; ++k) out.push_back(Value::real(bf16(read_raw<uint16_t>(raw, k))));
      } else {
        if (static_cast<size_t>(t.int32_data_size()) != n) return std::nullopt;
        for (size_t k = 0; k < n; ++k) {
          out.push_back(Value::real(bf16(static_cast<uint16_t>(t.int32_data(static_cast<int>(k))))));
        }
      }
      return out;
    }
    default:
      return std::nullopt;
  }
}

List dims_of(const onnx::TensorProto& t) {
  List dims;
  for (int64_t d : t.dims()) dims.push_back(Value::integer(d));
  return dims;
}

Type type_from_proto(const onnx::TypeProto& proto);

AttributeInfo convert_attribute(const onnx::AttributeProto& a) {
  AttributeInfo info;
  List items;
  switch (a.type()) {
    case onnx::AttributeProto::INT:
      info.value = Value::integer(a.i());
      info.value_type = onnx::TensorProto::INT64;
      info.value_shape = List();
      break;
    case onnx::AttributeProto::INTS:
      for (int64_t v : a.ints()) items.push_back(Value::integer(v));
      info.value = Value::list(items);
      info.value_type = onnx::TensorProto::INT64;
      info.value_shape = List{Value::integer(a.ints_size())};
      break;
    case onnx::AttributeProto::FLOAT:
      info.value = Value::real(a.f());
      info.value_type = onnx::TensorProto::FLOAT;
      info.value_shape = List();
      break;
    case onnx::AttributeProto::FLOATS:
      for (float v : a.floats()) items.push_back(Value::real(v));
      info.value = Value::list(items);
      info.value_type = onnx::TensorProto::FLOAT;
      info.value_shape = List{Value::integer(a.floats_size())};
      break;
    case onnx::AttributeProto::STRING:
      info.value = Value::str(a.s());
      info.value_type = onnx::TensorProto::STRING;
      info.value_shape = List();
      break;
    case onnx::AttributeProto::STRINGS:
      for (const auto& v : a.strings()) items.push_back(Value::str(v));
      info.value = Value::list(items);
      info.value_type = onnx::TensorProto::STRING;
      info.value_shape = List{Value::integer(a.strings_size())};
      break;
    case onnx::AttributeProto::TENSOR:
      info.value_type = a.t().data_type();
      info.value_shape = dims_of(a.t());
      info.is_tensor = true;
      info.tensor_type = a.t().data_type();
      info.tensor_shape = dims_of(a.t());
      info.tensor_values = tensor_values(a.t());
      info.values = info.tensor_values;
      return info;
    case onnx::AttributeProto::TYPE_PROTO:
      info.value = Value::type(type_from_proto(a.tp()));
      return info;
    default:
      return info;
  }
  info.values = info.value.is_list() ? info.value.items() : List{info.value};
  return info;
}

// --- types -----------------------------------------------------------------------

Type type_from_proto(const onnx::TypeProto& proto) {
  switch (proto.value_case()) {
    case onnx::TypeProto::VALUE_NOT_SET:
      return Type();
    case onnx::TypeProto::kTensorType: {
      const auto& tensor = proto.tensor_type();
      if (!tensor.has_shape()) return Type::tensor(tensor.elem_type());
      List dims;
      for (const auto& d : tensor.shape().dim()) {
        if (d.has_dim_value()) {
          dims.push_back(Value::integer(d.dim_value()));
        } else if (!d.dim_param().empty()) {
          dims.push_back(Value::str(d.dim_param()));
        } else {
          dims.push_back(Value());
        }
      }
      return Type::tensor(tensor.elem_type(), std::move(dims));
    }
    case onnx::TypeProto::kSequenceType:
      return Type::sequence(type_from_proto(proto.sequence_type().elem_type()));
    case onnx::TypeProto::kOptionalType:
      return Type::optional(type_from_proto(proto.optional_type().elem_type()));
    case onnx::TypeProto::kMapType:
      return Type::map(proto.map_type().key_type(), type_from_proto(proto.map_type().value_type()));
    default: {
      Type type;
      type.kind = Type::Kind::Other;
      type.other = proto.SerializeAsString();
      return type;
    }
  }
}

MaybeType type_from_proto(const onnx::TypeProto* proto) {
  return proto ? MaybeType(type_from_proto(*proto)) : std::nullopt;
}

// The names a node's fresh dimensions get: the same fresh dimension in two
// outputs gets the same name.
class FreshDimNames {
 public:
  explicit FreshDimNames(DimNamer* namer) : namer_(namer) {}
  // The dim_param of fresh dimension `d`, or "" to leave it anonymous.
  std::string name(const Value& d) {
    if (!namer_) return "";
    auto it = names_.find(d.str_value());
    if (it == names_.end()) it = names_.emplace(d.str_value(), namer_->next()).first;
    return it->second;
  }

 private:
  DimNamer* namer_;
  std::map<std::string, std::string> names_;
};

void write_type(onnx::TypeProto* out, const Type& type, FreshDimNames& fresh) {
  out->Clear();
  switch (type.kind) {
    case Type::Kind::Unset:
      return;
    case Type::Kind::Tensor: {
      auto* tensor = out->mutable_tensor_type();
      tensor->set_elem_type(static_cast<int32_t>(type.elem_type));
      if (!type.shape) return;
      auto* proto = tensor->mutable_shape();
      for (const auto& d : *type.shape) {
        auto* dim = proto->add_dim();
        if (is_known(d)) {
          dim->set_dim_value(d.int_value());
        } else if (is_name(d)) {
          const std::string name = FreshNames::is_fresh_name(d) ? fresh.name(d) : d.str_value();
          if (!name.empty()) dim->set_dim_param(name);
        }
      }
      return;
    }
    case Type::Kind::Sequence:
      write_type(out->mutable_sequence_type()->mutable_elem_type(), *type.elem, fresh);
      return;
    case Type::Kind::Optional:
      write_type(out->mutable_optional_type()->mutable_elem_type(), *type.elem, fresh);
      return;
    case Type::Kind::Map:
      out->mutable_map_type()->set_key_type(static_cast<int32_t>(type.key_type));
      write_type(out->mutable_map_type()->mutable_value_type(), *type.elem, fresh);
      return;
    case Type::Kind::Other:
      out->ParseFromString(type.other);
      return;
  }
}

void collect_dim_params(const onnx::TypeProto& type, std::set<std::string>& names) {
  switch (type.value_case()) {
    case onnx::TypeProto::kTensorType:
      for (const auto& d : type.tensor_type().shape().dim()) {
        if (d.has_dim_param()) names.insert(d.dim_param());
      }
      break;
    case onnx::TypeProto::kSparseTensorType:
      for (const auto& d : type.sparse_tensor_type().shape().dim()) {
        if (d.has_dim_param()) names.insert(d.dim_param());
      }
      break;
    case onnx::TypeProto::kSequenceType:
      collect_dim_params(type.sequence_type().elem_type(), names);
      break;
    case onnx::TypeProto::kOptionalType:
      collect_dim_params(type.optional_type().elem_type(), names);
      break;
    case onnx::TypeProto::kMapType:
      collect_dim_params(type.map_type().value_type(), names);
      break;
    default:
      break;
  }
}

void collect_dim_params(const onnx::GraphProto& graph, std::set<std::string>& names) {
  for (const auto* infos : {&graph.input(), &graph.output(), &graph.value_info()}) {
    for (const auto& info : *infos) collect_dim_params(info.type(), names);
  }
  for (const auto& node : graph.node()) {
    for (const auto& attr : node.attribute()) {
      if (attr.has_g()) collect_dim_params(attr.g(), names);
      for (const auto& g : attr.graphs()) collect_dim_params(g, names);
      if (attr.has_tp()) collect_dim_params(attr.tp(), names);
      for (const auto& tp : attr.type_protos()) collect_dim_params(tp, names);
    }
  }
}

// What the evaluator needs of a node, for both of onnx's contexts: type
// inference (InferenceContext) and data propagation (DataPropagationContext).
class NodeView : public NodeContext {
 public:
  virtual size_t num_inputs() const = 0;
  virtual bool has_input(size_t i) const = 0;
  virtual const onnx::TypeProto* input_type(size_t i) const = 0;
  // Known contents of input `i` (at most 64 elements), if any.
  virtual std::optional<List> input_values(size_t i) const = 0;
  virtual size_t num_outputs() const = 0;
  virtual bool has_output(size_t j) const = 0;
  virtual const onnx::AttributeProto* raw_attribute(const std::string& name) const = 0;

  MaybeType present_input_type(size_t i) const {
    return has_input(i) ? type_from_proto(input_type(i)) : std::nullopt;
  }
  std::vector<MaybeType> input_types() const override {
    std::vector<MaybeType> types;
    for (size_t i = 0; i < num_inputs(); ++i) types.push_back(present_input_type(i));
    return types;
  }

  std::optional<GraphSize> graph_size(const std::string& name) const override {
    const onnx::AttributeProto* a = raw_attribute(name);
    if (!a || !a->has_g()) return std::nullopt;
    return GraphSize{static_cast<size_t>(a->g().input_size()), static_cast<size_t>(a->g().output_size())};
  }
  // Without inference of the body: its declared output types.
  std::vector<Type> infer_graph(const std::string& name, const std::vector<MaybeType>&, bool) const override {
    const onnx::AttributeProto* a = raw_attribute(name);
    return a ? graph_output_types(a->g()) : std::vector<Type>();
  }

 protected:
  static std::vector<Type> graph_output_types(const onnx::GraphProto& graph) {
    std::vector<Type> types;
    for (const auto& output : graph.output()) types.push_back(type_from_proto(output.type()));
    return types;
  }

 public:

  const AttributeInfo* attribute(const std::string& name) const override {
    auto it = cache_.find(name);
    if (it == cache_.end()) {
      const onnx::AttributeProto* a = raw_attribute(name);
      it = cache_.emplace(name, a ? std::optional<AttributeInfo>(convert_attribute(*a)) : std::nullopt).first;
    }
    return it->second ? &*it->second : nullptr;
  }

  int64_t output_count() const override { return static_cast<int64_t>(num_outputs()); }

 private:
  mutable std::map<std::string, std::optional<AttributeInfo>> cache_;
};

std::optional<List> shape_proto_values(const onnx::TensorShapeProto& shape) {
  if (shape.dim_size() > kMaxValueElements) return std::nullopt;
  List values;
  for (const auto& d : shape.dim()) {
    if (d.has_dim_value()) {
      values.push_back(Value::integer(d.dim_value()));
    } else if (!d.dim_param().empty()) {
      values.push_back(Value::str(d.dim_param()));
    } else {
      values.push_back(Value());
    }
  }
  return values;
}

// A value as onnx's data propagation stores it (booleans as 0 or 1), or
// none when an element is neither an integer, a boolean, a dimension name
// nor unknown: onnx holds no floating-point values.
std::optional<onnx::TensorShapeProto> value_as_shape_proto(const List& value) {
  onnx::TensorShapeProto proto;
  for (const auto& e : value) {
    auto* dim = proto.add_dim();
    if (is_known(e) || e.is_bool()) {
      dim->set_dim_value(e.int_value());
    } else if (is_name(e)) {
      if (!FreshNames::is_fresh_name(e)) dim->set_dim_param(e.str_value());
    } else if (!e.is_none()) {
      return std::nullopt;
    }
  }
  return proto;
}

class InferenceView : public NodeView {
 public:
  explicit InferenceView(onnx::InferenceContext& ctx)
      : ctx_(ctx), impl_(dynamic_cast<onnx::shape_inference::InferenceContextImpl*>(&ctx)) {
    if (impl_ && !impl_->graphInferenceContext_) impl_ = nullptr;
  }
  size_t num_inputs() const override { return ctx_.getNumInputs(); }
  bool has_input(size_t i) const override { return ctx_.hasInput(i); }
  const onnx::TypeProto* input_type(size_t i) const override { return ctx_.getInputType(i); }
  // An initializer or Constant, else what data propagation found.
  std::optional<List> input_values(size_t i) const override {
    if (const onnx::TensorProto* data = ctx_.getInputData(i)) return tensor_values(*data);
    if (const onnx::TensorShapeProto* symbolic = ctx_.getSymbolicInput(i)) return shape_proto_values(*symbolic);
    return std::nullopt;
  }
  size_t num_outputs() const override { return ctx_.getNumOutputs(); }
  bool has_output(size_t j) const override { return ctx_.hasOutput(j); }
  const onnx::AttributeProto* raw_attribute(const std::string& name) const override {
    return ctx_.getAttribute(name);
  }

  // The types the model declares for the node outputs.
  std::vector<MaybeType> output_types() const override {
    std::vector<MaybeType> types(num_outputs());
    if (!impl_ || !impl_->node_) return types;
    const auto& known = *impl_->graphInferenceContext_->outer_scope_value_types_by_name;
    for (size_t j = 0; j < types.size(); ++j) {
      auto it = known.find(impl_->node_->output(static_cast<int>(j)));
      if (it != known.end()) types[j] = type_from_proto(it->second);
    }
    return types;
  }

  // Bodies are inferred by onnx's own graph inferencer, which another
  // implementation of InferenceContext need not offer for a copy of a body.
  bool infers_graphs() const override { return impl_ != nullptr; }

  std::vector<Type> infer_graph(const std::string& name, const std::vector<MaybeType>& input_types,
                                bool commit) const override {
    if (!impl_) return NodeView::infer_graph(name, input_types, commit);
    auto attribute = impl_->graphProtoAttributesByName_.find(name);
    if (attribute == impl_->graphProtoAttributesByName_.end()) return {};
    onnx::GraphProto copy;
    onnx::GraphProto* body = attribute->second;
    if (!commit) {
      copy = *body;
      body = &copy;
    }
    FreshDimNames anonymous(nullptr);
    for (int i = 0; i < body->input_size() && static_cast<size_t>(i) < input_types.size(); ++i) {
      const MaybeType& type = input_types[static_cast<size_t>(i)];
      if (!type) continue;
      auto* declared = body->mutable_input(i)->mutable_type();
      write_type(declared, merge_types(type_from_proto(*declared), *type), anonymous);
    }

    // The scope of the node without the names the body declares itself. The
    // body gets its own copy of the propagated values: what one pass finds
    // must not reach the next one, nor the nodes behind this node.
    const auto& outer = *impl_->graphInferenceContext_;
    auto types = *outer.outer_scope_value_types_by_name;
    onnx::shape_inference::DataValueMap values;
    if (outer.generated_shape_data_by_name) values = *outer.generated_shape_data_by_name;
    for (const auto& input : body->input()) {
      types.erase(input.name());
      values.erase(input.name());
    }
    for (const auto& init : body->initializer()) {
      types.erase(init.name());
      values.erase(init.name());
    }
    for (const auto& node : body->node()) {
      for (const auto& output : node.output()) values.erase(output);
    }
    add_initializer_values(*body, values);
    onnx::shape_inference::GraphInferenceContext scope(std::move(types), outer.opset_imports, outer.symbol_table,
                                                       outer.model_local_functions, outer.schema_registry, &values,
                                                       outer.ir_version);
    onnx::shape_inference::GraphInferencerImpl inferencer(*body, scope, impl_->options_);
    const std::vector<const onnx::TypeProto*> as_declared(static_cast<size_t>(body->input_size()), nullptr);
    try {
      inferencer.doInferencing(as_declared, {});
    } catch (const onnx::InferenceError& e) {
      // In strict mode an error in a body is one of the model; otherwise
      // only the statement fails.
      if (impl_->options_.error_mode > 0) throw;
      throw EvalError("ValueError", e.what());
    }
    type_passed_through_outputs(*body, *outer.outer_scope_value_types_by_name, anonymous);
    return graph_output_types(*body);
  }

 private:
  // onnx gives a type to the graph outputs that a node produces. An output
  // that is a body input, an initializer or an outer value gets its type here.
  static void type_passed_through_outputs(onnx::GraphProto& body,
                                          const std::unordered_map<std::string, onnx::TypeProto*>& outer,
                                          FreshDimNames& anonymous) {
    std::set<std::string> produced;
    for (const auto& node : body.node()) produced.insert(node.output().begin(), node.output().end());
    auto type_of = [&](const std::string& name) -> MaybeType {
      for (const auto& input : body.input()) {
        if (input.name() == name) return type_from_proto(input.type());
      }
      for (const auto& init : body.initializer()) {
        if (init.name() == name) return Type::tensor(init.data_type(), dims_of(init));
      }
      auto it = outer.find(name);
      return it == outer.end() ? std::nullopt : type_from_proto(it->second);
    };
    for (auto& output : *body.mutable_output()) {
      if (produced.count(output.name())) continue;
      if (const MaybeType type = type_of(output.name())) {
        write_type(output.mutable_type(), merge_types(type_from_proto(output.type()), *type), anonymous);
      }
    }
  }

  onnx::InferenceContext& ctx_;
  onnx::shape_inference::InferenceContextImpl* impl_;
};

class PropagationView : public NodeView {
 public:
  explicit PropagationView(onnx::DataPropagationContext& ctx)
      : ctx_(ctx), impl_(dynamic_cast<onnx::shape_inference::DataPropagationContextImpl*>(&ctx)) {}
  size_t num_inputs() const override { return ctx_.getNumInputs(); }
  bool has_input(size_t i) const override {
    if (impl_) return !impl_->inputIndexToNameMap_.at(i).empty();
    return ctx_.getInputType(i) != nullptr;
  }
  const onnx::TypeProto* input_type(size_t i) const override { return ctx_.getInputType(i); }
  // What data propagation found, else an initializer or Constant. Unlike
  // DataPropagationContext::getInputData, no placeholder of unknown values
  // is made up for an input without known contents.
  std::optional<List> input_values(size_t i) const override {
    if (!impl_) {
      const onnx::TensorShapeProto* data = ctx_.getInputData(i);
      return data ? shape_proto_values(*data) : std::nullopt;
    }
    const std::string& name = impl_->inputIndexToNameMap_.at(i);
    auto generated = impl_->generatedShapeData_.find(name);
    if (generated != impl_->generatedShapeData_.end()) return shape_proto_values(generated->second);
    if (const onnx::TensorProto* data = impl_->allInputData_[i]) return tensor_values(*data);
    return std::nullopt;
  }
  size_t num_outputs() const override { return ctx_.getNumOutputs(); }
  bool has_output(size_t j) const override { return !impl_ || !impl_->outputIndexToNameMap_.at(j).empty(); }
  const onnx::AttributeProto* raw_attribute(const std::string& name) const override {
    return ctx_.getAttribute(name);
  }

 private:
  onnx::DataPropagationContext& ctx_;
  onnx::shape_inference::DataPropagationContextImpl* impl_;
};

// Bind the node's inputs to the spec's input names and run the spec.
SpecResults evaluate(const ShapeSpec& spec, const NodeView& node, bool values_only) {
  const size_t num_inputs = node.num_inputs();
  SpecInputs inputs;
  if (!spec.inputs.empty() && spec.inputs[0].variadic) {
    List shapes, types, full_types, values;
    for (size_t i = 0; i < num_inputs; ++i) {
      const MaybeType type = node.present_input_type(i);
      auto shape = type ? type_shape(*type) : std::nullopt;
      shapes.push_back(shape ? Value::list(*shape) : Value());
      types.push_back(Value::integer(type ? type_elem_type(*type) : 0));
      full_types.push_back(type ? Value::type(*type) : Value());
      // The contents of every member, unknown where not known.
      auto contents = node.has_input(i) ? node.input_values(i) : std::nullopt;
      values.push_back(contents ? Value::list(*contents) : Value());
    }
    inputs.shapes[spec.inputs[0].name] = Value::list(shapes);
    inputs.elem_types[spec.inputs[0].name] = Value::list(types);
    inputs.variadic_types[spec.inputs[0].name] = Value::list(full_types);
    inputs.tensor_values[spec.inputs[0].name] = Value::list(values);
  } else {
    for (size_t i = 0; i < spec.inputs.size() && i < num_inputs; ++i) {
      if (!node.has_input(i)) continue;
      const std::string& name = spec.inputs[i].name;
      inputs.present_inputs.insert(name);
      if (MaybeType type = node.present_input_type(i)) {
        if (auto shape = type_shape(*type)) inputs.shapes[name] = Value::list(*shape);
        inputs.elem_types[name] = Value::integer(type_elem_type(*type));
        inputs.full_types[name] = std::move(*type);
      }
      if (auto values = node.input_values(i)) inputs.tensor_values[name] = Value::list(*values);
    }
  }
  if (spec.outputs.size() > 1) {
    inputs.present_outputs.emplace();
    for (size_t j = 0; j < spec.outputs.size() && j < node.num_outputs(); ++j) {
      if (node.has_output(j)) inputs.present_outputs->insert(spec.outputs[j]);
    }
  }
  return execute_spec(spec, inputs, node, /*partial_results=*/true, values_only);
}

}  // namespace

std::string normalize_domain(const std::string& domain) {
  return domain == "ai.onnx" ? "" : domain;
}

// --- spec libraries ----------------------------------------------------------------

void SpecLibrary::load_directory(const std::string& dir) {
  namespace fs = std::filesystem;
  auto load_dir = [this](const fs::path& path, const std::string& domain) {
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(path)) {
      if (entry.is_regular_file() && entry.path().extension() == ".otsl") files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    for (const auto& file : files) {
      std::ifstream in(file, std::ios::binary);
      std::stringstream source;
      source << in.rdbuf();
      try {
        add(domain, file.stem().string(), parse_rules(source.str()));
      } catch (const SyntaxError& e) {
        throw std::runtime_error(file.string() + ": " + e.what());
      }
    }
  };
  load_dir(dir, "");
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (entry.is_directory()) load_dir(entry.path(), entry.path().filename().string());
  }
}

void SpecLibrary::add(const std::string& domain, const std::string& op_type, std::vector<ShapeSpec> blocks) {
  specs_[{normalize_domain(domain), lower(op_type)}] = std::move(blocks);
}

const std::vector<ShapeSpec>* SpecLibrary::find(const std::string& domain, const std::string& op_type) const {
  auto it = specs_.find({normalize_domain(domain), lower(op_type)});
  return it == specs_.end() ? nullptr : &it->second;
}

SpecLibrary embedded_specs(const onnx::ModelProto& model, std::vector<std::string>* warnings) {
  static const std::string prefix = "otsl/";
  SpecLibrary specs;
  for (const auto& prop : model.metadata_props()) {
    const std::string& key = prop.key();
    if (key.compare(0, prefix.size(), prefix) != 0) continue;
    try {
      const std::string rest = key.substr(prefix.size());
      const size_t slash = rest.find('/');
      if (slash == std::string::npos || rest.find('/', slash + 1) != std::string::npos || slash + 1 == rest.size()) {
        throw std::invalid_argument("Invalid embedded spec key '" + key + "'; expected otsl/<domain>/<op_type>");
      }
      const std::string domain = normalize_domain(rest.substr(0, slash));
      const std::string op_type = rest.substr(slash + 1);
      if (kStandardDomains.count(domain)) {
        throw std::invalid_argument("Specs of the standard ONNX domain '" +
                                    (domain.empty() ? std::string("ai.onnx") : domain) +
                                    "' cannot be embedded; the bundled specs define its operators");
      }
      if (specs.contains(domain, op_type)) {
        throw std::invalid_argument("Two embedded specs for " + domain + "/" + op_type);
      }
      specs.add(domain, op_type, parse_rules(prop.value()));
    } catch (const std::exception& e) {
      if (warnings) warnings->push_back("Ignoring embedded spec '" + key + "': " + e.what());
    }
  }
  return specs;
}

// --- one node ------------------------------------------------------------------------

void DimNamer::reserve(const onnx::ModelProto& model) {
  std::lock_guard<std::mutex> lock(mutex_);
  collect_dim_params(model.graph(), reserved_);
  for (const auto& function : model.functions()) {
    for (const auto& info : function.value_info()) collect_dim_params(info.type(), reserved_);
  }
}

std::string DimNamer::next() {
  std::lock_guard<std::mutex> lock(mutex_);
  std::string name;
  do {
    name = "unk__otsl" + std::to_string(count_++);
  } while (reserved_.count(name));
  return name;
}

void add_initializer_values(const onnx::GraphProto& graph, onnx::shape_inference::DataValueMap& values) {
  for (const auto& init : graph.initializer()) {
    const auto contents = tensor_values(init);
    if (!contents) continue;
    if (auto proto = value_as_shape_proto(*contents)) values[init.name()] = std::move(*proto);
  }
}

void infer_with_spec(const ShapeSpec& spec, onnx::InferenceContext& ctx, DimNamer* namer) {
  FreshDimNames fresh(namer);
  InferenceView node(ctx);
  const size_t num_outputs = node.num_outputs();
  SpecResults results;
  try {
    results = evaluate(spec, node, /*values_only=*/false);
  } catch (const ConstraintViolation& e) {
    fail_shape_inference(e.what());
  }
  auto write = [&](size_t j, const Type& type) {
    if (j < num_outputs && ctx.hasOutput(j)) write_type(ctx.getOutputType(j), type, fresh);
  };

  if (spec.variadic_output) {
    const std::string& out_name = spec.outputs[0];
    auto shapes = results.shapes.find(out_name);
    auto types = results.types.find(out_name);
    for (size_t j = 0; j < num_outputs; ++j) {
      Value shape;
      if (shapes != results.shapes.end() && j < shapes->second.items().size()) shape = shapes->second.items()[j];
      int64_t et = 0;
      if (types != results.types.end()) {
        if (types->second.is_list()) {
          et = j < types->second.items().size() ? types->second.items()[j].int_value() : 0;
        } else {
          et = types->second.int_value();
        }
      }
      if (!shape.is_none()) {
        write(j, Type::tensor(et, shape.items()));
      } else if (et != 0) {
        write(j, Type::tensor(et));
      }
    }
    return;
  }

  // An output with a shape but without a type result in the spec has the element
  // type of the first input.
  const MaybeType first_input = node.num_inputs() > 0 ? node.present_input_type(0) : std::nullopt;
  const int64_t first_input_type = first_input ? type_elem_type(*first_input) : 0;
  auto type_or_fallback = [&](const std::string& out_name) {
    auto it = results.types.find(out_name);
    if (it != results.types.end()) return it->second.int_value();
    const bool typed = std::any_of(spec.statements.begin(), spec.statements.end(), [&](const Statement& s) {
      return s.kind == Statement::Kind::Result && s.field == "type" && s.name == out_name;
    });
    return typed ? int64_t{0} : first_input_type;
  };

  if (spec.outputs.size() == 1) {
    // One spec output with a list of full types: one per node output.
    auto types = results.onnx_types.find(spec.outputs[0]);
    if (types != results.onnx_types.end() && types->second.is_list()) {
      const List& items = types->second.items();
      for (size_t j = 0; j < items.size(); ++j) write(j, items[j].type_value());
      return;
    }
    // One spec output whose shape is a list of shapes: one per node output.
    auto many = results.shapes.find(spec.outputs[0]);
    if (many != results.shapes.end() && !many->second.items().empty() &&
        std::all_of(many->second.items().begin(), many->second.items().end(),
                    [](const Value& v) { return v.is_list(); })) {
      const int64_t et = type_or_fallback(spec.outputs[0]);
      const List& shapes = many->second.items();
      for (size_t j = 0; j < shapes.size(); ++j) write(j, Type::tensor(et, shapes[j].items()));
      return;
    }
  }

  for (size_t j = 0; j < spec.outputs.size() && j < num_outputs; ++j) {
    const std::string& out_name = spec.outputs[j];
    Type output;
    auto full = results.onnx_types.find(out_name);
    if (full != results.onnx_types.end() && full->second.is_type()) output = full->second.type_value();
    auto shape = results.shapes.find(out_name);
    auto type = results.types.find(out_name);
    if (shape != results.shapes.end()) {
      output = merge_types(output, Type::tensor(type_or_fallback(out_name), shape->second.items()));
    } else if (type != results.types.end() && type->second.int_value() != 0) {
      output = merge_types(output, Type::tensor(type->second.int_value()));
    }
    if (output.kind != Type::Kind::Unset) write(j, output);
  }
}

void propagate_with_spec(const ShapeSpec& spec, onnx::DataPropagationContext& ctx) {
  if (spec.variadic_output) return;
  PropagationView node(ctx);
  SpecResults results;
  try {
    results = evaluate(spec, node, /*values_only=*/true);
  } catch (const ConstraintViolation&) {
    return;  // type inference reports the invalid node
  }
  for (size_t j = 0; j < spec.outputs.size() && j < node.num_outputs(); ++j) {
    if (!node.has_output(j)) continue;
    auto value = results.values.find(spec.outputs[j]);
    if (value == results.values.end()) continue;
    if (auto proto = value_as_shape_proto(value->second.items())) ctx.addOutputData(j, std::move(*proto));
  }
}

// --- schema registry -------------------------------------------------------------------

OtslSchemaRegistry::OtslSchemaRegistry(const SpecLibrary& bundled, SpecLibrary embedded, Fallback fallback,
                                       const onnx::ISchemaRegistry* base)
    : bundled_(bundled), embedded_(std::move(embedded)), fallback_(fallback), base_(base) {}

const onnx::OpSchema* OtslSchemaRegistry::GetSchema(const std::string& key, int maxInclusiveVersion,
                                                    const std::string& domain) const {
  const onnx::OpSchema* base = base_->GetSchema(key, maxInclusiveVersion, domain);
  const std::vector<ShapeSpec>* blocks = embedded_.find(domain, key);
  if (!blocks) blocks = bundled_.find(domain, key);
  const ShapeSpec* spec = blocks ? select_spec(*blocks, maxInclusiveVersion) : nullptr;
  // Without a rule block the node is skipped like in the reference
  // implementation, unless onnx's inference is the fallback; an operator
  // onnx does not know stays unknown.
  if (!spec && (fallback_ == Fallback::kOnnx || !base)) return base;

  std::lock_guard<std::mutex> lock(mutex_);
  auto cache_key = std::make_tuple(normalize_domain(domain), key, maxInclusiveVersion);
  auto cached = cache_.find(cache_key);
  if (cached != cache_.end()) return cached->second.get();

  auto schema = base ? std::make_unique<onnx::OpSchema>(*base) : std::make_unique<onnx::OpSchema>();
  if (!base) schema->SetName(key).SetDomain(domain).SinceVersion(1);
  // The specs alone: no data propagation by onnx's own functions; the value
  // results of the spec take their place.
  schema->PartialDataPropagationFunction(onnx::DataPropagationFunction());
  if (spec && std::any_of(spec->statements.begin(), spec->statements.end(), [](const Statement& stmt) {
        return stmt.kind == Statement::Kind::Result && stmt.field == "value";
      })) {
    schema->PartialDataPropagationFunction(
        [spec](onnx::DataPropagationContext& ctx) { propagate_with_spec(*spec, ctx); });
  }

  if (!spec) {
    schema->TypeAndShapeInferenceFunction([this](onnx::InferenceContext&) { ++stats_.no_block; });
  } else {
    schema->TypeAndShapeInferenceFunction([this, spec](onnx::InferenceContext& ctx) {
      try {
        infer_with_spec(*spec, ctx, &namer_);
        ++stats_.evaluated;
      } catch (const onnx::InferenceError&) {
        ++stats_.invalid;
        throw;
      }
    });
  }
  const onnx::OpSchema* result = schema.get();
  cache_.emplace(cache_key, std::move(schema));
  return result;
}

}  // namespace otsl
