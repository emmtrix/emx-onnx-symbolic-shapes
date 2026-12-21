#include "otsl/types.h"

#include <regex>

#include "otsl/interpreter.h"

namespace otsl {

namespace {

// _MAX_TYPE_NESTING: protobuf reads at most 100 nested messages, two for each
// level of a type plus those of the model around it.
constexpr int kMaxTypeNesting = 16;

// _merge_tensor_shapes
std::optional<List> merge_shapes(const std::optional<List>& left, const std::optional<List>& right) {
  if (!left) return right;
  if (!right) return left;
  if (left->size() != right->size()) return std::nullopt;
  List merged;
  for (size_t k = 0; k < left->size(); ++k) {
    const Value& l = (*left)[k];
    const Value& r = (*right)[k];
    if (py_eq(l, r)) {
      merged.push_back(l);
    } else if (l.is_none() || is_unknown_placeholder(l)) {
      merged.push_back(r);
    } else if (r.is_none() || is_unknown_placeholder(r)) {
      merged.push_back(l);
    } else {
      merged.push_back(Value());
    }
  }
  return merged;
}

Type merge_tensors(const Type& left, const Type& right) {
  const int64_t elem_type = left.elem_type ? left.elem_type : right.elem_type;
  auto shape = merge_shapes(left.shape, right.shape);
  // Without a common rank the left shape stays.
  return Type::tensor(elem_type, shape ? shape : left.shape);
}

// ValueError when a type around `elem` would nest too many types
// (_check_type_nesting).
void check_nesting(const Type& elem) {
  int depth = 1;
  for (const Type* t = &elem; t->elem; t = t->elem.get()) ++depth;
  if (depth > kMaxTypeNesting) value_error("the type nests too deeply");
}

// `type` with `change` applied to its innermost tensor, if it has one; a map
// stays as it is.
template <typename Change>
Type map_tensor(const Type& type, const Change& change) {
  switch (type.kind) {
    case Type::Kind::Tensor: return change(type);
    case Type::Kind::Sequence: return Type::sequence(map_tensor(*type.elem, change));
    case Type::Kind::Optional: return Type::optional(map_tensor(*type.elem, change));
    default: return type;
  }
}

}  // namespace

Type Type::tensor(int64_t elem_type, std::optional<List> shape) {
  Type t;
  t.kind = Kind::Tensor;
  t.elem_type = elem_type;
  t.shape = std::move(shape);
  return t;
}

Type Type::sequence(Type elem) {
  Type t;
  t.kind = Kind::Sequence;
  t.elem = std::make_shared<const Type>(std::move(elem));
  return t;
}

Type Type::optional(Type elem) {
  Type t = sequence(std::move(elem));
  t.kind = Kind::Optional;
  return t;
}

Type Type::map(int64_t key_type, Type value) {
  Type t = sequence(std::move(value));
  t.kind = Kind::Map;
  t.key_type = key_type;
  return t;
}

bool operator==(const Type& a, const Type& b) {
  if (a.kind != b.kind) return false;
  switch (a.kind) {
    case Type::Kind::Unset: return true;
    case Type::Kind::Tensor:
      if (a.elem_type != b.elem_type || a.shape.has_value() != b.shape.has_value()) return false;
      return !a.shape || py_eq(Value::list(*a.shape), Value::list(*b.shape));
    case Type::Kind::Sequence:
    case Type::Kind::Optional: return *a.elem == *b.elem;
    case Type::Kind::Map: return a.key_type == b.key_type && *a.elem == *b.elem;
    case Type::Kind::Other: return a.other == b.other;
  }
  return false;
}

std::optional<List> type_shape(const Type& type) {
  if (type.is_optional()) return type_shape(*type.elem);
  return type.shape;
}

int64_t type_elem_type(const Type& type) {
  if (type.is_optional()) return type_elem_type(*type.elem);
  return type.elem_type;
}

bool is_unknown_placeholder(const Value& v) {
  // unk__N as the reference implementation and onnx name them, unk__otslN as
  // the onnx adapter names fresh dimensions (DimNamer).
  static const std::regex unk("unk__(otsl)?\\d+");
  return is_name(v) && (FreshNames::is_fresh_name(v) || std::regex_match(v.str_value(), unk));
}

Type merge_types(const Type& left, const Type& right) {
  if (left.kind == Type::Kind::Unset) return right;
  if (right.kind == Type::Kind::Unset) return left;
  if (left.is_tensor() && right.is_tensor()) return merge_tensors(left, right);
  if (left.is_sequence() && right.is_sequence() && left.elem->is_tensor() && right.elem->is_tensor()) {
    return Type::sequence(merge_tensors(*left.elem, *right.elem));
  }
  return left;
}

Type strip_shapes(const Type& type) {
  return map_tensor(type, [](const Type& t) { return Type::tensor(t.elem_type); });
}

Type union_types(const Type& left, const Type& right) {
  if (left.kind == Type::Kind::Unset) return strip_shapes(right);
  if (right.kind == Type::Kind::Unset) return strip_shapes(left);
  if (left.kind != right.kind) return merge_types(left, right);
  switch (left.kind) {
    case Type::Kind::Tensor: {
      int64_t elem_type = 0;
      if (left.elem_type == right.elem_type || !right.elem_type) {
        elem_type = left.elem_type;
      } else if (!left.elem_type) {
        elem_type = right.elem_type;
      }
      if (!left.shape || !right.shape || left.shape->size() != right.shape->size()) return Type::tensor(elem_type);
      List dims;
      for (size_t k = 0; k < left.shape->size(); ++k) {
        dims.push_back(py_eq((*left.shape)[k], (*right.shape)[k]) ? (*left.shape)[k] : Value());
      }
      return Type::tensor(elem_type, std::move(dims));
    }
    case Type::Kind::Sequence: return Type::sequence(union_types(*left.elem, *right.elem));
    case Type::Kind::Optional: return Type::optional(union_types(*left.elem, *right.elem));
    default: return merge_types(left, right);
  }
}

Type wrap_sequence(Type elem) {
  check_nesting(elem);
  return Type::sequence(std::move(elem));
}

Type wrap_optional(Type elem) {
  check_nesting(elem);
  return Type::optional(std::move(elem));
}

Type unwrap_optional_type(const Type& type) {
  return type.is_optional() ? *type.elem : type;
}

MaybeType drop_dims(const MaybeType& type, const std::vector<int64_t>& axes) {
  if (!type || !type->is_tensor() || !type->shape) return type;
  const int64_t rank = static_cast<int64_t>(type->shape->size());
  std::set<int64_t> drop;
  for (int64_t axis : axes) {
    const int64_t k = axis < 0 ? axis + rank : axis;
    if (k < 0 || k >= rank) {
      value_error("axis " + std::to_string(axis) + " out of range for rank " + std::to_string(rank));
    }
    drop.insert(k);
  }
  List kept;
  for (int64_t k = 0; k < rank; ++k) {
    if (!drop.count(k)) kept.push_back((*type->shape)[static_cast<size_t>(k)]);
  }
  return Type::tensor(type->elem_type, std::move(kept));
}

void insert_dim(Type& type, int64_t axis, const Value& dim) {
  if (!type.is_tensor() || !type.shape) return;
  const int64_t rank = static_cast<int64_t>(type.shape->size());
  const int64_t k = axis < 0 ? axis + rank + 1 : axis;
  if (k < 0 || k > rank) value_error("scan output axis " + std::to_string(axis) + " out of range");
  type.shape->insert(type.shape->begin() + k, dim);
}

void collect_dim_names(const Type& type, std::set<std::string>& names) {
  if (type.is_map()) return;
  if (type.elem) return collect_dim_names(*type.elem, names);
  if (!type.shape) return;
  for (const auto& d : *type.shape) {
    if (is_name(d)) names.insert(d.str_value());
  }
}

Type forget_dim_names(const Type& type, const std::set<std::string>& keep) {
  return map_tensor(type, [&keep](const Type& t) {
    if (!t.shape) return t;
    List dims;
    for (const auto& d : *t.shape) dims.push_back(is_name(d) && !keep.count(d.str_value()) ? Value() : d);
    return Type::tensor(t.elem_type, std::move(dims));
  });
}

Type sequence_elem_type(const Type& seq) {
  std::set<std::string> names, keep;
  collect_dim_names(*seq.elem, names);
  for (const auto& name : names) {
    if (!is_unknown_placeholder(Value::str(name))) keep.insert(name);
  }
  return forget_dim_names(*seq.elem, keep);
}

}  // namespace otsl
