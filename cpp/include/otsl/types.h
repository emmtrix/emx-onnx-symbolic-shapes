// Full ONNX types as OTSL values (`full_type`, `onnx_type` results) and the
// operations on them; a port of the TypeProto helpers in
// otsl/numerical_engine.py. The core does not know onnx: the adapter
// converts between Type and onnx::TypeProto.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "otsl/value.h"

namespace otsl {

// The counterpart of an onnx::TypeProto. Immutable element types are shared
// between copies.
struct Type {
  enum class Kind {
    Unset,     // a TypeProto without a value: nothing is known
    Tensor,    // elem_type and, when known, shape
    Sequence,  // elem
    Optional,  // elem
    Map,       // key_type and, in elem, the value type
    Other,     // sparse tensor or opaque: only passed through
  };

  Kind kind = Kind::Unset;
  int64_t elem_type = 0;
  // Dimensions: an int, a name or None.
  std::optional<List> shape;
  std::shared_ptr<const Type> elem;
  int64_t key_type = 0;  // of a map
  // The serialized TypeProto of an Other type; equal types have equal bytes.
  std::string other;

  bool is_tensor() const { return kind == Kind::Tensor; }
  bool is_sequence() const { return kind == Kind::Sequence; }
  bool is_optional() const { return kind == Kind::Optional; }
  bool is_map() const { return kind == Kind::Map; }

  static Type tensor(int64_t elem_type, std::optional<List> shape = std::nullopt);
  static Type sequence(Type elem);
  static Type optional(Type elem);
  static Type map(int64_t key_type, Type value);
};

// A type that may be unknown altogether (None in the reference implementation).
using MaybeType = std::optional<Type>;

bool operator==(const Type& a, const Type& b);
inline bool operator!=(const Type& a, const Type& b) { return !(a == b); }

// The shape and element type of a tensor, seen through optionals
// (_get_shape_from_type, _get_elem_type).
std::optional<List> type_shape(const Type& type);
int64_t type_elem_type(const Type& type);

// Whether `v` is a dimension name that stands for nothing but an unknown
// dimension: one `?` issued.
bool is_unknown_placeholder(const Value& v);

// Combine two descriptions of the same value; a known dimension takes the
// place of an unknown one (_merge_type_protos).
Type merge_types(const Type& left, const Type& right);
// The type of a value that has either type: what differs becomes unknown
// (_union_type_protos).
Type union_types(const Type& left, const Type& right);
// `type` without any tensor shape (_strip_shapes).
Type strip_shapes(const Type& type);
// A sequence or an optional of `elem`; ValueError beyond 16 nested sequence,
// optional and map types (_wrap_sequence, _builtin_wrap_optional_type).
Type wrap_sequence(Type elem);
Type wrap_optional(Type elem);
// The type every element of sequence type `seq` has: a generated dimension
// name, in which the elements may differ, is unknown (_sequence_elem_type).
Type sequence_elem_type(const Type& seq);
// `type` without one optional layer, if it has one.
Type unwrap_optional_type(const Type& type);
// `type` without the dimensions at `axes`; ValueError for an axis out of
// range (_drop_dims).
MaybeType drop_dims(const MaybeType& type, const std::vector<int64_t>& axes);
// Insert `dim` at `axis` of a tensor type with a known rank (_insert_dim).
void insert_dim(Type& type, int64_t axis, const Value& dim);
// Dimension names that occur in `type`, and `type` without the names not in
// `keep` (_dim_names, _forget_dim_names).
void collect_dim_names(const Type& type, std::set<std::string>& names);
Type forget_dim_names(const Type& type, const std::set<std::string>& keep);

}  // namespace otsl
