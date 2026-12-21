// Built-in functions whose result depends only on their arguments; a port of
// the _builtin_* functions in otsl/numerical_engine.py (RFC section 9).
#include "otsl/builtins.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <tuple>

#include "otsl/interpreter.h"
#include "otsl/types.h"

namespace otsl {

namespace {

constexpr int64_t kInt64Max = std::numeric_limits<int64_t>::max();
// Most elements a propagated tensor value may have (as for initializers).
constexpr int64_t kMaxValueElements = 64;

Value I(int64_t v) {
  return Value::integer(v);
}

void expect_args(const List& args, size_t n, const char* name) {
  if (args.size() != n) {
    value_error(std::string(name) + ": expected " + std::to_string(n) + " arguments, got " +
                std::to_string(args.size()));
  }
}

int64_t as_index(const Value& v) {
  if (v.is_int() || v.is_bool()) return v.int_value();
  type_error("slice indices must be integers or None, not " + type_name(v));
}

// Python slice list[start:stop] (step 1).
List slice(const List& list, std::optional<int64_t> start, std::optional<int64_t> stop) {
  const int64_t n = static_cast<int64_t>(list.size());
  auto clamp = [n](int64_t k) {
    if (k < 0) k += n;
    return std::min(std::max<int64_t>(k, 0), n);
  };
  const int64_t b = start ? clamp(*start) : 0;
  const int64_t e = stop ? clamp(*stop) : n;
  if (e <= b) return {};
  return List(list.begin() + b, list.begin() + e);
}

// list[index] = value with Python's negative indexing.
void set_item(List& list, const Value& index, const Value& value) {
  if (!(index.is_int() || index.is_bool())) type_error("list indices must be integers or slices, not " + type_name(index));
  const int64_t n = static_cast<int64_t>(list.size());
  int64_t k = index.int_value() < 0 ? index.int_value() + n : index.int_value();
  if (k < 0 || k >= n) index_error("list assignment index out of range");
  list[static_cast<size_t>(k)] = value;
}

// list.insert(index, value).
void insert(List& list, const Value& index, const Value& value) {
  if (!(index.is_int() || index.is_bool())) type_error("'" + type_name(index) + "' object cannot be interpreted as an integer");
  const int64_t n = static_cast<int64_t>(list.size());
  int64_t k = index.int_value();
  if (k < 0) k = std::max<int64_t>(k + n, 0);
  k = std::min(k, n);
  list.insert(list.begin() + k, value);
}

bool contains(const List& list, const Value& v) {
  for (const auto& item : list) {
    if (py_eq(item, v)) return true;
  }
  return false;
}

bool lt0(const Value& v) {
  return py_lt(v, I(0));
}

// a + rank if a < 0 else a
Value normalized(const Value& a, int64_t rank) {
  return lt0(a) ? py_add(a, I(rank)) : a;
}

// The element at `i` if `i < len(list)`, else `fallback`.
Value at_or(const List& list, size_t i, const Value& fallback) {
  return i < list.size() ? list[i] : fallback;
}

List repeat_value(const Value& v, int64_t count) {
  return count > 0 ? List(static_cast<size_t>(count), v) : List();
}

int64_t ceil_div_int(int64_t a, int64_t b) {
  return -py_floordiv(I(-a), I(b)).int_value();
}

// --- shapes ------------------------------------------------------------------

Value b_shape(const List& args) {
  expect_args(args, 1, "shape");
  return Value::list(to_shape(args[0]));
}

Value b_dim(const List& args) {
  expect_args(args, 2, "dim");
  List shape = to_shape(args[0]);
  int64_t idx = py_int(args[1]);
  const int64_t rank = static_cast<int64_t>(shape.size());
  if (idx < 0) idx += rank;
  if (idx < 0 || idx >= rank) {
    value_error("dim index " + std::to_string(idx) + " out of bounds for rank " + std::to_string(rank));
  }
  return shape[static_cast<size_t>(idx)];
}

Value b_rank(const List& args) {
  expect_args(args, 1, "rank");
  return I(static_cast<int64_t>(to_shape(args[0]).size()));
}

Value b_prefix(const List& args) {
  expect_args(args, 2, "prefix");
  List shape = to_shape(args[0]);
  if (lt0(args[1])) {
    const int64_t end = static_cast<int64_t>(shape.size()) + as_index(args[1]);
    return Value::list(slice(shape, std::nullopt, std::max<int64_t>(end, 0)));
  }
  return Value::list(slice(shape, std::nullopt, as_index(args[1])));
}

Value b_suffix(const List& args) {
  expect_args(args, 2, "suffix");
  return Value::list(slice(to_shape(args[0]), as_index(args[1]), std::nullopt));
}

}  // namespace

List broadcast_two(const List& s1_in, const List& s2_in) {
  const size_t r = std::max(s1_in.size(), s2_in.size());
  List s1(r - s1_in.size(), I(1));
  s1.insert(s1.end(), s1_in.begin(), s1_in.end());
  List s2(r - s2_in.size(), I(1));
  s2.insert(s2.end(), s2_in.begin(), s2_in.end());
  List result;
  for (size_t k = 0; k < r; ++k) {
    const Value& a = s1[k];
    const Value& b = s2[k];
    const bool a_known = is_known(a);
    const bool b_known = is_known(b);
    if (a_known && !b_known) {
      result.push_back(py_eq(a, I(1)) ? b : a);
    } else if (b_known && !a_known) {
      result.push_back(py_eq(b, I(1)) ? a : b);
    } else if (!a_known) {
      result.push_back(py_eq(a, b) ? a : Value());
    } else if (py_eq(a, b)) {
      result.push_back(a);
    } else if (py_eq(a, I(1))) {
      result.push_back(b);
    } else if (py_eq(b, I(1))) {
      result.push_back(a);
    } else {
      value_error("Broadcast incompatible: " + a.repr() + " vs " + b.repr());
    }
  }
  return result;
}

namespace {

Value b_broadcast(const List& args) {
  expect_args(args, 2, "broadcast");
  return Value::list(broadcast_two(to_shape(args[0]), to_shape(args[1])));
}

Value b_broadcast_all(const List& args) {
  expect_args(args, 1, "broadcast_all");
  List shapes = py_list(args[0]);
  if (shapes.empty()) value_error("broadcast_all needs at least one shape");
  List result = to_shape(shapes[0]);
  for (size_t k = 1; k < shapes.size(); ++k) result = broadcast_two(result, to_shape(shapes[k]));
  return Value::list(result);
}

Value b_concat(const List& args) {
  expect_args(args, 2, "concat");
  List out = to_shape(args[0]);
  List tail = to_shape(args[1]);
  out.insert(out.end(), tail.begin(), tail.end());
  return Value::list(out);
}

int64_t normalize_axis(const Value& axis_v, const Value& rank_v) {
  const int64_t axis = py_int(axis_v);
  const int64_t rank = py_int(rank_v);
  if (rank == 0) value_error("normalize_axis requires rank > 0");
  if (0 <= axis && axis < rank) return axis;
  if (-rank <= axis && axis < 0) return axis + rank;
  value_error("axis " + std::to_string(axis) + " out of range for rank " + std::to_string(rank));
}

Value b_normalize_axis(const List& args) {
  expect_args(args, 2, "normalize_axis");
  return I(normalize_axis(args[0], args[1]));
}

Value b_concat_shape(const List& args) {
  expect_args(args, 2, "concat_shape");
  const Value& inputs = args[0];
  if (!truth(inputs)) value_error("concat_shape requires at least one input");
  List all = py_list(inputs);
  List first = to_shape(all[0]);
  const size_t r = first.size();
  const int64_t axis = normalize_axis(args[1], I(static_cast<int64_t>(r)));
  std::vector<List> shapes = {first};
  for (size_t k = 1; k < all.size(); ++k) shapes.push_back(to_shape(all[k]));
  for (size_t k = 1; k < shapes.size(); ++k) {
    if (shapes[k].size() != r) {
      value_error("concat_shape rank mismatch: expected rank " + std::to_string(r) + ", got " +
                  std::to_string(shapes[k].size()));
    }
  }
  List result;
  for (size_t j = 0; j < r; ++j) {
    if (static_cast<int64_t>(j) == axis) {
      Value total = I(0);
      for (const auto& s : shapes) total = dim_add(total, s[j]);
      result.push_back(total);
    } else {
      Value ref = first[j];
      for (size_t k = 1; k < shapes.size(); ++k) {
        const Value& current = shapes[k][j];
        if (is_known(current)) {
          if (!is_known(ref)) {
            ref = current;
          } else if (!py_eq(ref, current)) {
            value_error("concat_shape mismatch at axis " + std::to_string(j) + ": " + ref.repr() + " vs " +
                        current.repr());
          }
        } else if (ref.is_none() ||
                   (is_unknown_placeholder(ref) && !current.is_none() && !is_unknown_placeholder(current))) {
          ref = current;
        }
      }
      result.push_back(ref);
    }
  }
  return Value::list(result);
}

Value b_permute(const List& args) {
  expect_args(args, 2, "permute");
  Value shape = Value::list(to_shape(args[0]));
  List result;
  for (const auto& i : py_list(args[1])) result.push_back(py_getitem(shape, i));
  return Value::list(result);
}

Value b_reverse_perm(const List& args) {
  expect_args(args, 1, "reverse_perm");
  const int64_t rank = as_index(args[0]);
  List result;
  for (int64_t k = rank - 1; k >= 0; --k) result.push_back(I(k));
  return Value::list(result);
}

Value b_ones(const List& args) {
  expect_args(args, 1, "ones");
  return py_mul(Value::list({I(1)}), args[0]);
}

Value b_iota(const List& args) {
  expect_args(args, 1, "iota");
  const int64_t n = py_int(args[0]);
  List result;
  for (int64_t k = 0; k < n; ++k) result.push_back(I(k));
  return Value::list(result);
}

Value b_repeat(const List& args) {
  expect_args(args, 2, "repeat");
  return Value::list(repeat_value(args[0], py_int(args[1])));
}

Value b_length(const List& args) {
  expect_args(args, 1, "length");
  return I(static_cast<int64_t>(py_len(args[0])));
}

Value b_overlay(const List& args) {
  expect_args(args, 3, "overlay");
  List base = to_shape(args[1]);
  List values = py_list(args[0]);
  List axes = py_list(args[2]);
  if (values.empty()) return Value::list(base);
  if (axes.empty()) return Value::list(to_shape(Value::list(values)));
  for (size_t k = 0; k < axes.size() && k < values.size(); ++k) {
    int64_t ax = py_int(axes[k]);
    if (ax < 0) ax += static_cast<int64_t>(base.size());
    set_item(base, I(ax), values[k]);
  }
  return Value::list(base);
}

Value b_floordiv(const List& args) {
  expect_args(args, 2, "floordiv");
  if (is_const(args[1], 0)) return Value();
  return dim_floordiv(args[0], args[1]);
}

Value b_shape_value(const List& args) {
  if (args.empty()) index_error("list index out of range");
  return Value::list(py_list(args[0]));
}

Value b_resolve_reshape(const List& args) {
  if (args.size() < 2) value_error("resolve_reshape needs an input shape and a target");
  List input_shape = to_shape(args[0]);
  List target = py_list(args[1]);
  Value allowzero = args.size() > 2 ? args[2] : I(0);
  if (!(py_eq(allowzero, I(0)) || py_eq(allowzero, I(1)))) value_error("allowzero must be 0 or 1");
  const bool az = truth(allowzero);
  List result;
  std::optional<size_t> neg_idx;
  for (size_t i = 0; i < target.size(); ++i) {
    const Value& t = target[i];
    if (py_eq(t, I(-1))) {
      if (neg_idx) value_error("reshape target may contain at most one -1");
      neg_idx = i;
      result.push_back(t);
    } else if (py_eq(t, I(0)) && !az && i < input_shape.size()) {
      result.push_back(input_shape[i]);
    } else if (py_eq(t, I(0)) && !az) {
      value_error("reshape target copies an input dimension that does not exist");
    } else if (is_known(t) && t.int_value() < -1) {
      value_error("reshape target dimensions must be >= -1");
    } else {
      result.push_back(t);
    }
  }
  const Value total = dim_prod(input_shape);
  if (neg_idx) {
    result[*neg_idx] = Value();
    List others;
    for (size_t i = 0; i < result.size(); ++i) {
      if (i != *neg_idx) others.push_back(result[i]);
    }
    const Value other = dim_prod(others);
    if (is_known(total) && is_known(other)) {
      if (other.int_value() > 0) {
        if (py_mod(total, other).int_value() != 0) value_error("reshape total element count is inconsistent");
        result[*neg_idx] = py_floordiv(total, other);
      }
    } else if (!total.is_none() && !other.is_none() && !is_const(other, 0)) {
      result[*neg_idx] = dim_floordiv(total, other);
    }
  } else {
    const Value output_total = dim_prod(result);
    if (is_known(total) && is_known(output_total) && !py_eq(output_total, total)) {
      value_error("reshape total element count is inconsistent");
    }
  }
  return Value::list(result);
}

Value b_squeeze_shape(const List& args) {
  expect_args(args, 2, "squeeze_shape");
  List shape = to_shape(args[0]);
  List axes = py_list(args[1]);
  const int64_t rank = static_cast<int64_t>(shape.size());
  List result;
  if (axes.empty()) {
    for (const auto& d : shape) {
      if (!is_known(d)) value_error("squeeze without axes needs fully known dimensions");
    }
    for (const auto& d : shape) {
      if (!py_eq(d, I(1))) result.push_back(d);
    }
    return Value::list(result);
  }
  List normalised;
  for (const auto& a : axes) normalised.push_back(normalized(a, rank));
  for (int64_t i = 0; i < rank; ++i) {
    if (!contains(normalised, I(i))) result.push_back(shape[static_cast<size_t>(i)]);
  }
  return Value::list(result);
}

Value b_unsqueeze_shape(const List& args) {
  expect_args(args, 2, "unsqueeze_shape");
  List result = to_shape(args[0]);
  List axes = py_list(args[1]);
  const int64_t out_rank = static_cast<int64_t>(result.size() + axes.size());
  List normalised;
  for (const auto& a : axes) normalised.push_back(normalized(a, out_rank));
  std::stable_sort(normalised.begin(), normalised.end(), [](const Value& x, const Value& y) { return py_lt(x, y); });
  for (const auto& ax : normalised) insert(result, ax, I(1));
  return Value::list(result);
}

Value b_prod(const List& args) {
  if (args.empty()) index_error("list index out of range");
  return dim_prod(to_shape(args[0]));
}

Value b_sum(const List& args) {
  if (args.empty()) index_error("list index out of range");
  Value result = Value::integer(0);
  for (const auto& d : to_shape(args[0])) result = dim_add(result, d);
  return result;
}

Value b_subshape(const List& args) {
  if (args.size() != 4) expect_args(args, 3, "subshape");
  const int64_t step = args.size() == 4 ? py_int(args[3]) : 1;
  if (step < 1) value_error("subshape takes one positive step");
  List dims = to_shape(args[0]);
  const int64_t rank = static_cast<int64_t>(dims.size());
  int64_t start = args[1].is_none() ? 0 : py_int(args[1]);
  int64_t end = args[2].is_none() ? rank : py_int(args[2]);
  if (start < 0) start = std::max<int64_t>(start + rank, 0);
  if (end < 0) end = std::max<int64_t>(end + rank, 0);
  start = std::min(std::max<int64_t>(start, 0), rank);
  end = std::min(std::max<int64_t>(end, 0), rank);
  if (end < start) end = start;
  List result;
  for (int64_t k = start; k < end; k += std::min(step, end - k)) result.push_back(dims[static_cast<size_t>(k)]);
  return Value::list(std::move(result));
}

Value b_unknown_nonnegative(const List&) {
  return Value();
}

Value b_dim_known(const List& args) {
  if (args.empty()) index_error("list index out of range");
  return Value::boolean(is_known(args[0]));
}

Value b_reduce_shape(const List& args) {
  expect_args(args, 3, "reduce_shape");
  List shape = to_shape(args[0]);
  const Value& axes_v = args[1];
  const bool keepdims = truth(args[2]);
  const int64_t rank = static_cast<int64_t>(shape.size());
  if (truth(axes_v)) {
    bool all_known = true;
    for (const auto& a : py_list(axes_v)) all_known = all_known && is_known(a);
    if (!all_known) {
      if (!keepdims) value_error("reduce_shape needs known axes without keepdims");
      List result;
      for (const auto& d : shape) result.push_back(is_const(d, 1) ? I(1) : Value());
      return Value::list(result);
    }
  }
  List normalised;
  if (!truth(axes_v)) {
    for (int64_t i = 0; i < rank; ++i) normalised.push_back(I(i));
  } else {
    for (const auto& a : py_list(axes_v)) normalised.push_back(normalized(a, rank));
  }
  List result;
  for (int64_t i = 0; i < rank; ++i) {
    if (contains(normalised, I(i))) {
      if (keepdims) result.push_back(I(1));
    } else {
      result.push_back(shape[static_cast<size_t>(i)]);
    }
  }
  return Value::list(result);
}

Value b_tile_shape(const List& args) {
  expect_args(args, 2, "tile_shape");
  List shape = to_shape(args[0]);
  List repeats = py_list(args[1]);
  while (shape.size() < repeats.size()) shape.insert(shape.begin(), I(1));
  while (repeats.size() < shape.size()) repeats.insert(repeats.begin(), I(1));
  List result;
  for (size_t k = 0; k < shape.size(); ++k) result.push_back(dim_mul(shape[k], repeats[k]));
  return Value::list(result);
}

Value b_slice_shape(const List& args) {
  expect_args(args, 5, "slice_shape");
  List shape = to_shape(args[0]);
  const Value& starts = args[1];
  const Value& ends = args[2];
  List axes = py_list(args[3]);
  const Value& steps = args[4];
  const int64_t rank = static_cast<int64_t>(shape.size());
  List result = shape;
  for (const auto& a : axes) {
    if (!is_known(a)) return Value::list(List(shape.size(), Value()));
  }
  const size_t n_steps = py_len(steps);
  for (size_t i = 0; i < axes.size(); ++i) {
    Value ax = axes[i];
    if (lt0(ax)) ax = py_add(ax, I(rank));
    const Value s_v = py_getitem(starts, I(static_cast<int64_t>(i)));
    const Value e_v = py_getitem(ends, I(static_cast<int64_t>(i)));
    const Value st_v = i < n_steps ? py_getitem(steps, I(static_cast<int64_t>(i))) : I(1);
    const Value dim_size = py_getitem(Value::list(shape), ax);
    if (!(is_known(dim_size) && is_known(s_v) && is_known(e_v) && is_known(st_v))) {
      const bool whole_axis = py_eq(s_v, I(0)) && py_eq(st_v, I(1)) && !dim_size.is_none() &&
                              (py_eq(e_v, dim_size) || (is_known(e_v) && e_v.int_value() >= kInt64Max));
      set_item(result, ax, whole_axis ? dim_size : Value());
      continue;
    }
    int64_t s = s_v.int_value();
    int64_t e = e_v.int_value();
    const int64_t st = st_v.int_value();
    const int64_t d = dim_size.int_value();
    if (st > 0) {
      s = s < 0 ? std::max<int64_t>(s + d, 0) : std::min(s, d);
      e = e < 0 ? std::max<int64_t>(e + d, 0) : std::min(e, d);
      set_item(result, ax, I(std::max<int64_t>(0, ceil_div_int(e - s, st))));
    } else if (st < 0) {
      s = s < 0 ? std::max<int64_t>(s + d, -1) : std::min(s, d - 1);
      e = e < 0 ? std::max<int64_t>(e + d, -1) : std::min(e, d - 1);
      set_item(result, ax, s > e ? I(std::max<int64_t>(0, ceil_div_int(s - e, -st))) : I(0));
    } else {
      set_item(result, ax, Value());
    }
  }
  return Value::list(result);
}

Value b_pad_shape(const List& args) {
  if (args.size() < 2) value_error("pad_shape needs a shape and pads");
  List shape = to_shape(args[0]);
  List pads = py_list(args[1]);
  const int64_t rank = static_cast<int64_t>(shape.size());
  if (args.size() > 2 && truth(args[2])) {
    List axes = py_list(args[2]);
    for (const auto& a : axes) {
      if (!is_known(a)) return Value::list(List(shape.size(), Value()));
    }
    const size_t n = axes.size();
    List result = shape;
    for (size_t j = 0; j < n; ++j) {
      int64_t ax = axes[j].int_value();
      if (ax < 0) ax += rank;
      if (0 <= ax && ax < rank) {
        const Value& d = shape[static_cast<size_t>(ax)];
        const Value begin = at_or(pads, j, I(0));
        const Value end = at_or(pads, j + n, I(0));
        result[static_cast<size_t>(ax)] = dim_add(dim_add(d, begin), end);
      }
    }
    return Value::list(result);
  }
  List result;
  for (int64_t i = 0; i < rank; ++i) {
    const Value begin = at_or(pads, static_cast<size_t>(i), I(0));
    const Value end = at_or(pads, static_cast<size_t>(i + rank), I(0));
    result.push_back(dim_add(dim_add(shape[static_cast<size_t>(i)], begin), end));
  }
  return Value::list(result);
}

Value b_split_shape(const List& args) {
  expect_args(args, 3, "split_shape");
  List result = to_shape(args[0]);
  if (truth(args[2])) set_item(result, args[1], py_getitem(args[2], I(0)));
  return Value::list(result);
}

Value b_split_shapes(const List& args) {
  expect_args(args, 4, "split_shapes");
  List shape = to_shape(args[0]);
  int64_t axis = py_int(args[1]);
  const int64_t rank = static_cast<int64_t>(shape.size());
  if (axis < 0) axis += rank;
  List sizes = truth(args[2]) ? py_list(args[2]) : List();
  if (sizes.empty()) {
    const int64_t count = py_int(args[3]);
    if (count <= 0) return Value::list();
    const Value dim = item_at(shape, axis);
    if (!is_known(dim)) {
      sizes = List(static_cast<size_t>(count), Value());
    } else {
      const int64_t base = py_floordiv(dim, I(count)).int_value();
      const int64_t remainder = py_mod(dim, I(count)).int_value();
      for (int64_t i = 0; i < count; ++i) sizes.push_back(I(base + (i < remainder ? 1 : 0)));
    }
  }
  List outputs;
  for (const auto& size : sizes) {
    List out = shape;
    set_item(out, I(axis), size);
    outputs.push_back(Value::list(out));
  }
  return Value::list(outputs);
}

// --- sliding windows -----------------------------------------------------------

Value effective_kernel(const Value& k, const Value& dilation) {
  return dim_add(dim_mul(dim_sub(k, I(1)), dilation), I(1));
}

bool is_str(const Value& v, const char* s) {
  return v.is_str() && v.str_value() == s;
}

Value window_output_dim(const Value& d, const Value& k, const Value& stride, const Value& dilation,
                        const Value& pad_begin, const Value& pad_end, const Value& auto_pad, bool ceil_mode) {
  const Value effective_k = effective_kernel(k, dilation);
  Value out;
  if (is_str(auto_pad, "SAME_UPPER") || is_str(auto_pad, "SAME_LOWER")) {
    out = dim_ceildiv(d, stride);
  } else if (is_str(auto_pad, "VALID")) {
    out = dim_ceildiv(dim_add(dim_sub(d, effective_k), I(1)), stride);
  } else {
    const Value span = dim_sub(dim_add(dim_add(d, pad_begin), pad_end), effective_k);
    if (ceil_mode) {
      out = dim_add(dim_ceildiv(span, stride), I(1));
      const Value last_start = dim_mul(dim_sub(out, I(1)), stride);
      const int starts_in_padding = dim_decide(">=", last_start, dim_add(d, pad_begin));
      if (starts_in_padding < 0) return Value();
      if (starts_in_padding) out = dim_sub(out, I(1));
    } else {
      out = dim_add(dim_floordiv(span, stride), I(1));
    }
  }
  if (is_known(out)) return I(std::max<int64_t>(out.int_value(), 0));
  return out;
}

struct WindowParams {
  List kernel, strides, pads, dilations;
};

// Defaults of the window attributes for `spatial` spatial axes.
void window_defaults(WindowParams& p, int64_t spatial) {
  const size_t n = static_cast<size_t>(std::max<int64_t>(spatial, 0));
  if (p.strides.empty()) p.strides = List(n, I(1));
  if (p.pads.empty()) p.pads = List(2 * n, I(0));
  if (p.dilations.empty()) p.dilations = List(n, I(1));
}

List as_list_or_empty(const Value& v) {
  return truth(v) ? py_list(v) : List();
}

Value b_pool_shape(const List& args) {
  expect_args(args, 7, "pool_shape");
  List input = to_shape(args[0]);
  const int64_t spatial = static_cast<int64_t>(input.size()) - 2;
  WindowParams p{py_list(args[1]), as_list_or_empty(args[2]), as_list_or_empty(args[3]), as_list_or_empty(args[4])};
  window_defaults(p, spatial);
  List result = {item_at(input, 0), item_at(input, 1)};
  for (int64_t i = 0; i < spatial; ++i) {
    const size_t k = static_cast<size_t>(i);
    result.push_back(window_output_dim(input[k + 2], at_or(p.kernel, k, I(1)), at_or(p.strides, k, I(1)),
                                       at_or(p.dilations, k, I(1)), at_or(p.pads, k, I(0)),
                                       at_or(p.pads, k + static_cast<size_t>(spatial), I(0)), args[6],
                                       truth(args[5])));
  }
  return Value::list(result);
}

Value b_global_pool_shape(const List& args) {
  expect_args(args, 1, "global_pool_shape");
  List input = to_shape(args[0]);
  const int64_t spatial = static_cast<int64_t>(input.size()) - 2;
  List result = slice(input, std::nullopt, 2);
  List ones = repeat_value(I(1), spatial);
  result.insert(result.end(), ones.begin(), ones.end());
  return Value::list(result);
}

Value b_conv_shape(const List& args) {
  expect_args(args, 8, "conv_shape");
  List x = to_shape(args[0]);
  List w = to_shape(args[1]);
  const int64_t spatial = static_cast<int64_t>(x.size()) - 2;
  WindowParams p{as_list_or_empty(args[2]), as_list_or_empty(args[3]), as_list_or_empty(args[4]),
                 as_list_or_empty(args[5])};
  if (p.kernel.empty()) p.kernel = slice(w, 2, std::nullopt);
  window_defaults(p, spatial);
  List result = {item_at(x, 0), item_at(w, 0)};
  for (int64_t i = 0; i < spatial; ++i) {
    const size_t k = static_cast<size_t>(i);
    result.push_back(window_output_dim(x[k + 2], at_or(p.kernel, k, I(1)), at_or(p.strides, k, I(1)),
                                       at_or(p.dilations, k, I(1)), at_or(p.pads, k, I(0)),
                                       at_or(p.pads, k + static_cast<size_t>(spatial), I(0)), args[7], false));
  }
  return Value::list(result);
}

Value b_convtranspose_shape(const List& args) {
  expect_args(args, 10, "convtranspose_shape");
  List x = to_shape(args[0]);
  List w = to_shape(args[1]);
  const int64_t spatial = static_cast<int64_t>(x.size()) - 2;
  WindowParams p{as_list_or_empty(args[2]), as_list_or_empty(args[3]), as_list_or_empty(args[4]),
                 as_list_or_empty(args[5])};
  if (p.kernel.empty()) p.kernel = slice(w, 2, std::nullopt);
  window_defaults(p, spatial);
  List output_padding = as_list_or_empty(args[8]);
  if (output_padding.empty()) output_padding = repeat_value(I(0), spatial);
  const Value& group = args[6];
  const Value& auto_pad = args[7];
  List result = {item_at(x, 0), dim_mul(item_at(w, 1), group)};
  if (truth(args[9])) {
    for (int64_t i = 0; i < spatial; ++i) result.push_back(py_getitem(args[9], I(i)));
    return Value::list(result);
  }
  for (int64_t i = 0; i < spatial; ++i) {
    const size_t k = static_cast<size_t>(i);
    const Value& d = x[k + 2];
    const Value kk = at_or(p.kernel, k, I(1));
    const Value s = at_or(p.strides, k, I(1));
    const Value dil = at_or(p.dilations, k, I(1));
    const Value pad_begin = at_or(p.pads, k, I(0));
    const Value pad_end = at_or(p.pads, k + static_cast<size_t>(spatial), I(0));
    const Value opad = at_or(output_padding, k, I(0));
    const Value effective_k = effective_kernel(kk, dil);
    Value out;
    if (is_str(auto_pad, "SAME_UPPER") || is_str(auto_pad, "SAME_LOWER")) {
      out = dim_mul(d, s);
    } else if (is_str(auto_pad, "VALID")) {
      const Value overhang = dim_sub(effective_k, s);
      out = is_known(overhang) ? dim_add(dim_mul(d, s), I(std::max<int64_t>(overhang.int_value(), 0))) : Value();
    } else {
      out = dim_add(dim_mul(dim_sub(d, I(1)), s), effective_k);
      out = dim_add(dim_sub(dim_sub(out, pad_begin), pad_end), opad);
    }
    result.push_back(is_known(out) ? I(std::max<int64_t>(out.int_value(), 0)) : out);
  }
  return Value::list(result);
}

Value b_depthtospace_shape(const List& args) {
  expect_args(args, 2, "depthtospace_shape");
  List shape = to_shape(args[0]);
  if (shape.size() < 4) return Value::list(shape);
  const Value& bs = args[1];
  List result = {shape[0], dim_floordiv(shape[1], py_mul(bs, bs))};
  for (size_t k = 2; k < shape.size(); ++k) result.push_back(dim_mul(shape[k], bs));
  return Value::list(result);
}

Value b_spacetodepth_shape(const List& args) {
  expect_args(args, 2, "spacetodepth_shape");
  List shape = to_shape(args[0]);
  if (shape.size() < 4) return Value::list(shape);
  const Value& bs = args[1];
  List result = {shape[0], dim_mul(shape[1], py_mul(bs, bs))};
  for (size_t k = 2; k < shape.size(); ++k) result.push_back(dim_floordiv(shape[k], bs));
  return Value::list(result);
}

Value b_topk_shape(const List& args) {
  expect_args(args, 3, "topk_shape");
  List result = to_shape(args[0]);
  Value axis = args[1];
  if (lt0(axis)) axis = py_add(axis, I(static_cast<int64_t>(result.size())));
  Value k = args[2];
  if (k.is_list()) k = k.items().empty() ? Value() : k.items()[0];
  set_item(result, axis, k);
  return Value::list(result);
}

Value b_onehot_shape(const List& args) {
  expect_args(args, 3, "onehot_shape");
  List result = to_shape(args[0]);
  Value depth = args[1];
  if (depth.is_list()) depth = depth.items().empty() ? Value() : depth.items()[0];
  if (depth.is_float() && std::floor(depth.float_value()) == depth.float_value() && std::isfinite(depth.float_value())) {
    depth = I(static_cast<int64_t>(depth.float_value()));
  }
  Value axis = args[2];
  if (lt0(axis)) axis = py_add(axis, I(static_cast<int64_t>(result.size() + 1)));
  insert(result, axis, depth);
  return Value::list(result);
}

Value b_gathernd_shape(const List& args) {
  expect_args(args, 3, "gathernd_shape");
  List data = to_shape(args[0]);
  List indices = to_shape(args[1]);
  const Value last = indices.empty() ? I(0) : indices.back();
  if (last.is_none()) return Value::list({Value()});
  const Value& batch_dims = args[2];
  List result = truth(batch_dims) ? slice(indices, std::nullopt, as_index(batch_dims)) : List();
  List middle = slice(indices, as_index(batch_dims), -1);
  result.insert(result.end(), middle.begin(), middle.end());
  List tail = slice(data, as_index(py_add(batch_dims, last)), std::nullopt);
  result.insert(result.end(), tail.begin(), tail.end());
  return Value::list(result);
}

Value b_nll_loss_shape(const List& args) {
  expect_args(args, 3, "nll_loss_shape");
  to_shape(args[0]);
  if (is_str(args[2], "mean") || is_str(args[2], "sum")) return Value::list();
  return Value::list(to_shape(args[1]));
}

Value b_resize_shape(const List& args) {
  if (args.size() < 3) value_error("resize_shape needs an input shape, scales and sizes");
  List input = to_shape(args[0]);
  const Value& scales = args[1];
  const Value& sizes_v = args[2];
  const Value policy = args.size() > 3 ? args[3] : Value::str("stretch");
  List axes = args.size() > 4 ? py_list(args[4]) : List();
  if (sizes_v.is_list() && !sizes_v.items().empty()) {
    List sizes = sizes_v.items();
    if (is_str(policy, "stretch")) return Value::list(sizes);
    if (!(is_str(policy, "not_larger") || is_str(policy, "not_smaller"))) {
      value_error("unknown keep_aspect_ratio_policy " + policy.repr());
    }
    const int64_t rank = static_cast<int64_t>(input.size());
    std::set<int64_t> resized_set;
    for (const auto& a : axes) {
      const int64_t v = py_int(a);
      resized_set.insert(v < 0 ? v + rank : v);
    }
    std::vector<int64_t> resized(resized_set.begin(), resized_set.end());
    if (resized.empty()) {
      for (int64_t i = 0; i < rank; ++i) resized.push_back(i);
    }
    bool known = true;
    for (int64_t i : resized) {
      const Value& d = item_at(input, i);
      known = known && is_known(d) && d.int_value() > 0 && is_known(item_at(sizes, i));
      if (!known) break;
    }
    auto in_resized = [&](int64_t i) { return std::find(resized.begin(), resized.end(), i) != resized.end(); };
    List result;
    if (!known) {
      for (size_t i = 0; i < sizes.size(); ++i) result.push_back(in_resized(static_cast<int64_t>(i)) ? Value() : sizes[i]);
      return Value::list(result);
    }
    std::vector<double> ratios;
    for (int64_t i : resized) {
      ratios.push_back(static_cast<double>(item_at(sizes, i).int_value()) /
                       static_cast<double>(item_at(input, i).int_value()));
    }
    const double scale = is_str(policy, "not_larger") ? *std::min_element(ratios.begin(), ratios.end())
                                                      : *std::max_element(ratios.begin(), ratios.end());
    for (size_t i = 0; i < sizes.size(); ++i) {
      if (in_resized(static_cast<int64_t>(i))) {
        result.push_back(I(static_cast<int64_t>(scale * static_cast<double>(input[i].int_value()) + 0.5)));
      } else {
        result.push_back(sizes[i]);
      }
    }
    return Value::list(result);
  }
  if (scales.is_list() && !scales.items().empty()) {
    const List& sc = scales.items();
    List result;
    for (size_t i = 0; i < input.size(); ++i) {
      const Value& d = input[i];
      const Value s = at_or(sc, i, Value());
      if (is_known(d) && !s.is_none()) {
        result.push_back(I(static_cast<int64_t>(std::floor(py_float(py_mul(d, s))))));
      } else if (s.is_number() && !py_lt(s, I(0)) && std::floor(py_float(s)) == py_float(s)) {
        result.push_back(dim_mul(d, I(py_int(s))));
      } else {
        result.push_back(Value());
      }
    }
    return Value::list(result);
  }
  return Value::list(input);
}

Value b_maxunpool_shape(const List& args) {
  expect_args(args, 4, "maxunpool_shape");
  List x = to_shape(args[0]);
  const int64_t spatial = static_cast<int64_t>(x.size()) - 2;
  List kernel = py_list(args[1]);
  if (spatial < 1 || static_cast<int64_t>(kernel.size()) != spatial) {
    value_error("maxunpool kernel_shape must match the spatial rank");
  }
  List strides = py_list(args[2]);
  if (strides.empty()) strides = repeat_value(I(1), spatial);
  List pads = py_list(args[3]);
  if (pads.empty()) pads = repeat_value(I(0), 2 * spatial);
  List result = slice(x, std::nullopt, 2);
  for (int64_t i = 0; i < spatial; ++i) {
    const size_t k = static_cast<size_t>(i);
    const Value span = dim_add(dim_mul(dim_sub(x[k + 2], I(1)), item_at(strides, i)), kernel[k]);
    result.push_back(dim_sub(dim_sub(span, item_at(pads, i)), item_at(pads, i + spatial)));
  }
  return Value::list(result);
}

Value b_roialign_shape(const List& args) {
  expect_args(args, 4, "roialign_shape");
  List x = to_shape(args[0]);
  List rois = to_shape(args[1]);
  return Value::list({rois.empty() ? Value() : rois[0], x.size() > 1 ? x[1] : Value(), args[2], args[3]});
}

Value b_gridsample_shape(const List& args) {
  expect_args(args, 2, "gridsample_shape");
  List x = to_shape(args[0]);
  List grid = to_shape(args[1]);
  List result = {item_at(x, 0), item_at(x, 1)};
  List middle = slice(grid, 1, -1);
  result.insert(result.end(), middle.begin(), middle.end());
  return Value::list(result);
}

Value b_einsum_shape(const List& args) {
  expect_args(args, 2, "einsum_shape");
  List xs = py_list(args[0]);
  if (!args[1].is_str()) type_error("einsum equation must be a string");
  std::string equation;
  for (char c : args[1].str_value()) {
    if (c != ' ') equation += c;
  }
  const size_t arrow = equation.find("->");
  const bool explicit_out = arrow != std::string::npos;
  const std::string lhs = explicit_out ? equation.substr(0, arrow) : equation;
  const std::string rhs = explicit_out ? equation.substr(arrow + 2) : "";
  std::vector<std::string> terms;
  size_t start = 0;
  while (true) {
    size_t comma = lhs.find(',', start);
    terms.push_back(lhs.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  if (terms.size() != xs.size()) value_error("einsum equation and input count differ");
  auto labels = [](const std::string& term) {
    const size_t first = term.find("...");
    if (first != std::string::npos && term.find("...", first + 1) != std::string::npos) {
      value_error("einsum term has more than one ellipsis");
    }
    if (first == std::string::npos) return std::make_pair(term, std::string());
    return std::make_pair(term.substr(0, first), term.substr(first + 3));
  };
  std::map<char, Value> dim_map;
  std::vector<char> order;
  std::map<char, int> counts;
  std::optional<List> ellipsis;
  for (size_t t = 0; t < terms.size(); ++t) {
    List shape = to_shape(xs[t]);
    auto [head, tail] = labels(terms[t]);
    const bool has_ellipsis = terms[t].find("...") != std::string::npos;
    const int64_t n_ell = static_cast<int64_t>(shape.size()) - static_cast<int64_t>(head.size() + tail.size());
    if (n_ell < 0 || (n_ell > 0 && !has_ellipsis)) value_error("einsum term does not match input rank");
    List ell_dims(shape.begin() + static_cast<int64_t>(head.size()),
                  shape.begin() + static_cast<int64_t>(head.size()) + n_ell);
    if (has_ellipsis) ellipsis = ellipsis ? broadcast_two(*ellipsis, ell_dims) : ell_dims;
    const std::string all_labels = head + tail;
    List label_dims(shape.begin(), shape.begin() + static_cast<int64_t>(head.size()));
    label_dims.insert(label_dims.end(), shape.begin() + static_cast<int64_t>(head.size()) + n_ell, shape.end());
    for (size_t k = 0; k < all_labels.size() && k < label_dims.size(); ++k) {
      const char label = all_labels[k];
      const Value& d = label_dims[k];
      counts[label] += 1;
      auto it = dim_map.find(label);
      if (it == dim_map.end()) {
        dim_map[label] = d;
        order.push_back(label);
        continue;
      }
      const Value prev = it->second;
      if (is_known(prev) && is_known(d)) {
        const bool has_one = prev.int_value() == 1 || d.int_value() == 1;
        if (prev.int_value() != d.int_value() && !has_one) {
          value_error(std::string("einsum label '") + label + "' has sizes " + prev.repr() + " and " + d.repr());
        }
        it->second = has_one ? I(std::max(prev.int_value(), d.int_value())) : prev;
      } else if (py_eq(prev, I(1)) || (!is_known(prev) && is_known(d) && d.int_value() != 1)) {
        it->second = d;
      }
    }
  }
  std::string head, tail;
  if (explicit_out) {
    std::tie(head, tail) = labels(rhs);
    if (rhs.find("...") == std::string::npos && ellipsis && !ellipsis->empty()) {
      value_error("einsum output drops ellipsis dimensions");
    }
  } else {
    for (const auto& [c, n] : counts) {
      if (n == 1) tail += c;
    }
  }
  for (char c : head + tail) {
    if (!dim_map.count(c)) value_error(std::string("einsum output label '") + c + "' not in inputs");
  }
  List result;
  for (char c : head) result.push_back(dim_map[c]);
  if ((!explicit_out || rhs.find("...") != std::string::npos) && ellipsis) {
    result.insert(result.end(), ellipsis->begin(), ellipsis->end());
  }
  for (char c : tail) result.push_back(dim_map[c]);
  return Value::list(result);
}

Value b_affinegrid_shape(const List& args) {
  expect_args(args, 2, "affinegrid_shape");
  List theta = to_shape(args[0]);
  List size = py_list(args[1]);
  Value n = !theta.empty() ? theta[0] : (!size.empty() ? size[0] : Value());
  List spatial = slice(size, 2, std::nullopt);
  List result = {n};
  result.insert(result.end(), spatial.begin(), spatial.end());
  result.push_back(I(static_cast<int64_t>(spatial.size())));
  return Value::list(result);
}

Value b_dft_shape(const List& args) {
  expect_args(args, 5, "dft_shape");
  List result = to_shape(args[0]);
  const int64_t rank = static_cast<int64_t>(result.size());
  const bool onesided = truth(args[2]);
  const bool inverse = truth(args[3]);
  if (rank < 2) value_error("DFT input needs a signal and a component dimension");
  if (!is_known(args[1])) {
    List out(static_cast<size_t>(rank - 1), Value());
    out.push_back(inverse && onesided ? Value() : I(2));
    return Value::list(out);
  }
  int64_t axis = args[1].int_value();
  if (axis < 0) axis += rank;
  if (!(0 <= axis && axis < rank - 1)) {
    value_error("DFT axis " + std::to_string(axis) + " out of range for rank " + std::to_string(rank));
  }
  const Value signal = result[static_cast<size_t>(axis)];
  const bool irfft = onesided && inverse;
  Value length;
  if (is_known(args[4]) && args[4].int_value() < 0) {
    length = irfft ? dim_mul(dim_sub(signal, I(1)), I(2)) : signal;
  } else {
    length = args[4];
  }
  if (onesided && !inverse) length = dim_add(dim_floordiv(length, I(2)), I(1));
  result[static_cast<size_t>(axis)] = length;
  result.back() = I(irfft ? 1 : 2);
  return Value::list(result);
}

Value b_col2im_shape(const List& args) {
  expect_args(args, 3, "col2im_shape");
  List data = to_shape(args[0]);
  List image = py_list(args[1]);
  Value block_prod = I(1);
  for (const auto& b : py_list(args[2])) block_prod = dim_mul(block_prod, b);
  const Value n = data.empty() ? Value() : data[0];
  const Value c = dim_floordiv(data.size() > 1 ? data[1] : Value(), block_prod);
  List result = {n, c};
  result.insert(result.end(), image.begin(), image.end());
  return Value::list(result);
}

Value b_range_output_shape(const List& args) {
  expect_args(args, 3, "range_output_shape");
  auto scalar = [](const Value& v) { return v.is_list() && v.items().size() == 1; };
  if (scalar(args[0]) && scalar(args[1]) && scalar(args[2])) {
    const Value& start = args[0].items()[0];
    const Value& limit = args[1].items()[0];
    const Value& delta = args[2].items()[0];
    if (!(start.is_number() && limit.is_number() && delta.is_number())) {
      if (is_name(limit) && py_eq(start, I(0)) && py_eq(delta, I(1))) return Value::list({limit});
      return Value::list({Value()});
    }
    if (!py_eq(delta, I(0))) {
      const double q = py_float(py_sub(limit, start)) / py_float(delta);
      return Value::list({I(std::max<int64_t>(0, static_cast<int64_t>(std::ceil(q))))});
    }
  }
  return Value::list({Value()});
}

// The element of `values` for which `op` holds against every other one (_extreme).
Value extreme(const char* op, const List& values) {
  if (values.empty()) value_error("maximum or minimum of an empty list");
  Value result = values[0];
  for (size_t k = 1; k < values.size(); ++k) {
    if (dim_decide(op, values[k], result) == 1) {
      result = values[k];
    } else if (dim_decide(op, result, values[k]) != 1) {
      return Value();
    }
  }
  return result;
}

Value b_maximum(const List& args) {
  expect_args(args, 1, "maximum");
  return extreme(">=", py_list(args[0]));
}

Value b_minimum(const List& args) {
  expect_args(args, 1, "minimum");
  return extreme("<=", py_list(args[0]));
}

// --- tensor values ---------------------------------------------------------------

// An element of an element-wise value operation that cannot be decided.
struct UnknownElement {};

// The element count of a shape of known dimensions, or -1 when a dimension
// is negative or the count exceeds the propagation limit.
int64_t bounded_count(const List& shape) {
  int64_t count = 1;
  for (const auto& d : shape) {
    const int64_t n = d.int_value();
    if (n < 0) return -1;
    if (n == 0) return 0;
    if (count > kMaxValueElements || n > kMaxValueElements) {
      count = kMaxValueElements + 1;
    } else {
      count *= n;
    }
  }
  return count > kMaxValueElements ? -1 : count;
}

bool is_dim_arithmetic(const std::string& op) { return op == "add" || op == "sub" || op == "mul"; }

Value value_op(const std::string& op, const List& operands, bool has_dim_names) {
  const Value& a = operands[0];
  if (op == "max" || op == "min") {
    Value result = a;
    for (size_t k = 1; k < operands.size(); ++k) {
      if (op == "max" ? py_lt(result, operands[k]) : py_lt(operands[k], result)) result = operands[k];
    }
    return result;
  }
  if (has_dim_names && is_dim_arithmetic(op)) {
    const Value& b = operands[1];
    if (op == "add") return dim_add(a, b);
    if (op == "sub") return dim_sub(a, b);
    return dim_mul(a, b);
  }
  if (has_dim_names) {
    if (op == "equal") {
      const Value& b = operands[1];
      if (is_name(a) || is_name(b)) {
        if (py_eq(a, b)) return Value::boolean(true);
        const Value& other = is_name(a) ? b : a;
        if (other.is_number() && py_lt(other, I(0))) return Value::boolean(false);
        throw UnknownElement();
      }
      return Value::boolean(py_eq(a, b));
    }
    // where
    if (is_name(a)) throw UnknownElement();
    return truth(a) ? operands[1] : operands[2];
  }
  if (op == "neg") return py_neg(a);
  if (op == "abs") {
    if (a.is_float()) return Value::real(std::fabs(a.float_value()));
    if (a.is_int() || a.is_bool()) return a.int_value() < 0 ? py_neg(a) : I(a.int_value());
    type_error("bad operand type for abs()");
  }
  if (op == "not") return Value::boolean(!truth(a));
  const Value& b = operands[1];
  if (op == "and") return Value::boolean(truth(a) && truth(b));
  if (op == "or") return Value::boolean(truth(a) || truth(b));
  if (op == "xor") return Value::boolean(truth(a) != truth(b));
  if (op == "equal") return Value::boolean(py_eq(a, b));
  if (op == "less") return Value::boolean(py_lt(a, b));
  if (op == "less_or_equal") return Value::boolean(py_compare("<=", a, b));
  if (op == "greater") return Value::boolean(py_lt(b, a));
  if (op == "greater_or_equal") return Value::boolean(py_compare(">=", a, b));
  if (op == "mod") return py_mod(a, b);
  if (op == "add") return py_add(a, b);
  if (op == "sub") return py_sub(a, b);
  if (op == "mul") return py_mul(a, b);
  if (op == "div") {
    if ((a.is_int() || a.is_bool()) && (b.is_int() || b.is_bool())) {
      const int64_t x = a.int_value();
      const int64_t y = b.int_value();
      if (y == 0) throw EvalError("ZeroDivisionError", "integer division by zero");
      if (x == INT64_MIN && y == -1) throw EvalError("OverflowError", "integer division overflows");
      const int64_t q = std::llabs(x) / std::llabs(y);
      return I(((x < 0) == (y < 0)) ? q : -q);
    }
    return py_truediv(a, b);
  }
  if (op == "fmod") {
    if (a.is_float() || b.is_float()) {
      const double y = py_float(b);
      if (y == 0.0) throw EvalError("ZeroDivisionError", "float modulo");
      return Value::real(std::fmod(py_float(a), y));
    }
    const int64_t x = py_int(a);
    const int64_t y = py_int(b);
    if (y == 0) throw EvalError("ZeroDivisionError", "integer division or modulo by zero");
    const int64_t q = std::llabs(x) / std::llabs(y);
    return I(x - (((x < 0) == (y < 0)) ? q : -q) * y);
  }
  // where
  return truth(a) ? operands[1] : operands[2];
}

Value b_elementwise_values(const List& args) {
  expect_args(args, 3, "elementwise_values");
  static const std::set<std::string> ops = {"neg", "abs", "not", "and", "or", "xor", "equal", "less",
                                            "less_or_equal", "greater", "greater_or_equal", "mod", "fmod",
                                            "where", "add", "sub", "mul", "div", "max", "min"};
  const Value& op_v = args[0];
  if (!op_v.is_str() || !ops.count(op_v.str_value())) {
    value_error("unknown elementwise value operation " + op_v.repr());
  }
  const std::string op = op_v.str_value();
  List values = py_list(args[1]);
  List shapes_v = py_list(args[2]);
  if (values.size() != shapes_v.size()) value_error("elementwise_values needs one shape per value");
  try {
    for (const auto& v : values) {
      if (v.is_none()) return Value();
    }
    std::vector<List> shapes;
    for (const auto& s : shapes_v) shapes.push_back(to_shape(s));
    for (const auto& s : shapes) {
      for (const auto& d : s) {
        if (!is_known(d)) return Value();
      }
    }
    std::vector<List> flats;
    const bool dim_arithmetic = is_dim_arithmetic(op);
    bool has_dims = false;
    for (const auto& v : values) {
      flats.push_back(py_list(v));
      for (const auto& e : flats.back()) has_dims = has_dims || is_name(e) || (dim_arithmetic && e.is_none());
    }
    if (has_dims && op != "equal" && op != "where" && !dim_arithmetic) return Value();
    for (const auto& flat : flats) {
      for (const auto& e : flat) {
        if (has_dims && dim_arithmetic) {
          // Dimensions are integers: no float elements.
          if (!(e.is_none() || is_name(e) || e.is_int() || e.is_bool())) return Value();
        } else if (!(e.is_number() || is_name(e))) {
          return Value();
        }
      }
    }
    for (size_t k = 0; k < flats.size(); ++k) {
      if (bounded_count(shapes[k]) != static_cast<int64_t>(flats[k].size())) return Value();
    }
    List out_shape;
    for (const auto& s : shapes) out_shape = broadcast_two(out_shape, s);
    const int64_t out_count = bounded_count(out_shape);
    if (out_count < 0 || out_count > kMaxValueElements) return Value();
    // Index of the source element of every output element, per operand.
    const size_t rank = out_shape.size();
    List result;
    std::vector<int64_t> index(rank, 0);
    for (int64_t k = 0; k < out_count; ++k) {
      List operands;
      for (size_t o = 0; o < flats.size(); ++o) {
        const List& s = shapes[o];
        const size_t offset = rank - s.size();
        int64_t src = 0;
        for (size_t j = 0; j < s.size(); ++j) {
          const int64_t extent = s[j].int_value();
          src = src * extent + (extent == 1 ? 0 : index[offset + j]);
        }
        operands.push_back(flats[o][static_cast<size_t>(src)]);
      }
      result.push_back(value_op(op, operands, has_dims));
      for (size_t j = rank; j-- > 0;) {
        if (++index[j] < out_shape[j].int_value()) break;
        index[j] = 0;
      }
    }
    return Value::list(result);
  } catch (const UnknownElement&) {
    return Value();
  } catch (const EvalError& e) {
    if (e.kind == "IndexError" || e.kind == "KeyError" || e.kind == "NameError") throw;
    return Value();
  }
}

Value b_range_values(const List& args) {
  expect_args(args, 3, "range_values");
  List scalars;
  for (const auto& v : args) {
    if (v.is_none() || py_len(v) != 1 || !py_getitem(v, I(0)).is_number()) return Value();
    scalars.push_back(py_getitem(v, I(0)));
  }
  const Value& start = scalars[0];
  const Value& limit = scalars[1];
  const Value& delta = scalars[2];
  if (py_eq(delta, I(0))) return Value();
  const double q = py_float(py_sub(limit, start)) / py_float(delta);
  const int64_t count = std::max<int64_t>(0, static_cast<int64_t>(std::ceil(q)));
  if (count > kMaxValueElements) return Value();
  List result;
  for (int64_t i = 0; i < count; ++i) result.push_back(py_add(start, py_mul(I(i), delta)));
  return Value::list(result);
}

// A fully known static shape, else none.
std::optional<std::vector<int64_t>> known_layout(const Value& shape) {
  if (shape.is_none()) return std::nullopt;
  std::vector<int64_t> dims;
  for (const auto& d : to_shape(shape)) {
    if (!is_known(d)) return std::nullopt;
    dims.push_back(d.int_value());
  }
  return dims;
}

int64_t product(const std::vector<int64_t>& dims, size_t begin, size_t end) {
  int64_t p = 1;
  for (size_t k = begin; k < end && k < dims.size(); ++k) p *= dims[k];
  return p;
}

bool value_matches(const Value& value, const std::vector<int64_t>& dims) {
  return value.is_list() && static_cast<int64_t>(value.items().size()) == product(dims, 0, dims.size());
}

// An index element as an integer (not a bool), else none.
std::optional<int64_t> element_index(const Value& v) {
  if (!v.is_int()) return std::nullopt;
  return v.int_value();
}

Value b_cast_values(const List& args) {
  expect_args(args, 2, "cast_values");
  const Value& value = args[0];
  if (value.is_none()) return Value();
  static const std::map<int64_t, std::pair<int64_t, int64_t>> int_ranges = {
      {2, {0, 255}},
      {3, {-128, 127}},
      {4, {0, 65535}},
      {5, {-32768, 32767}},
      {6, {INT32_MIN, INT32_MAX}},
      {7, {INT64_MIN, INT64_MAX}},
      {12, {0, UINT32_MAX}},
      {13, {0, INT64_MAX}},  // larger uint64 values are not representable here
  };
  if (!(args[1].is_int() || args[1].is_bool())) return Value();
  const int64_t to = args[1].int_value();
  auto range = int_ranges.find(to);
  const bool to_float = to == 1 || to == 11;
  List result;
  for (const auto& e : py_list(value)) {
    if (e.is_none() || is_name(e)) {
      if (range != int_ranges.end() || to_float) {
        result.push_back(e);
        continue;
      }
      if (to == 9) {
        result.push_back(Value());
        continue;
      }
      return Value();
    }
    if (!e.is_number()) return Value();
    if (range != int_ranges.end()) {
      int64_t converted;
      if (e.is_float()) {
        const double f = e.float_value();
        if (!std::isfinite(f) || f >= 9223372036854775808.0 || f < -9223372036854775808.0) return Value();
        converted = static_cast<int64_t>(f);  // truncates toward zero
      } else {
        converted = e.int_value();
      }
      if (converted < range->second.first || converted > range->second.second) return Value();
      result.push_back(I(converted));
    } else if (to_float) {
      result.push_back(Value::real(py_float(e)));
    } else if (to == 9) {
      result.push_back(Value::boolean(truth(e)));
    } else {
      return Value();
    }
  }
  return Value::list(result);
}

Value b_fill_values(const List& args) {
  expect_args(args, 2, "fill_values");
  auto dims = known_layout(args[0]);
  if (!dims) return Value();
  List shape;
  for (int64_t d : *dims) shape.push_back(I(d));
  const int64_t count = bounded_count(shape);
  if (count < 0) return Value();
  return Value::list(List(static_cast<size_t>(count), args[1]));
}

Value b_gather_values(const List& args) {
  expect_args(args, 4, "gather_values");
  const Value& value = args[0];
  auto dims = known_layout(args[1]);
  if (!dims || !value_matches(value, *dims) || args[2].is_none() || !args[2].is_list()) return Value();
  auto axis = element_index(args[3]);
  const int64_t rank = static_cast<int64_t>(dims->size());
  if (!axis || !(-rank <= *axis && *axis < rank)) return Value();
  const size_t ax = static_cast<size_t>(*axis < 0 ? *axis + rank : *axis);
  const int64_t size = (*dims)[ax];
  std::vector<int64_t> positions;
  for (const auto& raw : args[2].items()) {
    auto index = element_index(raw);
    if (!index || !(-size <= *index && *index < size)) return Value();
    positions.push_back(*index < 0 ? *index + size : *index);
  }
  const int64_t outer = product(*dims, 0, ax);
  const int64_t inner = product(*dims, ax + 1, dims->size());
  if (outer * static_cast<int64_t>(positions.size()) * inner > kMaxValueElements) return Value();
  const List& flat = value.items();
  List result;
  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t index : positions) {
      const int64_t start = (o * size + index) * inner;
      for (int64_t k = 0; k < inner; ++k) result.push_back(flat[static_cast<size_t>(start + k)]);
    }
  }
  return Value::list(result);
}

Value b_slice_values(const List& args) {
  expect_args(args, 6, "slice_values");
  const Value& value = args[0];
  auto dims = known_layout(args[1]);
  if (!dims || !value_matches(value, *dims)) return Value();
  std::vector<std::vector<int64_t>> params;
  for (size_t k = 2; k < 6; ++k) {
    if (!args[k].is_list()) return Value();
    std::vector<int64_t> ints;
    for (const auto& e : args[k].items()) {
      auto i = element_index(e);
      if (!i) return Value();
      ints.push_back(*i);
    }
    params.push_back(ints);
  }
  const auto& starts = params[0];
  const auto& ends = params[1];
  const auto& axes = params[2];
  const auto& steps = params[3];
  if (!(starts.size() == ends.size() && ends.size() == axes.size() && axes.size() == steps.size())) return Value();
  const int64_t rank = static_cast<int64_t>(dims->size());
  std::vector<std::vector<int64_t>> picks(dims->size());
  for (size_t k = 0; k < dims->size(); ++k) {
    for (int64_t i = 0; i < (*dims)[k]; ++i) picks[k].push_back(i);
  }
  std::set<int64_t> seen;
  for (size_t k = 0; k < axes.size(); ++k) {
    int64_t axis = axes[k];
    const int64_t step = steps[k];
    if (!(-rank <= axis && axis < rank) || step == 0) return Value();
    if (axis < 0) axis += rank;
    if (!seen.insert(axis).second) return Value();
    const int64_t size = (*dims)[static_cast<size_t>(axis)];
    int64_t start = starts[k];
    int64_t end = ends[k];
    if (start < 0) start += size;
    if (end < 0) end += size;
    if (step > 0) {
      start = std::min(std::max<int64_t>(start, 0), size);
      end = std::min(std::max<int64_t>(end, 0), size);
    } else {
      start = std::min(std::max<int64_t>(start, 0), size - 1);
      end = std::min(std::max<int64_t>(end, -1), size - 1);
    }
    std::vector<int64_t> pick;
    for (int64_t i = start; step > 0 ? i < end : i > end; i += step) {
      pick.push_back(i);
      if (static_cast<int64_t>(pick.size()) > kMaxValueElements) return Value();
    }
    picks[static_cast<size_t>(axis)] = pick;
  }
  int64_t count = 1;
  for (const auto& p : picks) {
    count *= static_cast<int64_t>(p.size());
    if (count > kMaxValueElements) return Value();
  }
  std::vector<int64_t> strides(dims->size());
  for (size_t k = 0; k < dims->size(); ++k) strides[k] = product(*dims, k + 1, dims->size());
  const List& flat = value.items();
  List result;
  if (count == 0) return Value::list(result);
  std::vector<size_t> position(picks.size(), 0);
  for (int64_t n = 0; n < count; ++n) {
    int64_t offset = 0;
    for (size_t k = 0; k < picks.size(); ++k) offset += picks[k][position[k]] * strides[k];
    result.push_back(flat[static_cast<size_t>(offset)]);
    for (size_t k = picks.size(); k-- > 0;) {
      if (++position[k] < picks[k].size()) break;
      position[k] = 0;
    }
  }
  return Value::list(result);
}

Value b_concat_values(const List& args) {
  expect_args(args, 3, "concat_values");
  if (!args[0].is_list() || !args[1].is_list()) return Value();
  const List& values = args[0].items();
  const List& shapes = args[1].items();
  if (values.size() != shapes.size() || values.empty()) return Value();
  std::vector<std::vector<int64_t>> layouts;
  for (const auto& s : shapes) {
    auto dims = known_layout(s);
    if (!dims) return Value();
    layouts.push_back(*dims);
  }
  const int64_t rank = static_cast<int64_t>(layouts[0].size());
  int64_t total = 0;
  for (size_t k = 0; k < values.size(); ++k) {
    if (static_cast<int64_t>(layouts[k].size()) != rank || !value_matches(values[k], layouts[k])) return Value();
    total += static_cast<int64_t>(values[k].items().size());
  }
  auto axis = element_index(args[2]);
  if (!axis || !(-rank <= *axis && *axis < rank)) return Value();
  const size_t ax = static_cast<size_t>(*axis < 0 ? *axis + rank : *axis);
  for (const auto& layout : layouts) {
    for (size_t k = 0; k < layout.size(); ++k) {
      if (k != ax && layout[k] != layouts[0][k]) return Value();
    }
  }
  if (total > kMaxValueElements) return Value();
  const int64_t outer = product(layouts[0], 0, ax);
  List result;
  for (int64_t o = 0; o < outer; ++o) {
    for (size_t k = 0; k < values.size(); ++k) {
      const int64_t chunk = product(layouts[k], ax, layouts[k].size());
      const List& flat = values[k].items();
      for (int64_t i = 0; i < chunk; ++i) result.push_back(flat[static_cast<size_t>(o * chunk + i)]);
    }
  }
  return Value::list(result);
}

// --- full ONNX types ------------------------------------------------------------

Value b_sequence_type(const List& args) {
  expect_args(args, 2, "sequence_type");
  List shape = to_shape(args[0]);
  return Value::type(Type::sequence(Type::tensor(py_int(args[1]), std::move(shape))));
}

Value b_tensor_type(const List& args) {
  expect_args(args, 1, "tensor_type");
  return Value::type(Type::tensor(py_int(args[0])));
}

Value b_wrap_sequence_type(const List& args) {
  expect_args(args, 1, "wrap_sequence_type");
  if (!args[0].is_type()) return Value();
  return Value::type(wrap_sequence(args[0].type_value()));
}

Value b_wrap_optional_type(const List& args) {
  expect_args(args, 1, "wrap_optional_type");
  if (!args[0].is_type()) return Value();
  return Value::type(wrap_optional(args[0].type_value()));
}

Value b_map_type(const List& args) {
  expect_args(args, 2, "map_type");
  const int64_t key_type = py_int(args[0]);
  return Value::type(Type::map(key_type, Type::tensor(py_int(args[1]), List())));
}

Value b_unwrap_sequence_type(const List& args) {
  expect_args(args, 1, "unwrap_sequence_type");
  if (!args[0].is_type() || !args[0].type_value().is_sequence()) return Value();
  return Value::type(sequence_elem_type(args[0].type_value()));
}

Value b_union_type(const List& args) {
  if (args.size() == 1) {
    std::optional<Type> result;
    for (const Value& member : py_list(args[0])) {
      const Type type = member.is_none() ? Type() : member.type_value();
      result = result ? union_types(*result, type) : type;
    }
    return result ? Value::type(std::move(*result)) : Value();
  }
  expect_args(args, 2, "union_type");
  if (!args[0].is_type() || !args[1].is_type()) return Value();
  return Value::type(union_types(args[0].type_value(), args[1].type_value()));
}

}  // namespace

const std::map<std::string, Builtin>& builtins() {
  static const std::map<std::string, Builtin> table = {
      {"shape", b_shape},
      {"dim", b_dim},
      {"rank", b_rank},
      {"prefix", b_prefix},
      {"suffix", b_suffix},
      {"broadcast", b_broadcast},
      {"broadcast_all", b_broadcast_all},
      {"concat", b_concat},
      {"concat_shape", b_concat_shape},
      {"permute", b_permute},
      {"normalize_axis", b_normalize_axis},
      {"reverse_perm", b_reverse_perm},
      {"ones", b_ones},
      {"iota", b_iota},
      {"repeat", b_repeat},
      {"length", b_length},
      {"overlay", b_overlay},
      {"floordiv", b_floordiv},
      {"shape_value", b_shape_value},
      {"elementwise_values", b_elementwise_values},
      {"cast_values", b_cast_values},
      {"fill_values", b_fill_values},
      {"gather_values", b_gather_values},
      {"slice_values", b_slice_values},
      {"concat_values", b_concat_values},
      {"range_values", b_range_values},
      {"resolve_reshape", b_resolve_reshape},
      {"squeeze_shape", b_squeeze_shape},
      {"unsqueeze_shape", b_unsqueeze_shape},
      {"prod", b_prod},
      {"sum", b_sum},
      {"subshape", b_subshape},
      {"unknown_nonnegative", b_unknown_nonnegative},
      {"dim_known", b_dim_known},
      {"reduce_shape", b_reduce_shape},
      {"tile_shape", b_tile_shape},
      {"slice_shape", b_slice_shape},
      {"pad_shape", b_pad_shape},
      {"split_shape", b_split_shape},
      {"split_shapes", b_split_shapes},
      {"pool_shape", b_pool_shape},
      {"global_pool_shape", b_global_pool_shape},
      {"conv_shape", b_conv_shape},
      {"convtranspose_shape", b_convtranspose_shape},
      {"depthtospace_shape", b_depthtospace_shape},
      {"spacetodepth_shape", b_spacetodepth_shape},
      {"topk_shape", b_topk_shape},
      {"onehot_shape", b_onehot_shape},
      {"gathernd_shape", b_gathernd_shape},
      {"nll_loss_shape", b_nll_loss_shape},
      {"resize_shape", b_resize_shape},
      {"maxunpool_shape", b_maxunpool_shape},
      {"roialign_shape", b_roialign_shape},
      {"gridsample_shape", b_gridsample_shape},
      {"einsum_shape", b_einsum_shape},
      {"affinegrid_shape", b_affinegrid_shape},
      {"dft_shape", b_dft_shape},
      {"col2im_shape", b_col2im_shape},
      {"range_output_shape", b_range_output_shape},
      {"maximum", b_maximum},
      {"minimum", b_minimum},
      {"sequence_type", b_sequence_type},
      {"tensor_type", b_tensor_type},
      {"wrap_sequence_type", b_wrap_sequence_type},
      {"wrap_optional_type", b_wrap_optional_type},
      {"map_type", b_map_type},
      {"unwrap_sequence_type", b_unwrap_sequence_type},
      {"union_type", b_union_type},
  };
  return table;
}

}  // namespace otsl
