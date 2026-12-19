#include "otsl/value.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "otsl/types.h"

namespace otsl {

void value_error(const std::string& message) {
  throw EvalError("ValueError", message);
}

void type_error(const std::string& message) {
  throw EvalError("TypeError", message);
}

void index_error(const std::string& message) {
  throw EvalError("IndexError", message);
}

namespace {

[[noreturn]] void zero_division(const std::string& message) {
  throw EvalError("ZeroDivisionError", message);
}

[[noreturn]] void overflow() {
  // Python integers are unbounded; the C++ interpreter uses int64.
  throw EvalError("OverflowError", "integer result does not fit in int64");
}

int64_t checked_add(int64_t a, int64_t b) {
  if ((b > 0 && a > std::numeric_limits<int64_t>::max() - b) ||
      (b < 0 && a < std::numeric_limits<int64_t>::min() - b)) {
    overflow();
  }
  return a + b;
}

int64_t checked_sub(int64_t a, int64_t b) {
  if ((b < 0 && a > std::numeric_limits<int64_t>::max() + b) ||
      (b > 0 && a < std::numeric_limits<int64_t>::min() + b)) {
    overflow();
  }
  return a - b;
}

int64_t checked_mul(int64_t a, int64_t b) {
  if (a == 0 || b == 0) return 0;
  const int64_t r = static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
  if (a == -1 && b == std::numeric_limits<int64_t>::min()) overflow();
  if (b == -1 && a == std::numeric_limits<int64_t>::min()) overflow();
  if (r / b != a) overflow();
  return r;
}

// Python's floor division and modulo of integers.
int64_t floor_div(int64_t a, int64_t b) {
  if (a == std::numeric_limits<int64_t>::min() && b == -1) overflow();
  int64_t q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
  return q;
}

int64_t floor_mod(int64_t a, int64_t b) {
  if (b == -1) return 0;
  int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return r;
}

double as_double(const Value& v) {
  return v.is_float() ? v.float_value() : static_cast<double>(v.int_value());
}

[[noreturn]] void unsupported_operands(const char* op, const Value& a, const Value& b) {
  type_error(std::string("unsupported operand type(s) for ") + op + ": '" + type_name(a) + "' and '" +
             type_name(b) + "'");
}

Value repeat(const List& items, int64_t count) {
  List out;
  for (int64_t k = 0; k < count; ++k) out.insert(out.end(), items.begin(), items.end());
  return Value::list(std::move(out));
}

}  // namespace

// --- Value -----------------------------------------------------------------

Value Value::boolean(bool b) {
  Value v;
  v.kind_ = Kind::Bool;
  v.i_ = b ? 1 : 0;
  return v;
}

Value Value::integer(int64_t i) {
  Value v;
  v.kind_ = Kind::Int;
  v.i_ = i;
  return v;
}

Value Value::real(double f) {
  Value v;
  v.kind_ = Kind::Float;
  v.f_ = f;
  return v;
}

Value Value::str(std::string s) {
  Value v;
  v.kind_ = Kind::Str;
  v.s_ = std::move(s);
  return v;
}

Value Value::list(std::vector<Value> items) {
  Value v;
  v.kind_ = Kind::List;
  v.list_ = std::move(items);
  return v;
}

Value Value::type(Type t) {
  Value v;
  v.kind_ = Kind::Type;
  v.type_ = std::make_shared<const Type>(std::move(t));
  return v;
}

const Type& Value::type_value() const {
  if (kind_ != Kind::Type) type_error("'" + type_name(*this) + "' object is not an ONNX type");
  return *type_;
}

const std::vector<Value>& Value::items() const {
  if (kind_ != Kind::List) type_error("'" + type_name(*this) + "' object is not a list");
  return list_;
}

std::vector<Value>& Value::items() {
  if (kind_ != Kind::List) type_error("'" + type_name(*this) + "' object is not a list");
  return list_;
}

std::string Value::repr() const {
  switch (kind_) {
    case Kind::None:
      return "None";
    case Kind::Bool:
      return i_ ? "True" : "False";
    case Kind::Int:
      return std::to_string(i_);
    case Kind::Float: {
      if (std::isinf(f_)) return f_ > 0 ? "inf" : "-inf";
      if (std::isnan(f_)) return "nan";
      char buf[64];
      std::snprintf(buf, sizeof(buf), "%.17g", f_);
      std::string s = buf;
      if (s.find_first_of(".e") == std::string::npos) s += ".0";
      return s;
    }
    case Kind::Str:
      return "'" + s_ + "'";
    case Kind::List: {
      std::string s = "[";
      for (size_t k = 0; k < list_.size(); ++k) {
        if (k) s += ", ";
        s += list_[k].repr();
      }
      return s + "]";
    }
    case Kind::Type:
      return "TypeProto";
  }
  return "?";
}

// --- Python semantics ------------------------------------------------------

std::string type_name(const Value& v) {
  switch (v.kind()) {
    case Value::Kind::None: return "NoneType";
    case Value::Kind::Bool: return "bool";
    case Value::Kind::Int: return "int";
    case Value::Kind::Float: return "float";
    case Value::Kind::Str: return "str";
    case Value::Kind::List: return "list";
    case Value::Kind::Type: return "TypeProto";
  }
  return "object";
}

bool truth(const Value& v) {
  switch (v.kind()) {
    case Value::Kind::None: return false;
    case Value::Kind::Bool:
    case Value::Kind::Int: return v.int_value() != 0;
    case Value::Kind::Float: return v.float_value() != 0.0;
    case Value::Kind::Str: return !v.str_value().empty();
    case Value::Kind::List: return !v.items().empty();
    case Value::Kind::Type: return true;
  }
  return false;
}

bool py_eq(const Value& a, const Value& b) {
  if (a.is_number() && b.is_number()) {
    if (a.is_float() || b.is_float()) return as_double(a) == as_double(b);
    return a.int_value() == b.int_value();
  }
  if (a.kind() != b.kind()) return false;
  switch (a.kind()) {
    case Value::Kind::None: return true;
    case Value::Kind::Str: return a.str_value() == b.str_value();
    case Value::Kind::List: {
      const List& x = a.items();
      const List& y = b.items();
      if (x.size() != y.size()) return false;
      for (size_t k = 0; k < x.size(); ++k) {
        if (!py_eq(x[k], y[k])) return false;
      }
      return true;
    }
    case Value::Kind::Type: return a.type_value() == b.type_value();
    default: return false;
  }
}

bool py_lt(const Value& a, const Value& b) {
  if (a.is_number() && b.is_number()) {
    if (a.is_float() || b.is_float()) return as_double(a) < as_double(b);
    return a.int_value() < b.int_value();
  }
  if (a.is_str() && b.is_str()) return a.str_value() < b.str_value();
  if (a.is_list() && b.is_list()) {
    const List& x = a.items();
    const List& y = b.items();
    for (size_t k = 0; k < x.size() && k < y.size(); ++k) {
      if (!py_eq(x[k], y[k])) return py_lt(x[k], y[k]);
    }
    return x.size() < y.size();
  }
  type_error("'<' not supported between instances of '" + type_name(a) + "' and '" + type_name(b) + "'");
}

bool py_compare(const std::string& op, const Value& a, const Value& b) {
  if (op == "==") return py_eq(a, b);
  if (op == "!=") return !py_eq(a, b);
  if (op == "<") return py_lt(a, b);
  if (op == ">") return py_lt(b, a);
  if (op == "<=") return py_lt(a, b) || py_eq(a, b);
  if (op == ">=") return py_lt(b, a) || py_eq(a, b);
  value_error("Unsupported comparison " + op);
}

int64_t py_int(const Value& v) {
  switch (v.kind()) {
    case Value::Kind::Bool:
    case Value::Kind::Int:
      return v.int_value();
    case Value::Kind::Float: {
      const double f = v.float_value();
      if (std::isnan(f)) value_error("cannot convert float NaN to integer");
      if (std::isinf(f) || std::fabs(f) >= 9.2233720368547758e18) overflow();
      return static_cast<int64_t>(f);
    }
    case Value::Kind::Str: {
      const std::string& s = v.str_value();
      size_t begin = s.find_first_not_of(" \t\n\r");
      size_t end = s.find_last_not_of(" \t\n\r");
      std::string t = begin == std::string::npos ? "" : s.substr(begin, end - begin + 1);
      size_t k = (!t.empty() && (t[0] == '+' || t[0] == '-')) ? 1 : 0;
      bool ok = k < t.size();
      for (size_t j = k; j < t.size(); ++j) ok = ok && t[j] >= '0' && t[j] <= '9';
      if (!ok) value_error("invalid literal for int() with base 10: " + v.repr());
      errno = 0;
      long long r = std::strtoll(t.c_str(), nullptr, 10);
      if (errno == ERANGE) overflow();
      return r;
    }
    default:
      type_error("int() argument must be a string, a bytes-like object or a real number, not '" + type_name(v) +
                 "'");
  }
}

double py_float(const Value& v) {
  if (v.is_number()) return as_double(v);
  type_error("float() argument must be a string or a real number, not '" + type_name(v) + "'");
}

List py_list(const Value& v) {
  if (v.is_list()) return v.items();
  if (v.is_str()) {
    List out;
    for (char c : v.str_value()) out.push_back(Value::str(std::string(1, c)));
    return out;
  }
  type_error("'" + type_name(v) + "' object is not iterable");
}

size_t py_len(const Value& v) {
  if (v.is_list()) return v.items().size();
  if (v.is_str()) return v.str_value().size();
  type_error("object of type '" + type_name(v) + "' has no len()");
}

const Value& item_at(const List& list, int64_t index) {
  const int64_t n = static_cast<int64_t>(list.size());
  const int64_t k = index < 0 ? index + n : index;
  if (k < 0 || k >= n) index_error("list index out of range");
  return list[static_cast<size_t>(k)];
}

Value py_getitem(const Value& obj, const Value& index) {
  if (obj.is_list() || obj.is_str()) {
    if (!(index.is_int() || index.is_bool())) {
      type_error(std::string(obj.is_list() ? "list" : "string") + " indices must be integers or slices, not " +
                 type_name(index));
    }
    if (obj.is_list()) return item_at(obj.items(), index.int_value());
    const int64_t n = static_cast<int64_t>(obj.str_value().size());
    int64_t k = index.int_value() < 0 ? index.int_value() + n : index.int_value();
    if (k < 0 || k >= n) index_error("string index out of range");
    return Value::str(std::string(1, obj.str_value()[static_cast<size_t>(k)]));
  }
  type_error("'" + type_name(obj) + "' object is not subscriptable");
}

Value py_add(const Value& a, const Value& b) {
  if (a.is_number() && b.is_number()) {
    if (a.is_float() || b.is_float()) return Value::real(as_double(a) + as_double(b));
    return Value::integer(checked_add(a.int_value(), b.int_value()));
  }
  if (a.is_list() && b.is_list()) {
    List out = a.items();
    out.insert(out.end(), b.items().begin(), b.items().end());
    return Value::list(std::move(out));
  }
  if (a.is_str() && b.is_str()) return Value::str(a.str_value() + b.str_value());
  unsupported_operands("+", a, b);
}

Value py_sub(const Value& a, const Value& b) {
  if (a.is_number() && b.is_number()) {
    if (a.is_float() || b.is_float()) return Value::real(as_double(a) - as_double(b));
    return Value::integer(checked_sub(a.int_value(), b.int_value()));
  }
  unsupported_operands("-", a, b);
}

Value py_mul(const Value& a, const Value& b) {
  if (a.is_number() && b.is_number()) {
    if (a.is_float() || b.is_float()) return Value::real(as_double(a) * as_double(b));
    return Value::integer(checked_mul(a.int_value(), b.int_value()));
  }
  const bool a_count = a.is_int() || a.is_bool();
  const bool b_count = b.is_int() || b.is_bool();
  if (a.is_list() && b_count) return repeat(a.items(), b.int_value());
  if (b.is_list() && a_count) return repeat(b.items(), a.int_value());
  if (a.is_str() && b_count) {
    std::string s;
    for (int64_t k = 0; k < b.int_value(); ++k) s += a.str_value();
    return Value::str(s);
  }
  if (b.is_str() && a_count) return py_mul(b, a);
  unsupported_operands("*", a, b);
}

Value py_floordiv(const Value& a, const Value& b) {
  if (a.is_number() && b.is_number()) {
    if (a.is_float() || b.is_float()) {
      if (as_double(b) == 0.0) zero_division("float floor division by zero");
      return Value::real(std::floor(as_double(a) / as_double(b)));
    }
    if (b.int_value() == 0) zero_division("integer division or modulo by zero");
    return Value::integer(floor_div(a.int_value(), b.int_value()));
  }
  unsupported_operands("//", a, b);
}

Value py_mod(const Value& a, const Value& b) {
  if (a.is_number() && b.is_number()) {
    if (a.is_float() || b.is_float()) {
      const double x = as_double(a);
      const double y = as_double(b);
      if (y == 0.0) zero_division("float modulo");
      return Value::real(x - y * std::floor(x / y));
    }
    if (b.int_value() == 0) zero_division("integer division or modulo by zero");
    return Value::integer(floor_mod(a.int_value(), b.int_value()));
  }
  unsupported_operands("%", a, b);
}

Value py_truediv(const Value& a, const Value& b) {
  if (a.is_number() && b.is_number()) {
    if (as_double(b) == 0.0) zero_division("division by zero");
    return Value::real(as_double(a) / as_double(b));
  }
  unsupported_operands("/", a, b);
}

Value py_neg(const Value& a) {
  if (a.is_float()) return Value::real(-a.float_value());
  if (a.is_int() || a.is_bool()) return Value::integer(checked_sub(0, a.int_value()));
  type_error("bad operand type for unary -: '" + type_name(a) + "'");
}

// --- Numerical dimension algebra -------------------------------------------

bool is_known(const Value& v) {
  return v.is_int();
}

bool is_name(const Value& v) {
  return v.is_str();
}

bool is_symbolic_or_unknown(const Value& v) {
  return v.is_none() || v.is_str();
}

bool is_const(const Value& v, int64_t c) {
  return v.is_int() && v.int_value() == c;
}

Value dim_add(const Value& a, const Value& b) {
  if (!(is_symbolic_or_unknown(a) || is_symbolic_or_unknown(b))) return py_add(a, b);
  if (is_const(a, 0)) return b;
  if (is_const(b, 0)) return a;
  return Value();
}

Value dim_sub(const Value& a, const Value& b) {
  if (!(is_symbolic_or_unknown(a) || is_symbolic_or_unknown(b))) return py_sub(a, b);
  if (is_const(b, 0)) return a;
  if (is_name(a) && py_eq(a, b)) return Value::integer(0);
  return Value();
}

Value dim_mul(const Value& a, const Value& b) {
  if (!(is_symbolic_or_unknown(a) || is_symbolic_or_unknown(b))) return py_mul(a, b);
  if (is_const(a, 0) || is_const(b, 0)) return Value::integer(0);
  if (is_const(a, 1)) return b;
  if (is_const(b, 1)) return a;
  return Value();
}

Value dim_floordiv(const Value& a, const Value& b) {
  if (!(is_symbolic_or_unknown(a) || is_symbolic_or_unknown(b))) return py_floordiv(a, b);
  if (is_const(b, 1)) return a;
  return Value();
}

Value dim_ceildiv(const Value& a, const Value& b) {
  if (is_known(a) && is_known(b)) return py_neg(py_floordiv(py_neg(a), b));
  if (is_known(b) && b.int_value() > 0) return dim_floordiv(dim_add(a, Value::integer(b.int_value() - 1)), b);
  return Value();
}

Value dim_prod(const List& dims) {
  Value result = Value::integer(1);
  for (const auto& d : dims) result = dim_mul(result, d);
  return result;
}

Value dim_compare(const std::string& op, const Value& a, const Value& b) {
  const bool ordering = op == "<" || op == ">" || op == "<=" || op == ">=";
  if (ordering && (is_name(a) || is_name(b))) {
    // A name is an unknown size: it is only ordered against itself.
    if (py_eq(a, b)) return Value::boolean(op == "<=" || op == ">=");
    type_error("cannot order " + a.repr() + " and " + b.repr());
  }
  return Value::boolean(py_compare(op, a, b));
}

int dim_decide(const std::string& op, const Value& a, const Value& b) {
  if (a.is_none() || b.is_none()) return -1;
  try {
    return truth(dim_compare(op, a, b)) ? 1 : 0;
  } catch (const EvalError& e) {
    if (e.kind == "TypeError") return -1;
    throw;
  }
}

List to_shape(const Value& v) {
  if (v.is_list()) return v.items();
  type_error("Cannot coerce " + type_name(v) + " to shape: " + v.repr());
}

}  // namespace otsl
