// otsl_infer: onnx's C++ shape inference with OTSL specs as the inference
// functions of the operators.
//
//   otsl_infer --specs DIR [--fallback-onnx] [--no-data-prop] IN.onnx OUT.onnx
//   otsl_infer --specs DIR [--fallback-onnx] [--no-data-prop] --batch LIST
//
// --fallback-onnx runs onnx's own inference function for an operator whose
// spec needs a built-in the interpreter lacks and for an opset no rule block
// covers. Data propagation (the value results of the specs) is on unless
// --no-data-prop is given.
//
// LIST holds one "IN<TAB>OUT" pair per line. For every model one JSON line
// goes to stdout: {"model": IN, "evaluated": n, "no_block": n,
// "unsupported": n, "invalid": n} or {"model": IN, "error": message}.
// Warnings about invalid embedded specs go to stderr.
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "onnx/shape_inference/implementation.h"
#include "otsl/onnx_inference.h"

namespace {

std::string json_string(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  return out + "\"";
}

std::string infer_one(const otsl::SpecLibrary& specs, otsl::OtslSchemaRegistry::Fallback fallback, bool data_prop,
                      const std::string& in_path, const std::string& out_path) {
  try {
    onnx::ModelProto model;
    {
      std::ifstream in(in_path, std::ios::binary);
      if (!in || !model.ParseFromIstream(&in)) throw std::runtime_error("cannot read model " + in_path);
    }
    std::vector<std::string> warnings;
    otsl::OtslSchemaRegistry registry(specs, otsl::embedded_specs(model, &warnings), fallback);
    registry.namer().reserve(model);
    for (const auto& w : warnings) std::cerr << in_path << ": " << w << "\n";
    onnx::ShapeInferenceOptions options(/*check_type=*/false, /*strict_mode=*/0, data_prop);
    onnx::shape_inference::DataValueMap generated;
    onnx::shape_inference::InferShapes(model, &registry, options, data_prop ? &generated : nullptr);
    {
      std::ofstream out(out_path, std::ios::binary);
      if (!out || !model.SerializeToOstream(&out)) throw std::runtime_error("cannot write model " + out_path);
    }
    const auto& s = registry.stats();
    std::ostringstream line;
    line << "{\"model\": " << json_string(in_path) << ", \"evaluated\": " << s.evaluated
         << ", \"no_block\": " << s.no_block << ", \"unsupported\": " << s.unsupported
         << ", \"invalid\": " << s.invalid << "}";
    return line.str();
  } catch (const std::exception& e) {
    return "{\"model\": " + json_string(in_path) + ", \"error\": " + json_string(e.what()) + "}";
  }
}

int usage() {
  std::cerr << "usage: otsl_infer --specs DIR [--fallback-onnx] [--no-data-prop] (IN OUT | --batch LIST)\n";
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  std::string specs_dir, batch;
  std::vector<std::string> positional;
  auto fallback = otsl::OtslSchemaRegistry::Fallback::kSkip;
  bool data_prop = true;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--specs" && i + 1 < argc) {
      specs_dir = argv[++i];
    } else if (arg == "--batch" && i + 1 < argc) {
      batch = argv[++i];
    } else if (arg == "--fallback-onnx") {
      fallback = otsl::OtslSchemaRegistry::Fallback::kOnnx;
    } else if (arg == "--no-data-prop") {
      data_prop = false;
    } else if (!arg.empty() && arg[0] == '-') {
      return usage();
    } else {
      positional.push_back(arg);
    }
  }
  if (specs_dir.empty() || (batch.empty() == (positional.size() != 2)) || (!batch.empty() && !positional.empty())) {
    return usage();
  }
  otsl::SpecLibrary specs;
  try {
    specs.load_directory(specs_dir);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  if (batch.empty()) {
    const std::string line = infer_one(specs, fallback, data_prop, positional[0], positional[1]);
    std::cout << line << std::endl;
    return line.find("\"error\"") == std::string::npos ? 0 : 1;
  }
  std::ifstream list(batch);
  if (!list) {
    std::cerr << "error: cannot read " << batch << "\n";
    return 1;
  }
  std::string entry;
  while (std::getline(list, entry)) {
    if (!entry.empty() && entry.back() == '\r') entry.pop_back();
    if (entry.empty()) continue;
    const size_t tab = entry.find('\t');
    if (tab == std::string::npos) {
      std::cerr << "error: batch line without a tab: " << entry << "\n";
      return 1;
    }
    std::cout << infer_one(specs, fallback, data_prop, entry.substr(0, tab), entry.substr(tab + 1)) << "\n";
  }
  std::cout.flush();
  return 0;
}
