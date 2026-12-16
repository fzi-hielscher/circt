//===- ArcRuntimeCallsGen.cpp - Arc runtime call generators ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Generates the glue code between the `arc.runtime_call.*` operations and the
// `arcRuntimeIR_*` functions of the ArcRuntime library:
//
// - `-gen-arc-runtime-ir-interface` emits the documented prototypes of the
//   runtime functions implemented by the runtime library.
// - `-gen-arc-runtime-api-callbacks` emits the `APICallbacks` struct holding
//   pointers to all runtime functions and their symbol names. This output does
//   not depend on MLIR, since it is included by the runtime library.
// - `-gen-arc-runtime-call-lowering` emits the LLVM function declarations of
//   the runtime functions and the registration of the patterns lowering the
//   operations to calls of these functions.
//
//===----------------------------------------------------------------------===//

#include "mlir/TableGen/Format.h"
#include "mlir/TableGen/GenInfo.h"
#include "mlir/TableGen/Operator.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/Record.h"
#include "llvm/TableGen/TableGenBackend.h"

using namespace llvm;
using namespace mlir;
using namespace mlir::tblgen;

namespace {

/// A parameter or the result of a runtime function.
struct RuntimeValue {
  StringRef name;
  /// The C++ type used in the runtime library.
  StringRef cppType;
  /// Builder of the LLVM type used in the function declaration.
  StringRef llvmTypeBuilder;
  /// LLVM parameter attributes as (name, value builder) pairs.
  SmallVector<std::pair<StringRef, StringRef>> attrs;
};

/// A runtime call operation and the runtime function it maps to.
struct RuntimeCall {
  const Record *def;
  /// The fully qualified C++ class name of the operation.
  std::string opClass;
  /// The runtime function name in camelCase, e.g. `allocInstance`.
  std::string name;
  /// The suffix of the `APICallbacks` members, e.g. `AllocInstance`.
  std::string memberSuffix;
  /// The documentation of the runtime function.
  StringRef description;
  SmallVector<RuntimeValue> params;
  std::optional<RuntimeValue> result;
  bool isVarArg = false;

  std::string getSymbol() const { return "arcRuntimeIR_" + name; }
  std::string getFnMember() const { return "fn" + memberSuffix; }
  std::string getSymNameMember() const { return "symName" + memberSuffix; }

  /// Return the C++ type of a pointer to the runtime function. `declarator`
  /// is placed where the name of a variable of that type goes.
  std::string getCppFnPtrType(StringRef declarator = "") const {
    std::string str = result ? result->cppType.str() : "void";
    if (!StringRef(str).ends_with("*"))
      str += ' ';
    str += "(*";
    str += declarator;
    str += ")(";
    ListSeparator sep;
    for (auto &param : params) {
      str += sep;
      str += param.cppType;
    }
    if (isVarArg) {
      str += sep;
      str += "...";
    }
    str += ')';
    return str;
  }
};

} // namespace

static constexpr StringLiteral runtimeCallOpClass = "ArcRuntimeCallOp";
static constexpr StringLiteral runtimeValueClass = "ArcRuntimeABIValue";

static RuntimeValue parseRuntimeValue(const Record *opDef, const Record *def,
                                      StringRef name) {
  RuntimeValue value;
  value.name = name;
  value.cppType = def->getValueAsString("cppType");
  value.llvmTypeBuilder =
      def->getValueAsDef("abiType")->getValueAsString("llvmBuilder");
  for (auto *attr : def->getValueAsListOfDefs("paramAttrs"))
    value.attrs.push_back({attr->getValueAsString("attrName"),
                           attr->getValueAsString("valueBuilder")});
  if (value.cppType.trim().empty())
    PrintFatalError(opDef->getLoc(),
                    "runtime value '" + name + "' has an empty C++ type");
  return value;
}

static RuntimeCall parseRuntimeCall(const Record *def) {
  RuntimeCall call;
  call.def = def;
  call.opClass = Operator(def).getQualCppClassName();

  StringRef runtimeName = def->getValueAsString("runtimeName");
  if (runtimeName.empty() || !all_of(runtimeName, [](char c) {
        return isLower(c) || isDigit(c) || c == '_';
      }))
    PrintFatalError(def->getLoc(), "runtime call name '" + runtimeName +
                                       "' must be non-empty snake_case");
  call.name = convertToCamelFromSnakeCase(runtimeName);
  call.memberSuffix = convertToCamelFromSnakeCase(runtimeName, true);
  call.description = def->getValueAsString("description");

  // Read the operand list directly from the `arguments` DAG, since
  // `mlir::tblgen::Operator` strips the `Arg` wrapper records carrying the
  // runtime ABI information.
  const DagInit *args = def->getValueAsDag("arguments");
  for (unsigned i = 0, e = args->getNumArgs(); i < e; ++i) {
    StringRef name = args->getArgNameStr(i);
    auto *argInit = dyn_cast<DefInit>(args->getArg(i));
    if (!argInit)
      PrintFatalError(def->getLoc(),
                      "undefined type for argument #" + Twine(i));
    const Record *argDef = argInit->getDef();
    if (argDef->isSubClassOf(runtimeValueClass)) {
      if (call.isVarArg)
        PrintFatalError(def->getLoc(),
                        "operand '" + name +
                            "' follows the variadic operand; only the last "
                            "operand of a runtime call may be variadic");
      call.params.push_back(parseRuntimeValue(def, argDef, name));
      continue;
    }
    if (argDef->isSubClassOf("OpVariable"))
      argDef = argDef->getValueAsDef("constraint");
    if (argDef->isSubClassOf("Variadic") && !call.isVarArg) {
      call.isVarArg = true;
      continue;
    }
    PrintFatalError(def->getLoc(),
                    "operand '" + name +
                        "' of a runtime call must be an ArcRuntimeArg or a "
                        "single trailing Variadic");
  }

  const DagInit *results = def->getValueAsDag("results");
  if (results->getNumArgs() > 1)
    PrintFatalError(def->getLoc(), "runtime calls have at most one result");
  if (results->getNumArgs() == 1) {
    auto *resInit = dyn_cast<DefInit>(results->getArg(0));
    if (!resInit || !resInit->getDef()->isSubClassOf(runtimeValueClass))
      PrintFatalError(def->getLoc(),
                      "result of a runtime call must be an ArcRuntimeRes");
    call.result =
        parseRuntimeValue(def, resInit->getDef(), results->getArgNameStr(0));
  }

  if (def->getValueAsDag("regions")->getNumArgs() != 0 ||
      def->getValueAsDag("successors")->getNumArgs() != 0)
    PrintFatalError(def->getLoc(),
                    "runtime calls cannot have regions or successors");
  return call;
}

static std::vector<RuntimeCall> parseRuntimeCalls(const RecordKeeper &records) {
  std::vector<RuntimeCall> calls;
  for (auto *def : records.getAllDerivedDefinitions(runtimeCallOpClass))
    calls.push_back(parseRuntimeCall(def));
  // Detect symbol name collisions.
  StringMap<const Record *> seen;
  for (auto &call : calls) {
    auto [it, inserted] = seen.try_emplace(call.name, call.def);
    if (!inserted)
      PrintFatalError(call.def->getLoc(),
                      "duplicate runtime function '" + call.getSymbol() +
                          "', also defined by '" + it->second->getName() + "'");
  }
  return calls;
}

/// Return the C++ declaration of `name` with type `cppType`.
static std::string getCppDecl(StringRef cppType, StringRef name) {
  std::string str = cppType.str();
  if (!name.empty() && !cppType.ends_with("*"))
    str += ' ';
  str += name;
  return str;
}

//===----------------------------------------------------------------------===//
// IR Interface
//===----------------------------------------------------------------------===//

/// Emit `text` as a `///` comment, removing the common indentation of its
/// lines.
static void emitDocComment(StringRef text, raw_ostream &os) {
  SmallVector<StringRef> lines;
  text.split(lines, '\n');
  while (!lines.empty() && lines.front().trim().empty())
    lines.erase(lines.begin());
  while (!lines.empty() && lines.back().trim().empty())
    lines.pop_back();
  size_t indent = StringRef::npos;
  for (auto line : lines)
    if (!line.trim().empty())
      indent = std::min(indent, line.find_first_not_of(" \t"));
  for (auto line : lines) {
    line = line.rtrim();
    if (line.empty()) {
      os << "///\n";
      continue;
    }
    os << "/// " << line.drop_front(indent) << "\n";
  }
}

static bool emitIRInterface(const RecordKeeper &records, raw_ostream &os) {
  auto calls = parseRuntimeCalls(records);
  emitSourceFileHeader("ArcRuntime IR interface", os, records);

  for (auto &call : calls) {
    emitDocComment(call.description, os);
    os << "ARC_IR_EXPORT "
       << getCppDecl(call.result ? call.result->cppType : "void",
                     call.getSymbol())
       << "(";
    ListSeparator sep;
    for (auto &param : call.params)
      os << sep << getCppDecl(param.cppType, param.name);
    if (call.isVarArg)
      os << sep << "...";
    os << ");\n\n";
  }
  return false;
}

//===----------------------------------------------------------------------===//
// APICallbacks
//===----------------------------------------------------------------------===//

static bool emitAPICallbacks(const RecordKeeper &records, raw_ostream &os) {
  auto calls = parseRuntimeCalls(records);
  emitSourceFileHeader("ArcRuntime API callbacks", os, records);

  os << "#ifdef GET_ARC_RUNTIME_API_CALLBACKS_DECL\n";
  os << "#undef GET_ARC_RUNTIME_API_CALLBACKS_DECL\n\n";
  os << "/// The symbol name and a pointer to a runtime function.\n";
  os << "template <typename FnPtrTy>\n";
  os << "struct APICallback {\n";
  os << "  const char *symName;\n";
  os << "  FnPtrTy fn;\n";
  os << "};\n\n";
  os << "/// Pointers to the runtime functions called by the hardware model.\n";
  os << "struct APICallbacks {\n";
  for (auto &call : calls)
    os << "  " << call.getCppFnPtrType(call.getFnMember()) << ";\n";
  os << "\n";
  for (auto &call : calls)
    os << "  static constexpr char " << call.getSymNameMember() << "[] = \""
       << call.getSymbol() << "\";\n";
  os << "\n";
  os << "  /// Return a tuple of `APICallback`s for all runtime functions.\n";
  os << "  auto getCallbacks() const {\n";
  os << "    return std::make_tuple(";
  ListSeparator sep(",\n                           ");
  for (auto &call : calls)
    os << sep << "APICallback<decltype(" << call.getFnMember() << ")>{"
       << call.getSymNameMember() << ", " << call.getFnMember() << "}";
  os << ");\n";
  os << "  }\n";
  os << "};\n\n";
  os << "#endif // GET_ARC_RUNTIME_API_CALLBACKS_DECL\n\n";

  // The initializer takes the address of the functions declared in
  // `IRInterface.h`.
  os << "#ifdef GET_ARC_RUNTIME_API_CALLBACKS_INIT\n";
  os << "#undef GET_ARC_RUNTIME_API_CALLBACKS_INIT\n\n";
  os << "static const APICallbacks apiCallbacksGlobal{\n";
  for (auto &call : calls)
    os << "    &" << call.getSymbol() << ",\n";
  os << "};\n\n";
  os << "#endif // GET_ARC_RUNTIME_API_CALLBACKS_INIT\n";
  return false;
}

//===----------------------------------------------------------------------===//
// Lowering
//===----------------------------------------------------------------------===//

static bool emitLowering(const RecordKeeper &records, raw_ostream &os) {
  auto calls = parseRuntimeCalls(records);
  emitSourceFileHeader("Arc runtime call lowering", os, records);

  os << "#ifdef GET_ARC_RUNTIME_CALL_LOWERING\n";
  os << "#undef GET_ARC_RUNTIME_CALL_LOWERING\n\n";

  // Per-operation description of the runtime function.
  os << "/// Static description of the runtime function called by `OpTy`.\n";
  os << "template <typename OpTy>\n";
  os << "struct ArcRuntimeCallInfo;\n\n";

  FmtContext typeCtx;
  typeCtx.addSubst("_ctxt", "ctx");
  FmtContext attrCtx;
  attrCtx.withBuilder("builder");

  for (auto &call : calls) {
    os << "template <>\n";
    os << "struct ArcRuntimeCallInfo<" << call.opClass << "> {\n";
    os << "  static constexpr ::llvm::StringLiteral symbol = \""
       << call.getSymbol() << "\";\n\n";

    os << "  static ::mlir::LLVM::LLVMFunctionType\n";
    os << "  getFunctionType(::mlir::MLIRContext *ctx) {\n";
    os << "    return ::mlir::LLVM::LLVMFunctionType::get(\n";
    os << "        ";
    if (call.result)
      os << tgfmt(call.result->llvmTypeBuilder, &typeCtx);
    else
      os << "::mlir::LLVM::LLVMVoidType::get(ctx)";
    os << ",\n        {";
    ListSeparator sep;
    for (auto &param : call.params)
      os << sep << tgfmt(param.llvmTypeBuilder, &typeCtx);
    os << "},\n        /*isVarArg=*/" << (call.isVarArg ? "true" : "false")
       << ");\n";
    os << "  }\n\n";

    bool hasAttrs = call.result && !call.result->attrs.empty();
    for (auto &param : call.params)
      hasAttrs |= !param.attrs.empty();
    os << "  static void setAttributes(::mlir::LLVM::LLVMFuncOp"
       << (hasAttrs ? " func" : "") << ") {\n";
    if (hasAttrs) {
      os << "    ::mlir::Builder builder(func.getContext());\n";
      for (auto [idx, param] : llvm::enumerate(call.params))
        for (auto [name, value] : param.attrs)
          os << "    func.setArgAttr(" << idx << ", \"" << name << "\", "
             << tgfmt(value, &attrCtx) << ");\n";
      if (call.result)
        for (auto [name, value] : call.result->attrs)
          os << "    func.setResultAttr(0, \"" << name << "\", "
             << tgfmt(value, &attrCtx) << ");\n";
    }
    os << "  }\n";
    os << "};\n\n";
  }

  // Declaration of a single runtime function.
  os << R"(/// Declare the runtime function called by `OpTy` at the start of `module`,
/// or verify the signature of an existing declaration.
template <typename OpTy>
static ::mlir::LogicalResult
declareArcRuntimeFunction(::mlir::OpBuilder &builder, ::mlir::ModuleOp module) {
  using Info = ArcRuntimeCallInfo<OpTy>;
  auto funcType = Info::getFunctionType(module.getContext());
  if (auto *existing = ::mlir::SymbolTable::lookupSymbolIn(
          module, ::mlir::StringAttr::get(module.getContext(), Info::symbol))) {
    auto func = ::llvm::dyn_cast<::mlir::LLVM::LLVMFuncOp>(existing);
    if (!func || func.getFunctionType() != funcType)
      return existing->emitOpError()
             << "conflicts with the declaration of runtime function '"
             << Info::symbol << "' of type " << funcType;
    return ::mlir::success();
  }
  auto func = ::mlir::LLVM::LLVMFuncOp::create(builder, module.getLoc(),
                                               Info::symbol, funcType);
  Info::setAttributes(func);
  return ::mlir::success();
}

)";

  // Declaration of all runtime functions.
  os << "/// Declare all runtime functions at the start of `module`.\n";
  os << "static ::mlir::LogicalResult\n";
  os << "declareArcRuntimeFunctions(::mlir::ModuleOp module) {\n";
  os << "  auto builder = ::mlir::OpBuilder::atBlockBegin(module.getBody());\n";
  for (auto &call : calls)
    os << "  if (::mlir::failed(declareArcRuntimeFunction<" << call.opClass
       << ">(builder, module)))\n    return ::mlir::failure();\n";
  os << "  return ::mlir::success();\n";
  os << "}\n\n";

  // Pattern registration.
  os << "/// Add an instance of `PatternTy<OpTy>` for each runtime call.\n";
  os << "template <template <typename> class PatternTy, typename... Args>\n";
  os << "static void\n";
  os << "populateArcRuntimeCallPatterns(::mlir::RewritePatternSet &patterns,\n";
  os << "                               Args &&...args) {\n";
  if (!calls.empty()) {
    os << "  patterns.add<";
    ListSeparator sep(",\n                ");
    for (auto &call : calls)
      os << sep << "PatternTy<" << call.opClass << ">";
    os << ">(std::forward<Args>(args)...);\n";
  }
  os << "}\n\n";

  os << "#endif // GET_ARC_RUNTIME_CALL_LOWERING\n";
  return false;
}

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

static GenRegistration
    genIRInterface("gen-arc-runtime-ir-interface",
                   "Generate the ArcRuntime IR interface prototypes",
                   emitIRInterface);

static GenRegistration
    genAPICallbacks("gen-arc-runtime-api-callbacks",
                    "Generate the ArcRuntime APICallbacks struct",
                    emitAPICallbacks);

static GenRegistration
    genLowering("gen-arc-runtime-call-lowering",
                "Generate the lowering of Arc runtime calls to LLVM",
                emitLowering);
