// RUN: circt-tblgen -gen-arc-runtime-api-callbacks %TABLEGEN_INC% %s | FileCheck %s --check-prefix=API
// RUN: circt-tblgen -gen-arc-runtime-call-lowering %TABLEGEN_INC% %s | FileCheck %s --check-prefix=LOWER
// RUN: circt-tblgen -gen-arc-runtime-ir-interface %TABLEGEN_INC% %s | FileCheck %s --check-prefix=IRIF

include "circt/Dialect/Arc/ArcRuntimeCallBase.td"

def TestVoidOp : ArcRuntimeCallOp<"void_fn">;

def TestStateOp : ArcRuntimeCallOp<"state_fn"> {
  let description = [{
    First line.

      Indented line.
  }];
  let arguments = (ins ArcRuntimeModelState<0>:$state,
                       ArcRuntimeArg<ArcRuntimeI64, "uint64_t">:$value);
  let results = (outs ArcRuntimeRes<ArcRuntimePtr, "uint64_t *",
                                    [ArcRuntimeNonNull, ArcRuntimeAlign<8>]>:$ptr);
}

def TestVarArgOp : ArcRuntimeCallOp<"var_arg_fn2"> {
  let arguments = (ins ArcRuntimeArg<ArcRuntimePtr, "const char *">:$fmt,
                       Variadic<AnyType>:$values);
}

// IRIF-NOT:   #ifdef
// IRIF:       /// First line.
// IRIF-NEXT:  ///
// IRIF-NEXT:  ///   Indented line.
// IRIF-NEXT:  ARC_IR_EXPORT uint64_t *arcRuntimeIR_stateFn(const uint8_t *state, uint64_t value);
// IRIF-EMPTY:
// IRIF-NEXT:  ARC_IR_EXPORT void arcRuntimeIR_varArgFn2(const char *fmt, ...);
// IRIF-EMPTY:
// IRIF-NEXT:  ARC_IR_EXPORT void arcRuntimeIR_voidFn();

// API-LABEL: #ifdef GET_ARC_RUNTIME_API_CALLBACKS_DECL
// API:       template <typename FnPtrTy>
// API-NEXT:  struct APICallback {
// API-NEXT:    const char *symName;
// API-NEXT:    FnPtrTy fn;
// API-NEXT:  };
// API:       struct APICallbacks {
// API-NEXT:    uint64_t *(*fnStateFn)(const uint8_t *, uint64_t);
// API-NEXT:    void (*fnVarArgFn2)(const char *, ...);
// API-NEXT:    void (*fnVoidFn)();
// API-EMPTY:
// API-NEXT:    static constexpr char symNameStateFn[] = "arcRuntimeIR_stateFn";
// API-NEXT:    static constexpr char symNameVarArgFn2[] = "arcRuntimeIR_varArgFn2";
// API-NEXT:    static constexpr char symNameVoidFn[] = "arcRuntimeIR_voidFn";
// API:         auto getCallbacks() const {
// API-NEXT:      return std::make_tuple(APICallback<decltype(fnStateFn)>{symNameStateFn, fnStateFn},
// API-NEXT:        APICallback<decltype(fnVarArgFn2)>{symNameVarArgFn2, fnVarArgFn2},
// API-NEXT:        APICallback<decltype(fnVoidFn)>{symNameVoidFn, fnVoidFn});
// API-NEXT:    }
// API-NEXT:  };
// API-LABEL: #ifdef GET_ARC_RUNTIME_API_CALLBACKS_INIT
// API:       static const APICallbacks apiCallbacksGlobal{
// API-NEXT:      &arcRuntimeIR_stateFn,
// API-NEXT:      &arcRuntimeIR_varArgFn2,
// API-NEXT:      &arcRuntimeIR_voidFn,
// API-NEXT:  };

// LOWER-LABEL: #ifdef GET_ARC_RUNTIME_CALL_LOWERING
// LOWER-LABEL: struct ArcRuntimeCallInfo<circt::arc::TestStateOp> {
// LOWER-NEXT:    static constexpr ::llvm::StringLiteral symbol = "arcRuntimeIR_stateFn";
// LOWER:         return ::mlir::LLVM::LLVMFunctionType::get(
// LOWER-NEXT:        ::mlir::LLVM::LLVMPointerType::get(ctx),
// LOWER-NEXT:        {::mlir::LLVM::LLVMPointerType::get(ctx), ::mlir::IntegerType::get(ctx, 64)},
// LOWER-NEXT:        /*isVarArg=*/false);
// LOWER:         static void setAttributes(::mlir::LLVM::LLVMFuncOp func) {
// LOWER-NEXT:      ::mlir::Builder builder(func.getContext());
// LOWER-NEXT:      func.setArgAttr(0, "llvm.nocapture", builder.getUnitAttr());
// LOWER-NEXT:      func.setArgAttr(0, "llvm.nofree", builder.getUnitAttr());
// LOWER-NEXT:      func.setArgAttr(0, "llvm.noalias", builder.getUnitAttr());
// LOWER-NEXT:      func.setArgAttr(0, "llvm.readonly", builder.getUnitAttr());
// LOWER-NEXT:      func.setResultAttr(0, "llvm.nonnull", builder.getUnitAttr());
// LOWER-NEXT:      func.setResultAttr(0, "llvm.align", builder.getI64IntegerAttr(8));
// LOWER-NEXT:    }

// LOWER-LABEL: struct ArcRuntimeCallInfo<circt::arc::TestVarArgOp> {
// LOWER-NEXT:    static constexpr ::llvm::StringLiteral symbol = "arcRuntimeIR_varArgFn2";
// LOWER:         return ::mlir::LLVM::LLVMFunctionType::get(
// LOWER-NEXT:        ::mlir::LLVM::LLVMVoidType::get(ctx),
// LOWER-NEXT:        {::mlir::LLVM::LLVMPointerType::get(ctx)},
// LOWER-NEXT:        /*isVarArg=*/true);
// LOWER:         static void setAttributes(::mlir::LLVM::LLVMFuncOp) {
// LOWER-NEXT:    }

// LOWER-LABEL: struct ArcRuntimeCallInfo<circt::arc::TestVoidOp> {
// LOWER-NEXT:    static constexpr ::llvm::StringLiteral symbol = "arcRuntimeIR_voidFn";
// LOWER:         return ::mlir::LLVM::LLVMFunctionType::get(
// LOWER-NEXT:        ::mlir::LLVM::LLVMVoidType::get(ctx),
// LOWER-NEXT:        {},
// LOWER-NEXT:        /*isVarArg=*/false);

// LOWER-LABEL: declareArcRuntimeFunctions(::mlir::ModuleOp module) {
// LOWER:         declareArcRuntimeFunction<circt::arc::TestStateOp>(builder, module)
// LOWER:         declareArcRuntimeFunction<circt::arc::TestVarArgOp>(builder, module)
// LOWER:         declareArcRuntimeFunction<circt::arc::TestVoidOp>(builder, module)

// LOWER-LABEL: populateArcRuntimeCallPatterns(::mlir::RewritePatternSet &patterns,
// LOWER:         patterns.add<PatternTy<circt::arc::TestStateOp>,
// LOWER-NEXT:                 PatternTy<circt::arc::TestVarArgOp>,
// LOWER-NEXT:                 PatternTy<circt::arc::TestVoidOp>>(std::forward<Args>(args)...);
