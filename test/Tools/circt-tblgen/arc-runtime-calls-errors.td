include "circt/Dialect/Arc/ArcRuntimeCallBase.td"

// RUN: not circt-tblgen -gen-arc-runtime-call-lowering %TABLEGEN_INC% %s -DTEST_PLAIN_OPERAND 2>&1 | FileCheck %s --check-prefix=PLAIN_OPERAND
#ifdef TEST_PLAIN_OPERAND
// PLAIN_OPERAND: [[@LINE+1]]:5: error: operand 'value' of a runtime call must be an ArcRuntimeArg or a single trailing Variadic
def PlainOperandOp : ArcRuntimeCallOp<"plain_operand"> {
  let arguments = (ins I64:$value);
}
#endif

// RUN: not circt-tblgen -gen-arc-runtime-call-lowering %TABLEGEN_INC% %s -DTEST_VARIADIC_NOT_LAST 2>&1 | FileCheck %s --check-prefix=VARIADIC_NOT_LAST
#ifdef TEST_VARIADIC_NOT_LAST
// VARIADIC_NOT_LAST: [[@LINE+1]]:5: error: operand 'fmt' follows the variadic operand
def VariadicNotLastOp : ArcRuntimeCallOp<"variadic_not_last"> {
  let arguments = (ins Variadic<AnyType>:$values,
                       ArcRuntimeArg<ArcRuntimePtr, "const char *">:$fmt);
}
#endif

// RUN: not circt-tblgen -gen-arc-runtime-call-lowering %TABLEGEN_INC% %s -DTEST_TWO_RESULTS 2>&1 | FileCheck %s --check-prefix=TWO_RESULTS
#ifdef TEST_TWO_RESULTS
// TWO_RESULTS: [[@LINE+1]]:5: error: runtime calls have at most one result
def TwoResultsOp : ArcRuntimeCallOp<"two_results"> {
  let results = (outs ArcRuntimeRes<ArcRuntimeI64, "uint64_t">:$a,
                      ArcRuntimeRes<ArcRuntimeI64, "uint64_t">:$b);
}
#endif

// RUN: not circt-tblgen -gen-arc-runtime-call-lowering %TABLEGEN_INC% %s -DTEST_PLAIN_RESULT 2>&1 | FileCheck %s --check-prefix=PLAIN_RESULT
#ifdef TEST_PLAIN_RESULT
// PLAIN_RESULT: [[@LINE+1]]:5: error: result of a runtime call must be an ArcRuntimeRes
def PlainResultOp : ArcRuntimeCallOp<"plain_result"> {
  let results = (outs I64:$a);
}
#endif

// RUN: not circt-tblgen -gen-arc-runtime-api-callbacks %TABLEGEN_INC% %s -DTEST_BAD_NAME 2>&1 | FileCheck %s --check-prefix=BAD_NAME
#ifdef TEST_BAD_NAME
// BAD_NAME: [[@LINE+1]]:5: error: runtime call name 'badName' must be non-empty snake_case
def BadNameOp : ArcRuntimeCallOp<"badName">;
#endif

// RUN: not circt-tblgen -gen-arc-runtime-api-callbacks %TABLEGEN_INC% %s -DTEST_DUPLICATE 2>&1 | FileCheck %s --check-prefix=DUPLICATE
#ifdef TEST_DUPLICATE
def DuplicateAOp : ArcRuntimeCallOp<"duplicate">;
// DUPLICATE: [[@LINE+1]]:5: error: duplicate runtime function 'arcRuntimeIR_duplicate', also defined by 'DuplicateAOp'
def DuplicateBOp : ArcRuntimeCallOp<"duplicate">;
#endif
