add_circt_unittest(CIRCTArcTests
  ArcDataLayoutTest.cpp
)

target_link_libraries(CIRCTArcTests
  PRIVATE
  CIRCTArc
  CIRCTHW
  CIRCTSeq
  MLIRDLTIDialect
  MLIRLLVMDialect
  MLIRTargetLLVMIRImport
)

add_subdirectory(Runtime)
