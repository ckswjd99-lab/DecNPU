# memdec FA (HTP_F2_FAQKX): md-qkx.c is compiled without LTO and without -enable-xqf-gen, so its explicit qf32 instructions and
# sf roundings are emitted exactly as written (with the QFP optimizer off) (see md-qkx.c). Variables set here are local to this directory.
foreach(v CMAKE_C_FLAGS CMAKE_C_FLAGS_RELEASE CMAKE_C_FLAGS_RELWITHDEBINFO CMAKE_C_FLAGS_DEBUG)
    string(REPLACE "-mllvm -enable-xqf-gen=true" "" ${v} "${${v}}")
    string(REPLACE "-flto" "" ${v} "${${v}}")
endforeach()
add_library(md-qkx OBJECT ../md-qkx.c)
# the Hexagon QFP optimizer (default on) also folds an explicit qf32 -> sf rounding into the next qf32 add: off for this file
target_compile_options(md-qkx PRIVATE -mllvm -disable-qfp-opt)
set_target_properties(md-qkx PROPERTIES POSITION_INDEPENDENT_CODE ON)
