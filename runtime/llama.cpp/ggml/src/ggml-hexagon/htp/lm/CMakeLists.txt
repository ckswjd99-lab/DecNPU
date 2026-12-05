# lm_head consumer kernels (lm-kern.c) compiled without LTO, without -enable-xqf-gen and with the QFP optimizer off, so the qf32 operations and sf
# roundings are emitted exactly as written. The written sequence is the one the production build of md4_vec_dot_q4_0_1t_c executes (disassembly of the
# v75 and v79 libraries: the product of every odd k-tile and the accumulator after the even k-tile stay qf32), so the outputs are bit-identical to it.
foreach(v CMAKE_C_FLAGS CMAKE_C_FLAGS_RELEASE CMAKE_C_FLAGS_RELWITHDEBINFO CMAKE_C_FLAGS_DEBUG)
    string(REPLACE "-mllvm -enable-xqf-gen=true" "" ${v} "${${v}}")
    string(REPLACE "-flto" "" ${v} "${${v}}")
endforeach()
add_library(md-lm OBJECT lm-kern.c)
target_compile_options(md-lm PRIVATE -mllvm -disable-qfp-opt)
set_target_properties(md-lm PROPERTIES POSITION_INDEPENDENT_CODE ON)
