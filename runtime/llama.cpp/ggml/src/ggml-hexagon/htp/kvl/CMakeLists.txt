# kernel variant library (htp/kvl): generated variant sources + registry + default adapters. Like md-qkx.c these are compiled without LTO and
# without -enable-xqf-gen, so the qf32 instruction sequences of the templates are emitted as written (the simulator sweep measures exactly this).
foreach(v CMAKE_C_FLAGS CMAKE_C_FLAGS_RELEASE CMAKE_C_FLAGS_RELWITHDEBINFO CMAKE_C_FLAGS_DEBUG)
    string(REPLACE "-mllvm -enable-xqf-gen=true" "" ${v} "${${v}}")
    string(REPLACE "-flto" "" ${v} "${${v}}")
endforeach()
add_library(md-kvl OBJECT kvl-fa.c kvl-gemv.c kvl-fixed.c kvl-q35.c kvl-default.c kvl-registry.c kvl-bench.c kvl-gemv-xg.c kvl-gemv-ms.c)
# the hand-written gemv.xg.* kernels pin the production qf32 / sf sequence of md4_vec_dot_q4_0_1t_s2 (bit-identical): the QFP optimizer must not fold it
set_source_files_properties(kvl-gemv-xg.c PROPERTIES COMPILE_OPTIONS "-mllvm;-disable-qfp-opt")
# GEMV-75: gemv.ms15 is inline asm (its default fallback for n / 32 < 3 keeps the written qf32 / sf sequence of md4_vec_dot_q4_0_1t_s2)
set_source_files_properties(kvl-gemv-ms.c PROPERTIES COMPILE_OPTIONS "-mllvm;-disable-qfp-opt")
set_target_properties(md-kvl PROPERTIES POSITION_INDEPENDENT_CODE ON)
