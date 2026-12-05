cmake_minimum_required(VERSION 3.22.2)
project(ggml-htp C CXX ASM)

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)

include_directories(
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../..
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR})

set(HTP_LIB ggml-htp-${DSP_VERSION})

# MD_HOTZ text layout (md-hot.h): build-time opt-, default off (env GGML_HEXAGON_MD_HOTZ_LAYOUT at configure time)
if(DEFINED ENV{GGML_HEXAGON_MD_HOTZ_LAYOUT})
    add_compile_definitions(MD_HOTZ_LAYOUT=1)
endif()

add_subdirectory(qkx)   # memdec FA: md-qkx.c without LTO / xqf-gen
add_subdirectory(kvl)   # kernel variant library (generated variants + registry)
add_subdirectory(lm)    # lm_head consumer kernels without LTO / xqf-gen / QFP folding

add_library(${HTP_LIB} SHARED
    main.c
    htp_iface_skel.c
    work-queue.c
    dma-queue.c
    hmx-queue.c
    htp-tensor.c
    matmul-ops.c
    hwtest.c
    md-sched.c
    md-step.c
    md-q35.c
    md-q35-bindchk.c
    md-carve.c
    md-arena.c
    flash-attn-ops.c
    gated-delta-net-ops.c
    binary-ops.c
    unary-ops.c
    sum-rows-ops.c
    softmax-ops.c
    act-ops.c
    rope-ops.c
    set-rows-ops.c
    get-rows-ops.c
    cpy-ops.c
    repeat-ops.c
    ssm-conv.c
    cumsum-ops.c
    fill-ops.c
    concat-ops.c
    diag-ops.c
    solve-tri-ops.c
    pad-ops.c
    argsort-ops.c
    im2col-ops.c
    roll-ops.c
    pool-ops.c
    allreduce-ops.c
    memdec.c
    md-gdn-ops.c
    md-ebound.c
    $<TARGET_OBJECTS:md-qkx>
    $<TARGET_OBJECTS:md-kvl>
    $<TARGET_OBJECTS:md-lm>
)

target_compile_definitions(${HTP_LIB} PRIVATE
    $<IF:$<BOOL:${HEXAGON_HTP_DEBUG}>,HTP_DEBUG=1,NDEBUG=1>
    $<IF:$<BOOL:${HEXAGON_HTP_DEBUG}>,FARF_HIGH=1,>)


build_idl(htp_iface.idl ${HTP_LIB})

set_target_properties(${HTP_LIB} PROPERTIES EXPORT_COMPILE_COMMANDS ON)
# HOT (md-hot.h): the .text.hot.md.<NNN> sections of the decode hot loops sit at the start of .text in name order (layout independent of other code)
target_link_options(${HTP_LIB} PRIVATE -Wl,--sort-section=name)

install(TARGETS ${HTP_LIB})
