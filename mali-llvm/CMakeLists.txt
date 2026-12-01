cmake_minimum_required(VERSION 3.16)
project(mali-llvm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Standalone build fallback when mali-llvm is configured directly rather than
# through the top-level CMakeLists.txt.
if(NOT LLVM21_INC_DIR OR NOT LLVM21_LINK_LIBS)
    find_program(LLVM_CONFIG_21 NAMES llvm-config-21)
    if(LLVM_CONFIG_21)
        execute_process(COMMAND "${LLVM_CONFIG_21}" --includedir OUTPUT_VARIABLE LLVM21_INC_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
        execute_process(COMMAND "${LLVM_CONFIG_21}" --link-static --libfiles OUTPUT_VARIABLE _llvm21_libfiles OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if(_llvm21_libfiles)
            separate_arguments(_llvm21_liblist NATIVE_COMMAND "${_llvm21_libfiles}")
            set(LLVM21_LINK_LIBS -Wl,--start-group ${_llvm21_liblist} -Wl,--end-group)
        else()
            execute_process(COMMAND "${LLVM_CONFIG_21}" --libdir OUTPUT_VARIABLE _llvm21_libdir OUTPUT_STRIP_TRAILING_WHITESPACE)
            set(LLVM21_LINK_LIBS "-L${_llvm21_libdir}" -lLLVM)
        endif()
    else()
        if(NOT DEFINED LLVM21_DIR OR "${LLVM21_DIR}" STREQUAL "")
            set(LLVM21_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/prebuilts/llvm-21")
        endif()
        set(LLVM21_INC_DIR "${LLVM21_DIR}/include")
        file(GLOB _llvm21_static_libs "${LLVM21_DIR}/lib/*.a")
        list(SORT _llvm21_static_libs)
        if(NOT EXISTS "${LLVM21_INC_DIR}/llvm/IR/Module.h" OR NOT _llvm21_static_libs)
            message(FATAL_ERROR
                "LLVM-21 headers/libs not found at ${LLVM21_DIR}. "
                "Ensure third_party/prebuilts/llvm-21 is available or pass -DLLVM21_DIR=...")
        endif()
        set(LLVM21_LINK_LIBS -Wl,--start-group ${_llvm21_static_libs} -Wl,--end-group)
    endif()
endif()

if(NOT LLVM21_SYS_LIBS)
    find_library(LLVM21_ZLIB_LIB NAMES z libz.so.1)
    find_library(LLVM21_ZSTD_LIB NAMES zstd libzstd.so.1)
    set(LLVM21_SYS_LIBS ${CMAKE_DL_LIBS} pthread m)
    if(LLVM21_ZLIB_LIB)
        list(APPEND LLVM21_SYS_LIBS "${LLVM21_ZLIB_LIB}")
    endif()
    if(LLVM21_ZSTD_LIB)
        list(APPEND LLVM21_SYS_LIBS "${LLVM21_ZSTD_LIB}")
    endif()
endif()

set(MALI_CORE_SOURCES
    passes/subpass_cmpbe_spirv/SpirvFrontend.cpp
    passes/subpass_cmpbe_lir/CmpbeLirOptPasses.cpp
    passes/subpass_cmpbe_lir/CmpbeLtoPasses.cpp
    passes/subpass_lir2llvm/Lir2LlvmTextureLowering.cpp
    passes/subpass_lir2llvm/Lir2LlvmPostLower.cpp
    passes/subpass_lir2llvm/Lir2LlvmLowering.cpp
    passes/subpass_mali_scalarizer/MaliScalarizerSubpass.cpp
    passes/subpass_mali_newpm/StandardNewPMPasses.cpp
    passes/subpass_mali_newpm/MaliNewPMOptPasses.cpp
    passes/subpass_mali_newpm/MaliNewPMAllocPasses.cpp
    passes/subpass_mali_legacy/MaliLegacyIRPasses.cpp
    passes/subpass_mali_legacy/MaliLegacyMIRPasses.cpp
    passes/subpass_valhall_isel/ValhallPreISel.cpp
    passes/subpass_valhall_isel/ValhallDAGToDAGISel.cpp
    passes/subpass_valhall_pre_ra/ValhallTexCombine.cpp
    passes/subpass_valhall_pre_ra/ValhallMachineOptimizeNode.cpp
    passes/subpass_valhall_pre_ra/ValhallModifiersAndPeephole.cpp
    passes/subpass_valhall_pre_ra/ValhallExpandBlend.cpp
    passes/subpass_valhall_post_ra/ValhallInstructionPatcher.cpp
    passes/subpass_valhall_post_ra/ValhallFinalizeAndAsm.cpp
    passes/subpass_valhall_mir/ValhallMirParitySubpasses.cpp
    passes/subpass_valhall_mir/ValhallR54MirSubpasses.cpp
    passes/subpass_valhall_mir/ValhallR54MultiBlockSubpass.cpp
    passes/subpass_valhall_mir/ValhallR54DiamondSubpass.cpp
    passes/subpass_valhall_mir/ValhallR54QuadDiamondSubpass.cpp
    passes/subpass_valhall_mir/ValhallR54SingleBlockDiscardSubpass.cpp
    passes/subpass_valhall_mir/ValhallR54ComputeSubpass.cpp
    src/CmpbeLIRPasses.cpp
    src/DummyModulePassNewPM.cpp
    src/MaliLegacyPasses.cpp
    src/StaticPassManager.cpp
    src/ValhallMachinePasses.cpp
    src/ValhallStaticPipelines.cpp
)

add_library(mali_llvm_core STATIC ${MALI_CORE_SOURCES})
target_include_directories(mali_llvm_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/passes
        ${CMAKE_CURRENT_SOURCE_DIR}/include/mali
        ${CMAKE_CURRENT_SOURCE_DIR}/include/valhall
        ${CMAKE_CURRENT_SOURCE_DIR}/include/cmpbe
)
target_include_directories(mali_llvm_core SYSTEM PUBLIC ${LLVM21_INC_DIR})
target_compile_options(mali_llvm_core PRIVATE -Wall -Wextra -O2)
add_library(mali_glibc_compat STATIC src/GlibcCompat.cpp)
target_compile_options(mali_glibc_compat PRIVATE -Wall -Wextra -O2)
target_link_libraries(mali_llvm_core PUBLIC ${LLVM21_LINK_LIBS} mali_glibc_compat ${LLVM21_SYS_LIBS})

add_executable(mali-valhall-opt tools/mali_valhall_opt.cpp)
target_compile_options(mali-valhall-opt PRIVATE -Wall -Wextra -O2)
target_link_libraries(mali-valhall-opt PRIVATE mali_llvm_core)

# Clean target for 4-layer pass-by-pass differential bisection
add_executable(mali-pass-bisect tools/mali_pass_bisect.cpp)
target_compile_options(mali-pass-bisect PRIVATE -Wall -Wextra -O2)

# Integration test verifying real LLVM-21 header coexistence, Triple/StringRef usage, and pipeline execution
add_executable(mali_llvm21_integration_test tests/llvm21_integration_test.cpp)
target_compile_options(mali_llvm21_integration_test PRIVATE -Wall -Wextra -O2)
target_link_libraries(mali_llvm21_integration_test PRIVATE mali_llvm_core)
add_test(NAME mali_llvm21_integration_test COMMAND mali_llvm21_integration_test)

install(TARGETS mali-valhall-opt mali-pass-bisect DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/mali-llvm FILES_MATCHING PATTERN "*.h")
