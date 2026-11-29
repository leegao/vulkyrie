cmake_minimum_required(VERSION 3.16)
project(mali_valhall_compiler LANGUAGES C CXX)

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()

# Vulkan Headers: use system headers if installed, else third_party/vulkan/
find_path(VULKAN_INCLUDE_DIR NAMES vulkan/vulkan.h)
if(VULKAN_INCLUDE_DIR)
    message(STATUS "Using system Vulkan headers: ${VULKAN_INCLUDE_DIR}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan/include/vulkan/vulkan.h")
    set(VULKAN_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan/include")
    message(STATUS "Using bundled Vulkan headers: ${VULKAN_INCLUDE_DIR}")
else()
    message(FATAL_ERROR "Vulkan headers not found on host or in third_party/vulkan/include")
endif()

# LLVM-21 Discovery (unconditionally required):
#   1. If llvm-config-21 exists on host, link directly against system static libs
#   2. Otherwise use $REPO_ROOT/third_party/prebuilts/llvm-21 (or -DLLVM21_DIR=...)
set(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
find_program(LLVM_CONFIG_21 NAMES llvm-config-21)
set(LLVM21_INC_DIR "")
set(LLVM21_LINK_LIBS "")

if(LLVM_CONFIG_21)
    execute_process(COMMAND "${LLVM_CONFIG_21}" --includedir OUTPUT_VARIABLE LLVM21_INC_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
    execute_process(COMMAND "${LLVM_CONFIG_21}" --link-static --libfiles OUTPUT_VARIABLE _llvm21_libfiles OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(_llvm21_libfiles)
        separate_arguments(_llvm21_liblist NATIVE_COMMAND "${_llvm21_libfiles}")
        list(APPEND LLVM21_LINK_LIBS -Wl,--start-group ${_llvm21_liblist} -Wl,--end-group)
        message(STATUS "LLVM-21: linking system static libs via ${LLVM_CONFIG_21}")
    else()
        execute_process(COMMAND "${LLVM_CONFIG_21}" --libdir OUTPUT_VARIABLE _llvm21_libdir OUTPUT_STRIP_TRAILING_WHITESPACE)
        list(APPEND LLVM21_LINK_LIBS "-L${_llvm21_libdir}" -lLLVM)
        message(STATUS "LLVM-21: linking system shared lib via ${LLVM_CONFIG_21}")
    endif()
else()
    if(NOT DEFINED LLVM21_DIR OR "${LLVM21_DIR}" STREQUAL "")
        set(LLVM21_DIR "${REPO_ROOT}/third_party/prebuilts/llvm-21")
    endif()
    set(LLVM21_INC_DIR "${LLVM21_DIR}/include")
    file(GLOB LLVM21_STATIC_LIBS "${LLVM21_DIR}/lib/*.a")
    list(SORT LLVM21_STATIC_LIBS)
    if(NOT EXISTS "${LLVM21_INC_DIR}/llvm/IR/Module.h" OR NOT LLVM21_STATIC_LIBS)
        message(FATAL_ERROR
            "LLVM-21 headers/libs not found at ${LLVM21_DIR}. "
            "Ensure third_party/prebuilts/llvm-21 is extracted or pass -DLLVM21_DIR=...")
    endif()
    list(APPEND LLVM21_LINK_LIBS -Wl,--start-group ${LLVM21_STATIC_LIBS} -Wl,--end-group)
    message(STATUS "LLVM-21: using pinned static prebuilt at ${LLVM21_DIR}")
endif()

find_library(LLVM21_ZLIB_LIB NAMES z libz.so.1)
find_library(LLVM21_ZSTD_LIB NAMES zstd libzstd.so.1)
set(LLVM21_SYS_LIBS ${CMAKE_DL_LIBS} pthread m)
if(LLVM21_ZLIB_LIB)
    list(APPEND LLVM21_SYS_LIBS "${LLVM21_ZLIB_LIB}")
endif()
if(LLVM21_ZSTD_LIB)
    list(APPEND LLVM21_SYS_LIBS "${LLVM21_ZSTD_LIB}")
endif()

add_subdirectory(mali-llvm)

# Shortcut: if a prebuilt ddk_google_r54p3_compiler is present under
# third_party/prebuilts/oracles/, stage it directly into build/oracles/
# instead of building the oracles submodule from scratch.
set(PREBUILT_R54_ORACLE "${REPO_ROOT}/third_party/prebuilts/oracles/ddk_google_r54p3_compiler")
if(EXISTS "${PREBUILT_R54_ORACLE}")
    message(STATUS "Using prebuilt ddk_google_r54p3_compiler: ${PREBUILT_R54_ORACLE}")
    file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/oracles")
    file(GLOB _prebuilt_oracle_files "${REPO_ROOT}/third_party/prebuilts/oracles/*")
    foreach(_oracle_file IN LISTS _prebuilt_oracle_files)
        get_filename_component(_oracle_name "${_oracle_file}" NAME)
        file(CREATE_LINK "${_oracle_file}" "${CMAKE_BINARY_DIR}/oracles/${_oracle_name}" SYMBOLIC)
    endforeach()
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/oracles/CMakeLists.txt")
    add_subdirectory(oracles)
else()
    message(WARNING "Neither ${PREBUILT_R54_ORACLE} nor oracles/CMakeLists.txt found; skipping oracles.")
endif()

find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(
        NAME diff_spirv_unit_tests
        COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${CMAKE_CURRENT_SOURCE_DIR}/tools/diff_spirv/tests -p "test_*.py" -v
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )
endif()
