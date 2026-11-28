cmake_minimum_required(VERSION 3.16)
project(mali_valhall_compiler LANGUAGES C CXX)

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ----------------------------------------------------------------------------
# Vulkan Headers: use system headers if installed, else third_party/vulkan/
# ----------------------------------------------------------------------------
find_path(VULKAN_INCLUDE_DIR NAMES vulkan/vulkan.h)
if(VULKAN_INCLUDE_DIR)
    message(STATUS "Using system Vulkan headers: ${VULKAN_INCLUDE_DIR}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan/include/vulkan/vulkan.h")
    set(VULKAN_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan/include")
    message(STATUS "Using bundled Vulkan headers: ${VULKAN_INCLUDE_DIR}")
else()
    message(FATAL_ERROR "Vulkan headers not found on host or in third_party/vulkan/include")
endif()

# ----------------------------------------------------------------------------
# LLVM-21 Discovery:
#   1. If llvm-config-21 exists on host, link directly against system static libs
#   2. Otherwise hardcode to $REPO_ROOT/third_party/prebuilts/llvm-21
#      (with secondary fallback to third_party/prebuilts/llvm-21)
# ----------------------------------------------------------------------------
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
        message(STATUS "bionic2llvm: linking system static LLVM-21 via ${LLVM_CONFIG_21}")
    else()
        execute_process(COMMAND "${LLVM_CONFIG_21}" --libdir OUTPUT_VARIABLE _llvm21_libdir OUTPUT_STRIP_TRAILING_WHITESPACE)
        list(APPEND LLVM21_LINK_LIBS "-L${_llvm21_libdir}" -lLLVM)
        message(STATUS "bionic2llvm: linking system LLVM-21 via ${LLVM_CONFIG_21}")
    endif()
else()
    if(NOT DEFINED LLVM21_DIR OR "${LLVM21_DIR}" STREQUAL "")
        if(EXISTS "${REPO_ROOT}/third_part/prebuilts/llvm-21/include/llvm-c/Core.h")
            set(LLVM21_DIR "${REPO_ROOT}/third_part/prebuilts/llvm-21")
        elseif(EXISTS "${REPO_ROOT}/third_party/prebuilts/llvm-21/include/llvm-c/Core.h")
            set(LLVM21_DIR "${REPO_ROOT}/third_party/prebuilts/llvm-21")
        else()
            set(LLVM21_DIR "${REPO_ROOT}/third_part/prebuilts/llvm-21")
        endif()
    endif()
    set(LLVM21_INC_DIR "${LLVM21_DIR}/include")
    file(GLOB LLVM21_STATIC_LIBS "${LLVM21_DIR}/lib/*.a")
    list(SORT LLVM21_STATIC_LIBS)
    if(LLVM21_STATIC_LIBS)
        list(APPEND LLVM21_LINK_LIBS -Wl,--start-group ${LLVM21_STATIC_LIBS} -Wl,--end-group)
        message(STATUS "bionic2llvm: using pinned static LLVM-21 at ${LLVM21_DIR}")
    else()
        message(WARNING "LLVM-21 static libs not found at ${LLVM21_DIR}; pass -DLLVM21_DIR=... to build bionic2llvm/panthor_r54p3_oracle")
    endif()
endif()

add_subdirectory(mali-llvm)
add_subdirectory(oracles)
