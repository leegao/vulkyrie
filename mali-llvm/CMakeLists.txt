cmake_minimum_required(VERSION 3.16)
project(mali-llvm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/llvm_compat
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mali
    ${CMAKE_CURRENT_SOURCE_DIR}/include/valhall
    ${CMAKE_CURRENT_SOURCE_DIR}/include/cmpbe
)

set(MALI_SOURCES
    src/CmpbeLIRPasses.cpp
    src/DummyModulePassNewPM.cpp
    src/MaliLegacyPasses.cpp
    src/StaticPassManager.cpp
    src/ValhallMachinePasses.cpp
    src/ValhallStaticPipelines.cpp
    tools/mali_valhall_opt.cpp
)

add_executable(mali-valhall-opt ${MALI_SOURCES})
target_compile_options(mali-valhall-opt PRIVATE -Wall -Wextra -O2)
target_link_libraries(mali-valhall-opt PRIVATE pthread)

# Clean target for 4-layer pass-by-pass differential bisection
add_executable(mali-pass-bisect tools/mali_pass_bisect.cpp)
target_compile_options(mali-pass-bisect PRIVATE -Wall -Wextra -O2)

option(USE_SYSTEM_LLVM "Use system LLVM 15 headers" OFF)
if(USE_SYSTEM_LLVM)
    find_package(LLVM 15 REQUIRED CONFIG)
    target_compile_definitions(mali-valhall-opt PRIVATE USE_SYSTEM_LLVM=1)
    target_include_directories(mali-valhall-opt PRIVATE ${LLVM_INCLUDE_DIRS})
    target_link_libraries(mali-valhall-opt PRIVATE ${LLVM_LIBRARIES})
endif()

install(TARGETS mali-valhall-opt mali-pass-bisect DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/mali-llvm FILES_MATCHING PATTERN "*.h")
