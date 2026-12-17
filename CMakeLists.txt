cmake_minimum_required(VERSION 3.20)
project(neudecide_cpp VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NEUDECIDE_ENABLE_ARCH_FLAGS "Enable architecture-specific optimization flags" ON)
option(NEUDECIDE_BUILD_CLI         "Build the neudecide_cli executable" ON)

find_package(Threads REQUIRED)

# Target architecture flags (Linux x86_64, arm64/aarch64, arm32/armv7-a NEON hard-float)
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _PROC)
set(NEUDECIDE_OPT_FLAG "$<$<NOT:$<CONFIG:Debug>>:-O3>")
set(NEUDECIDE_ARCH_FLAGS "${NEUDECIDE_OPT_FLAG}")
if(NEUDECIDE_ENABLE_ARCH_FLAGS AND NOT CMAKE_CXX_FLAGS MATCHES "-march=")
    if(_PROC MATCHES "^(arm|armv7|armv7l|armv7-a|arm32)")
        list(APPEND NEUDECIDE_ARCH_FLAGS -march=armv7-a -mfpu=neon -mfloat-abi=hard -Wno-psabi)
    endif()
endif()

# Paths to ONNX Runtime (>= 1.23.2) headers and shared library
set(ORT_INCLUDE_DIR "" CACHE PATH "Directory containing onnxruntime_c_api.h and onnxruntime_cxx_api.h")
set(ORT_LIB_PATH "" CACHE FILEPATH "Path to libonnxruntime shared library")

if(NOT ORT_INCLUDE_DIR)
    foreach(_inc IN ITEMS
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime"
        "/usr/local/include/onnxruntime/core/session"
        "/usr/include/onnxruntime/core/session"
        "/usr/local/include/onnxruntime"
        "/usr/include/onnxruntime"
    )
        if(EXISTS "${_inc}/onnxruntime_cxx_api.h")
            set(ORT_INCLUDE_DIR "${_inc}" CACHE PATH "" FORCE)
            break()
        endif()
    endforeach()
endif()

if(NOT ORT_LIB_PATH AND NOT CMAKE_CROSSCOMPILING)
    foreach(_lib IN ITEMS
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/lib/libonnxruntime.so"
    )
        if(EXISTS "${_lib}")
            set(ORT_LIB_PATH "${_lib}" CACHE FILEPATH "" FORCE)
            break()
        endif()
    endforeach()
endif()

if(NOT ORT_LIB_PATH)
    find_library(ORT_LIB_PATH NAMES onnxruntime)
endif()

if(NOT EXISTS "${ORT_INCLUDE_DIR}/onnxruntime_cxx_api.h")
    message(FATAL_ERROR
        "ONNX Runtime headers not found (checked '${ORT_INCLUDE_DIR}'). "
        "Pass -DORT_INCLUDE_DIR=/path/to/onnxruntime/include (requires ONNX Runtime >= 1.23.2).")
endif()

if(NOT ORT_LIB_PATH OR NOT EXISTS "${ORT_LIB_PATH}")
    message(FATAL_ERROR
        "libonnxruntime.so not found for ${CMAKE_SYSTEM_PROCESSOR}. "
        "Pass -DORT_LIB_PATH=/path/to/libonnxruntime.so (requires ONNX Runtime >= 1.23.2).")
endif()

get_filename_component(ORT_LIB_DIR "${ORT_LIB_PATH}" DIRECTORY)
message(STATUS "neudecide_cpp target: ${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS "  ORT_INCLUDE_DIR: ${ORT_INCLUDE_DIR}")
message(STATUS "  ORT_LIB_PATH   : ${ORT_LIB_PATH}")

set(NEUDECIDE_SOURCES
    src/audio.cpp
    src/tokenizer.cpp
    src/ort_runtime.cpp
    src/selector.cpp
    src/neudecide.cpp
)

add_library(neudecide STATIC ${NEUDECIDE_SOURCES})
add_library(neudecide::neudecide ALIAS neudecide)

set_target_properties(neudecide PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(neudecide
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
        ${ORT_INCLUDE_DIR}
)

target_compile_options(neudecide PRIVATE ${NEUDECIDE_ARCH_FLAGS} -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(neudecide PUBLIC "${ORT_LIB_PATH}" Threads::Threads m)

if(NEUDECIDE_BUILD_CLI)
    add_executable(neudecide_cli src/main.cpp)
    target_include_directories(neudecide_cli PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    )
    target_compile_options(neudecide_cli PRIVATE ${NEUDECIDE_ARCH_FLAGS} -Wall -Wextra)
    target_link_libraries(neudecide_cli PRIVATE neudecide)

    if(CMAKE_CROSSCOMPILING)
        set_target_properties(neudecide_cli PROPERTIES
            BUILD_WITH_INSTALL_RPATH ON
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN"
        )
    else()
        if(EXISTS "${ORT_LIB_PATH}")
            file(CREATE_LINK "${ORT_LIB_PATH}" "${CMAKE_CURRENT_BINARY_DIR}/libonnxruntime.so.1" SYMBOLIC)
        endif()
        set_target_properties(neudecide_cli PROPERTIES
            BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR};${ORT_LIB_DIR};$ORIGIN"
            INSTALL_RPATH "$ORIGIN"
        )
    endif()
endif()

include(CTest)
if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
    if(EXISTS "${ORT_LIB_PATH}" AND NOT EXISTS "${CMAKE_CURRENT_BINARY_DIR}/libonnxruntime.so.1")
        file(CREATE_LINK "${ORT_LIB_PATH}" "${CMAKE_CURRENT_BINARY_DIR}/libonnxruntime.so.1" SYMBOLIC)
    endif()

    add_executable(neudecide_unit_tests tests/unit_tests.cpp)
    target_include_directories(neudecide_unit_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    )
    target_compile_options(neudecide_unit_tests PRIVATE ${NEUDECIDE_ARCH_FLAGS} -Wall -Wextra)
    target_link_libraries(neudecide_unit_tests PRIVATE neudecide)
    set_target_properties(neudecide_unit_tests PROPERTIES
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR};${ORT_LIB_DIR};$ORIGIN"
    )
    add_test(
        NAME unit_tests
        COMMAND neudecide_unit_tests "${CMAKE_CURRENT_SOURCE_DIR}/examples"
    )
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS neudecide
    EXPORT neudecideTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
if(NEUDECIDE_BUILD_CLI)
    install(TARGETS neudecide_cli
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(EXPORT neudecideTargets
    FILE neudecideTargets.cmake
    NAMESPACE neudecide::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/neudecide
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/neudecideConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/neudecideConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/neudecide
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/neudecideConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/neudecideConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/neudecideConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/neudecide
)
