set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR armv7-a)

set(CMAKE_TRY_COMPILE_PLATFORM_VARIABLES
    ARM_GNU_TRIPLE
    ARM_TOOLCHAIN_PREFIX
    ARM_GCC_ROOT
    ARM_SYSROOT)

set(ARM_GNU_TRIPLE "arm-linux-gnueabihf" CACHE STRING
    "GNU target triple (e.g. arm-linux-gnueabihf or arm-none-linux-gnueabihf)")
set(ARM_TOOLCHAIN_PREFIX "" CACHE STRING
    "Optional compiler prefix, e.g. /path/to/bin/arm-none-linux-gnueabihf-")
set(ARM_GCC_ROOT "" CACHE PATH
    "Optional root directory of the ARM GCC toolchain")
set(ARM_SYSROOT "" CACHE PATH
    "Optional sysroot path for the ARM cross toolchain")

if(NOT ARM_TOOLCHAIN_PREFIX AND DEFINED ENV{CROSS_COMPILE})
    set(ARM_TOOLCHAIN_PREFIX "$ENV{CROSS_COMPILE}" CACHE STRING
        "Optional compiler prefix" FORCE)
endif()
if(NOT ARM_GCC_ROOT AND DEFINED ENV{ARM_GCC_ROOT})
    set(ARM_GCC_ROOT "$ENV{ARM_GCC_ROOT}" CACHE PATH
        "Optional root directory of the ARM GCC toolchain" FORCE)
endif()

if(ARM_TOOLCHAIN_PREFIX)
    set(CMAKE_C_COMPILER "${ARM_TOOLCHAIN_PREFIX}gcc")
    set(CMAKE_CXX_COMPILER "${ARM_TOOLCHAIN_PREFIX}g++")
elseif(ARM_GCC_ROOT)
    set(CMAKE_C_COMPILER "${ARM_GCC_ROOT}/bin/${ARM_GNU_TRIPLE}-gcc")
    set(CMAKE_CXX_COMPILER "${ARM_GCC_ROOT}/bin/${ARM_GNU_TRIPLE}-g++")
else()
    set(CMAKE_C_COMPILER "${ARM_GNU_TRIPLE}-gcc")
    set(CMAKE_CXX_COMPILER "${ARM_GNU_TRIPLE}-g++")
endif()

if(ARM_SYSROOT)
    set(CMAKE_SYSROOT "${ARM_SYSROOT}")
endif()

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
