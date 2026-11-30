cmake_minimum_required(VERSION 3.19)
project(odinlib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)

# The Odin SDK library is static and needs libusb-1.0.
find_library(ODINLIB_USB NAMES usb-1.0 HINTS "$ENV{CONDA_PREFIX}/lib")
if(NOT ODINLIB_USB)
  message(FATAL_ERROR
    "libusb-1.0 was not found.\n"
    "  Ubuntu/Debian:  sudo apt-get install -y libusb-1.0-0-dev\n"
    "  conda:          conda install -c conda-forge libusb")
endif()

include(cmake/OdinSdk.cmake)

# Which SDK releases to build. Default: all in the manifest. Narrow it with
#   ODINLIB_SDKS="0.12.0;0.14.5" pip install .
if(NOT ODINLIB_SDKS AND DEFINED ENV{ODINLIB_SDKS})
  set(ODINLIB_SDKS "$ENV{ODINLIB_SDKS}")
endif()
string(REPLACE "," ";" ODINLIB_SDKS "${ODINLIB_SDKS}")

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/odinlib/sdk_manifest.json" ODINLIB_MANIFEST)
string(JSON ODINLIB_COUNT LENGTH "${ODINLIB_MANIFEST}" sdks)
math(EXPR ODINLIB_LAST "${ODINLIB_COUNT} - 1")

set(ODINLIB_BUILT "")
foreach(index RANGE ${ODINLIB_LAST})
  string(JSON id GET "${ODINLIB_MANIFEST}" sdks ${index} id)
  if(ODINLIB_SDKS)
    list(FIND ODINLIB_SDKS "${id}" selected)
    if(selected EQUAL -1)
      continue()
    endif()
  endif()

  odinlib_fetch_sdk(${index} sdk_dir)
  string(REPLACE "." "_" ident "${id}")
  set(ODINLIB_MODULE "_sdk_${ident}")
  set(ODINLIB_SDK_ID "${id}")
  set(source "${CMAKE_CURRENT_BINARY_DIR}/generated/${ODINLIB_MODULE}.cpp")
  configure_file(cpp/module.cpp.in "${source}" @ONLY)

  pybind11_add_module(${ODINLIB_MODULE} MODULE "${source}")
  target_include_directories(${ODINLIB_MODULE} PRIVATE
    "${sdk_dir}/include" "${CMAKE_CURRENT_SOURCE_DIR}/cpp")
  target_link_libraries(${ODINLIB_MODULE} PRIVATE
    "${sdk_dir}/${ODINLIB_SDK_LIB}" "${ODINLIB_USB}" Threads::Threads ${CMAKE_DL_LIBS} rt m)
  # Keep the SDK's own symbols inside the module, so two SDK releases can sit
  # in one process without one's code calling into the other's. --wrap: see
  # __wrap___cxa_atexit in cpp/odin_bridge.hpp.
  target_link_options(${ODINLIB_MODULE} PRIVATE
    "LINKER:--exclude-libs,ALL" "LINKER:--wrap=__cxa_atexit")
  install(TARGETS ${ODINLIB_MODULE} LIBRARY DESTINATION odinlib)
  list(APPEND ODINLIB_BUILT "${id}")
endforeach()

if(NOT ODINLIB_BUILT)
  message(FATAL_ERROR "No SDK release selected. ODINLIB_SDKS='${ODINLIB_SDKS}' matches none of "
                      "the ids in src/odinlib/sdk_manifest.json.")
endif()
list(JOIN ODINLIB_BUILT ", " ODINLIB_BUILT_TEXT)
message(STATUS "odinlib: building for Odin SDK releases ${ODINLIB_BUILT_TEXT}")
