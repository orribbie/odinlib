# Fetch Manifold's Odin host SDK (headers + static library) for one release.
#
# The files come from Manifold's public repository at a pinned commit and are
# checked against the SHA-256 in src/odinlib/sdk_manifest.json, so a build uses
# exactly the files listed there. Nothing from Manifold is stored in this
# repository. Downloads are cached in
#   $ODINLIB_SDK_CACHE, or ${XDG_CACHE_HOME:-~/.cache}/odinlib/sdk
# so rebuilding does not need the network again.

if(NOT ODINLIB_SDK_CACHE)
  if(DEFINED ENV{ODINLIB_SDK_CACHE})
    set(ODINLIB_SDK_CACHE "$ENV{ODINLIB_SDK_CACHE}")
  elseif(DEFINED ENV{XDG_CACHE_HOME})
    set(ODINLIB_SDK_CACHE "$ENV{XDG_CACHE_HOME}/odinlib/sdk")
  elseif(DEFINED ENV{HOME})
    set(ODINLIB_SDK_CACHE "$ENV{HOME}/.cache/odinlib/sdk")
  else()
    set(ODINLIB_SDK_CACHE "${CMAKE_BINARY_DIR}/sdk")
  endif()
endif()

# Host architecture -> file name of Manifold's static library.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  set(ODINLIB_SDK_LIB "lib/liblydHostApi_arm.a")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  set(ODINLIB_SDK_LIB "lib/liblydHostApi_amd.a")
else()
  message(FATAL_ERROR "odinlib: Manifold provides the Odin SDK for aarch64 and x86_64 only, "
                      "not '${CMAKE_SYSTEM_PROCESSOR}'.")
endif()

# odinlib_fetch_file(<url> <sha256> <destination>)
function(odinlib_fetch_file url sha256 dest)
  if(EXISTS "${dest}")
    file(SHA256 "${dest}" have)
    if(have STREQUAL sha256)
      return()
    endif()
    message(STATUS "odinlib: cached ${dest} does not match its checksum; downloading it again")
  endif()
  get_filename_component(dir "${dest}" DIRECTORY)
  file(MAKE_DIRECTORY "${dir}")
  set(last_error "")
  foreach(attempt RANGE 1 3)
    file(DOWNLOAD "${url}" "${dest}.part" STATUS status TLS_VERIFY ON TIMEOUT 120)
    list(GET status 0 code)
    list(GET status 1 text)
    if(code EQUAL 0)
      file(SHA256 "${dest}.part" got)
      if(got STREQUAL sha256)
        file(RENAME "${dest}.part" "${dest}")
        return()
      endif()
      set(last_error "checksum mismatch (expected ${sha256}, got ${got})")
    else()
      set(last_error "${text}")
    endif()
    file(REMOVE "${dest}.part")
  endforeach()
  message(FATAL_ERROR
    "odinlib: could not download ${url}\n  ${last_error}\n"
    "Building needs internet access to fetch Manifold's Odin SDK. To build offline, copy "
    "the folder ${ODINLIB_SDK_CACHE} from a machine that has built odinlib before, or set "
    "ODINLIB_SDK_CACHE to it.")
endfunction()

# odinlib_fetch_sdk(<index in the manifest> <out: directory>)
function(odinlib_fetch_sdk index out_dir)
  file(READ "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/odinlib/sdk_manifest.json" manifest)
  string(JSON id GET "${manifest}" sdks ${index} id)
  string(JSON commit GET "${manifest}" sdks ${index} commit)
  string(JSON repo GET "${manifest}" repository)
  string(REPLACE "https://github.com/" "https://raw.githubusercontent.com/" raw "${repo}")
  set(dir "${ODINLIB_SDK_CACHE}/${id}")
  foreach(file "include/lidar_api.h" "include/lidar_api_type.h" "${ODINLIB_SDK_LIB}")
    string(JSON sha GET "${manifest}" sdks ${index} sha256 "${file}")
    odinlib_fetch_file("${raw}/${commit}/${file}" "${sha}" "${dir}/${file}")
  endforeach()
  set(${out_dir} "${dir}" PARENT_SCOPE)
endfunction()
