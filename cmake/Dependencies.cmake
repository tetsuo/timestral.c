include(FetchContent)
find_package(Threads REQUIRED)

# Compile the reader into Timestral, without yyjson's build/install targets.
FetchContent_Declare(yyjson
  URL https://codeload.github.com/ibireme/yyjson/tar.gz/refs/tags/0.12.0
  URL_HASH SHA256=b16246f617b2a136c78d73e5e2647c6f1de1313e46678062985bdcf1f40bb75d
  SOURCE_SUBDIR src)
FetchContent_MakeAvailable(yyjson)

# Both Timestral libraries use the static CPU archive, even if a parent
# project builds shared libraries. Keep the dependency's options local.
function(timestral_load_nn)
  set(BUILD_SHARED_LIBS OFF)
  if(TIMESTRAL_NN_FROM_SOURCE OR TIMESTRAL_SCALAR OR NOT TIMESTRAL_USE_BLAS
      OR TIMESTRAL_SANITIZE OR FETCHCONTENT_SOURCE_DIR_NN)
    if(FETCHCONTENT_SOURCE_DIR_NN_CPU)
      message(FATAL_ERROR "A prebuilt nn_cpu package cannot be used with a libnn source build")
    endif()
    FetchContent_Declare(nn
      URL https://codeload.github.com/tetsuo/nn/tar.gz/17a6a880076682b266837eda0901748501727fda
      URL_HASH SHA256=df323a932fe085bc434058c31680c57ca952f8dbc47185711427deb6e0d04a01
      SOURCE_SUBDIR include)
    FetchContent_MakeAvailable(nn)
    set(NN_CPU ON)
    set(NN_MLX OFF)
    set(NN_CUDA OFF)
    set(NN_SCALAR ${TIMESTRAL_SCALAR})
    set(NN_USE_BLAS ${TIMESTRAL_USE_BLAS})
    set(NN_ARCH_FLAGS "" CACHE STRING "Optional CPU flags for libnn source builds")
    # Exclude upstream install rules. Only the matching archive and license
    # are installed alongside Timestral, not a second system libnn package.
    add_subdirectory("${nn_SOURCE_DIR}" "${nn_BINARY_DIR}" EXCLUDE_FROM_ALL)
    get_target_property(defs nn COMPILE_DEFINITIONS)
    if((TIMESTRAL_SCALAR AND NOT "NN_SCALAR" IN_LIST defs) OR
        (NOT TIMESTRAL_SCALAR AND "NN_SCALAR" IN_LIST defs))
      message(FATAL_ERROR "libnn scalar configuration does not match TIMESTRAL_SCALAR")
    endif()
    if((TIMESTRAL_USE_BLAS AND NOT "USE_BLAS" IN_LIST defs) OR
        (NOT TIMESTRAL_USE_BLAS AND "USE_BLAS" IN_LIST defs))
      message(FATAL_ERROR "libnn BLAS configuration does not match TIMESTRAL_USE_BLAS")
    endif()
    set(nn_license "${nn_SOURCE_DIR}/LICENSE")
    message(STATUS "Timestral: building CPU libnn from ${nn_SOURCE_DIR}")
  else()
    if(NN_ARCH_FLAGS)
      message(FATAL_ERROR "NN_ARCH_FLAGS requires -DTIMESTRAL_NN_FROM_SOURCE=ON")
    endif()
    string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" arch)
    if(APPLE AND CMAKE_OSX_ARCHITECTURES)
      set(arch "${CMAKE_OSX_ARCHITECTURES}")
    endif()
    set(arm "^(arm64|aarch64)$")
    if(CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND arch MATCHES "${arm}")
      if(CMAKE_OSX_DEPLOYMENT_TARGET AND CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS 14)
        message(FATAL_ERROR "Prebuilt libnn requires macOS 14+. Use -DTIMESTRAL_NN_FROM_SOURCE=ON")
      endif()
      set(platform macos-arm64)
      set(sha 4c1b1ad6786bef730a98b0b89950cf58b0398653b0b897810439d2a53b779ad5)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND arch MATCHES "${arm}")
      set(platform linux-arm64)
      set(sha f225456a97b060d31c7f0713f9efc6809f1a49f7cb54a74caebcc9bc091293e2)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND arch MATCHES "^(x86_64|amd64)$")
      set(platform linux-x86_64)
      set(sha a2c62d38ca3863dc700994ec55925d52208fe0e4eb6712792962080581cb72d5)
    else()
      message(FATAL_ERROR "No libnn CPU package for ${CMAKE_SYSTEM_NAME}/${arch}. Use -DTIMESTRAL_NN_FROM_SOURCE=ON")
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      # Both official Linux archives reference glibc's __isoc23_* symbols.
      include(CheckCSourceCompiles)
      check_c_source_compiles([=[
        #include <features.h>
        #if !__GLIBC_PREREQ(2, 38)
        #error glibc 2.38 required
        #endif
        int main(void) { return 0; }
      ]=] TIMESTRAL_HAS_GLIBC_238)
      if(NOT TIMESTRAL_HAS_GLIBC_238)
        message(FATAL_ERROR "Prebuilt libnn requires glibc 2.38+. Use -DTIMESTRAL_NN_FROM_SOURCE=ON")
      endif()
    endif()
    message(STATUS "Timestral: prebuilt libnn 1.0.0 (${platform} CPU)")
    FetchContent_Declare(nn_cpu
      URL https://github.com/tetsuo/nn/releases/download/v1.0.0/nn-1.0.0-${platform}-cpu.tar.gz
      URL_HASH SHA256=${sha})
    FetchContent_MakeAvailable(nn_cpu)
    set(nn_DIR "${nn_cpu_SOURCE_DIR}/lib/cmake/nn")
    find_package(nn 1.0.0 EXACT CONFIG REQUIRED NO_DEFAULT_PATH)
    set(nn_license "${nn_cpu_SOURCE_DIR}/share/licenses/nn/LICENSE")
  endif()
  get_target_property(linkage nn::nn TYPE)
  if(NOT linkage STREQUAL "STATIC_LIBRARY")
    message(FATAL_ERROR "Timestral requires static libnn CPU kernels")
  endif()
  set(timestral_nn_license "${nn_license}" PARENT_SCOPE)
endfunction()

timestral_load_nn()
