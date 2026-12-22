cmake_minimum_required(VERSION 3.24)
# GPU code for Volta (sm_70), RTX 30 (sm_86), RTX 40 (sm_89), RTX 50 (sm_120) and RTX Spark / GB10 (sm_121). To build one
# architecture, pass e.g. -DCMAKE_CUDA_ARCHITECTURES=70 (or 86, 89, 120, 121).
# On an Arm64 (aarch64) Linux host the only NVIDIA RTX GPU is the integrated one of the RTX Spark / DGX Spark (GB10, N1X,
# compute capability 12.1), so the default there is sm_121 alone.
# For AMD Radeon RDNA 3 / RDNA 4 (ROCm HIP, Wave32), pass -DYSKN_HIP=ON (no NVIDIA CUDA Toolkit required).
option(YSKN_HIP "Build full engine library with AMD ROCm HIP for Radeon RDNA 3/4 (gfx1100;gfx1201)" OFF)
option(YSKN_INK2_HOST_ONLY "Build Windows CPU-only Inkling-2 host emulator library (yskn_inkling2_host) without CUDA or ROCm" OFF)
option(YSKN_BUILD_SANITIZER_TESTS "Build CPU-only ASan/LSan lifecycle fault-injection tests (no libcudart)" OFF)
option(YSKN_WITH_QWEN4 "Build the Qwen4-35B-A3B engine library (yskn_qwen4.dll / libyskn_qwen4.so)" OFF)
option(YSKN_BUILD_INK2 "Build unified cuBLAS-free Inkling-2 library (yskn_inkling2.dll / libyskn_inkling2.so)" OFF)
option(YSKN_WITH_GLM "Build the Muse Glimmer 1.5 30B engine library (yskn_glimmer.dll / libyskn_glimmer.so)" OFF)
option(YSKN_HIP_INK2 "Build standalone Inkling-2 library (libyskn_inkling2.so) with AMD ROCm HIP when YSKN_HIP=ON" OFF)
option(YSKN_WITH_INK2 "Retired legacy option (Inkling-2 is now unified in the cuBLAS-free yskn_inkling2 target)" OFF)
if(YSKN_WITH_INK2)
  message(FATAL_ERROR
    "YSKN_WITH_INK2 has been retired: Inkling-2 is now unified in the cuBLAS-free yskn_inkling2 target.\n"
    "  - NVIDIA CUDA (Windows / Linux): configure with -DYSKN_BUILD_INK2=ON\n"
    "  - AMD ROCm HIP (Linux):          configure with -DYSKN_HIP=ON -DYSKN_HIP_INK2=ON\n"
    "  - Windows CPU host emulator:     configure with -DYSKN_INK2_HOST_ONLY=ON")
endif()
set(_yskn_rocm_default "/opt/rocm")
if(YSKN_HIP AND NOT DEFINED ROCM_ROOT)
  if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "" AND EXISTS "$ENV{ROCM_PATH}")
    set(_yskn_rocm_default "$ENV{ROCM_PATH}")
  elseif(NOT EXISTS "/opt/rocm")
    find_program(_YSKN_ROCM_SDK NAMES rocm-sdk)
    if(_YSKN_ROCM_SDK)
      execute_process(
        COMMAND "${_YSKN_ROCM_SDK}" path --root
        OUTPUT_VARIABLE _yskn_rocm_sdk_root
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE _yskn_rocm_sdk_rc
      )
      if(_yskn_rocm_sdk_rc EQUAL 0 AND NOT "${_yskn_rocm_sdk_root}" STREQUAL "" AND EXISTS "${_yskn_rocm_sdk_root}")
        set(_yskn_rocm_default "${_yskn_rocm_sdk_root}")
      endif()
    endif()
  endif()
endif()
set(ROCM_ROOT "${_yskn_rocm_default}" CACHE PATH "ROCm installation root when YSKN_HIP=ON")
set(YSKN_HIP_ARCHITECTURES "gfx1100;gfx1101;gfx1102;gfx1200;gfx1201" CACHE STRING "AMD ROCm GPU architectures when YSKN_HIP=ON")

set(_yskn_sanitizer_only OFF)
if(YSKN_BUILD_SANITIZER_TESTS AND NOT YSKN_WITH_QWEN4 AND NOT YSKN_BUILD_INK2 AND NOT YSKN_HIP_INK2 AND NOT YSKN_HIP AND NOT YSKN_INK2_HOST_ONLY)
  set(_yskn_sanitizer_only ON)
endif()

if(_yskn_sanitizer_only)
  project(yasakani_engine LANGUAGES CXX)
elseif(YSKN_INK2_HOST_ONLY)
  if(NOT WIN32)
    message(FATAL_ERROR "YSKN_INK2_HOST_ONLY uses the Windows Fiber CPU emulator (src/inkling2/ink2_emu.cpp) and is supported on Windows only.")
  endif()
  if(YSKN_HIP)
    message(FATAL_ERROR "YSKN_INK2_HOST_ONLY cannot be combined with YSKN_HIP=ON.")
  endif()
  project(yasakani_engine LANGUAGES CXX)
elseif(YSKN_HIP)
  message(STATUS "YSKN_HIP: ROCM_ROOT=${ROCM_ROOT}")
  if(NOT DEFINED CMAKE_CXX_COMPILER)
    # Prefer ROCm's clang++ directly (avoids hipcc's rocminfo probe hang on headless/CI/cross-compile hosts).
    find_program(_YSKN_HIP_CXX NAMES clang++ hipcc
      HINTS "${ROCM_ROOT}/lib/llvm/bin" "${ROCM_ROOT}/llvm/bin" "${ROCM_ROOT}/bin" ENV ROCM_PATH
      PATH_SUFFIXES lib/llvm/bin llvm/bin bin)
    if(_YSKN_HIP_CXX)
      set(CMAKE_CXX_COMPILER "${_YSKN_HIP_CXX}" CACHE FILEPATH "HIP C++ compiler" FORCE)
    endif()
  endif()
  project(yasakani_engine LANGUAGES CXX)
else()
  if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(_yskn_default_archs "121")
  else()
    set(_yskn_default_archs "86-real;89-real;120")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${_yskn_default_archs}" CACHE STRING "CUDA architectures to build (supports 70, 86, 89, 120, 121)")
  project(yasakani_engine LANGUAGES CXX CUDA)
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT YSKN_HIP AND NOT YSKN_INK2_HOST_ONLY AND NOT _yskn_sanitizer_only)
  set(CMAKE_CUDA_STANDARD 17)
  foreach(arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(arch MATCHES "^([0-9]+)" AND CMAKE_MATCH_1 LESS 70)
      message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES contains ${arch}: the engine needs compute capability 7.0 or newer (70, 86, 89, 120, 121).")
    endif()
  endforeach()
  find_package(CUDAToolkit REQUIRED)
endif()

set(YSKN_MISTRAL5_CORE "" CACHE PATH "Optional Basalt v0.9.0 source tree for the Nano compute libraries")
if(YSKN_MISTRAL5_CORE)
  if(YSKN_HIP OR YSKN_INK2_HOST_ONLY OR _yskn_sanitizer_only OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "yskn_nano requires Linux CUDA")
  endif()
  enable_language(C)
  add_subdirectory(src/mistral5)
endif()

if(NOT YSKN_INK2_HOST_ONLY AND NOT _yskn_sanitizer_only)

set(YSKN_GPU_SRCS
  src/core/gpu_caps.cu
  src/core/steer_hook.cu
  src/gemma4_bdraft.cu
  src/gemma4_kernels.cu
  src/gpu_caps.cu
  src/lnord.cu
  src/misc_kernels.cu
  src/pfa.cu
  src/q35_atx_kvx.cu
  src/q35_atx_rotg4_ms.cu
  src/q35_bdraft.cu
  src/q35_g6.cu
  src/q35_kernels.cu
  src/q35_loop.cu
  src/q35_prefill.cu
  src/q35_sample.cu
  src/q35_sample_ms.cu
  src/q35_tp.cu
  src/repack.cu
)
set(YSKN_HOST_SRCS
  src/c_api.cpp
  src/devmem.cpp
  src/engine35.cpp
  src/engine_gemma4.cpp
  src/loader.cpp
  src/specx.cpp
  src/v2/v2_capi.cpp
)

add_library(yskn SHARED ${YSKN_GPU_SRCS} ${YSKN_HOST_SRCS})
target_include_directories(yskn PRIVATE src include third_party)
target_compile_definitions(yskn PRIVATE YSKN_BUILD KVX_ROTG4=1 NOMINMAX _CRT_SECURE_NO_WARNINGS)

if(YSKN_HIP)
  target_include_directories(yskn BEFORE PRIVATE src/hip/compat)
  target_include_directories(yskn PRIVATE "${ROCM_ROOT}/include")
  target_compile_definitions(yskn PRIVATE __HIP_PLATFORM_AMD__=1 YSKN_HIP=1)
  # --rocm-path alone does not always resolve the ROCm device library (the amdgcn bitcode): on the Windows
  # ROCm SDK layout (ROCM_ROOT=_rocm_sdk_core) clang stops with "cannot find ROCm device library; provide
  # its path via '--rocm-path' or '--rocm-device-lib-path'". Pass the bitcode directory explicitly when it
  # exists, so the same CMakeLists builds against a Linux /opt/rocm and a Windows SDK layout alike.
  set(_YSKN_HIP_DEVLIB_FLAGS "")
  if(EXISTS "${ROCM_ROOT}/lib/llvm/amdgcn/bitcode")
    set(_YSKN_HIP_DEVLIB_FLAGS "--rocm-device-lib-path=${ROCM_ROOT}/lib/llvm/amdgcn/bitcode")
  endif()
  set(_HIP_ARCH_FLAGS "")
  set(_YSKN_HIP_ALL_GFX12 ON)
  foreach(arch IN LISTS YSKN_HIP_ARCHITECTURES)
    list(APPEND _HIP_ARCH_FLAGS "--offload-arch=${arch}")
    if(NOT arch MATCHES "^gfx120[01]$")
      set(_YSKN_HIP_ALL_GFX12 OFF)
    endif()
  endforeach()
  # RDNA 4 only (-DYSKN_HIP_ARCHITECTURES="gfx1201", or "gfx1200;gfx1201"): the Volta-path kernels are replaced by the versions in
  # src/hip/rdna4, written for 64 KiB of LDS per workgroup and the gfx12 WMMA register layout (tested on a Radeon AI PRO R9700).
  if(_YSKN_HIP_ALL_GFX12)
    target_compile_definitions(yskn PRIVATE YSKN_HIP_RDNA4=1)
    message(STATUS "YSKN_HIP: RDNA 4 kernels (src/hip/rdna4)")
  endif()
  set_source_files_properties(${YSKN_GPU_SRCS} PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;hip;--rocm-path=${ROCM_ROOT};${_YSKN_HIP_DEVLIB_FLAGS};-include;${CMAKE_SOURCE_DIR}/src/hip/compat/cuda_runtime.h;-O3;-ffp-contract=off;-Wno-unused-result;${_HIP_ARCH_FLAGS}"
  )
  set_source_files_properties(${YSKN_HOST_SRCS} PROPERTIES
    COMPILE_OPTIONS "-O3;-Wno-unused-result"
  )
  set_target_properties(yskn PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  target_link_directories(yskn PRIVATE "${ROCM_ROOT}/lib")
  target_link_libraries(yskn PRIVATE amdhip64)
  target_link_options(yskn PRIVATE "--rocm-path=${ROCM_ROOT}" --hip-link ${_HIP_ARCH_FLAGS} "-Wl,-rpath,${ROCM_ROOT}/lib")
elseif(MSVC)
  target_compile_options(yskn PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/utf-8;/bigobj;/O2;/d1trimfile:${CMAKE_SOURCE_DIR}/>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8;-Xcompiler=/bigobj;-Xcompiler=/d1trimfile:${CMAKE_SOURCE_DIR}/;-O3;--fmad=false>)
  set_target_properties(yskn PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
  )
  target_link_libraries(yskn PRIVATE CUDA::cudart)
else()
  # Same CUDA code generation as the MSVC build: --fmad=false keeps the output identical to the reference.
  target_compile_options(yskn PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false>)
  # build/bin/libyskn.so is one of the places the Python package looks, so --dll is not needed.
  set_target_properties(yskn PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  target_link_libraries(yskn PRIVATE CUDA::cudart)
endif()

# Qwen4-35B-A3B MoE engine library (`yskn_qwen4.dll` / `libyskn_qwen4.so`) + native Vision Tower (`q4_vision.cu`).
# Off by default so standard `yskn` builds are unchanged; enable with -DYSKN_WITH_QWEN4=ON.
# Supports NVIDIA CUDA (V100 sm_70 on CUDA 12.x, RTX 30/40/50 sm_86/89/120a) and AMD ROCm HIP (-DYSKN_HIP=ON).
option(YSKN_WITH_QWEN4 "Build the Qwen4-35B-A3B engine library (yskn_qwen4.dll / libyskn_qwen4.so)" OFF)
option(YSKN_QWEN4_CLI "Build the standalone qwen4_cli binary when YSKN_WITH_QWEN4=ON" OFF)
option(YSKN_Q4_FORCE_SM70_SIM "Force V100 sm_70 execution path for virtual-silicon verification" OFF)
option(YSKN_Q4_FORCE_AMD_SIM "Force AMD RDNA Wave32/64KiB-LDS portable execution path for virtual-silicon verification" OFF)
option(YSKN_Q4_EMBED_PTX "Embed compute_89 forward-compatibility PTX in yskn_qwen4" ON)
if(NOT YSKN_HIP)
  if(CUDAToolkit_VERSION_MAJOR LESS 13)
    if(CUDAToolkit_VERSION VERSION_LESS "12.8")
      set(_yskn_q4_default_archs "70;86;89")
    else()
      set(_yskn_q4_default_archs "70;86;89;120a")
    endif()
  else()
    # CUDA 13+ removed sm_70 (Volta) code generation; keep sm_86/89/120a default.
    set(_yskn_q4_default_archs "86;89;120a")
  endif()
  set(YSKN_Q4_CUDA_ARCHITECTURES "${_yskn_q4_default_archs}" CACHE STRING
      "CUDA SM architectures for yskn_qwen4 (70=Volta V100 on CUDA 12.x, 86=RTX 30, 89=RTX 40, 120a=RTX 50 Blackwell)")
endif()

if(YSKN_WITH_QWEN4)
  set(YSKN_Q4_GPU_SRCS
    src/qwen4/q4_logit_readout.cu
    src/qwen4/q4_linear_moe.cu
    src/qwen4/q4_hc_ple.cu
    src/qwen4/q4_gdn.cu
    src/qwen4/q4_qsa_rotg4.cu
    src/qwen4/q4_moe_turbo.cu
    src/qwen4/q4_moe_lnord.cu
    src/qwen4/q4_dense_turbo.cu
    src/qwen4/q4_lnord_dense.cu
    src/qwen4/q4_dflash2.cu
    src/qwen4/q4_steer.cu
    src/qwen4/q4_vision.cu
    src/qwen4/q4_loop.cu
  )
  set(YSKN_Q4_HOST_SRCS
    src/qwen4/engine_qwen4.cpp
  )
  set(YSKN_Q4_CORE_SRCS ${YSKN_Q4_GPU_SRCS} ${YSKN_Q4_HOST_SRCS})

  set(_YSKN_Q4_SIM_DEFS "")
  if(YSKN_Q4_FORCE_SM70_SIM AND YSKN_Q4_FORCE_AMD_SIM)
    message(WARNING "Both YSKN_Q4_FORCE_SM70_SIM and YSKN_Q4_FORCE_AMD_SIM are ON; AMD 64 KiB LDS guard takes precedence.")
  endif()
  if(YSKN_Q4_FORCE_SM70_SIM)
    list(APPEND _YSKN_Q4_SIM_DEFS YSKN_FORCE_SM70_PATH=1)
    message(STATUS "YSKN_WITH_QWEN4: Virtual-silicon V100 sm_70 path forced (YSKN_FORCE_SM70_PATH=1)")
  endif()
  if(YSKN_Q4_FORCE_AMD_SIM)
    list(APPEND _YSKN_Q4_SIM_DEFS YSKN_FORCE_AMD_SIM_PATH=1)
    message(STATUS "YSKN_WITH_QWEN4: Virtual-silicon AMD RDNA Wave32/64KiB-LDS path forced (YSKN_FORCE_AMD_SIM_PATH=1)")
  endif()

  add_library(q4_core OBJECT ${YSKN_Q4_CORE_SRCS})
  set_target_properties(q4_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(q4_core PUBLIC src/qwen4 include third_party)
  target_compile_definitions(q4_core PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS ${_YSKN_Q4_SIM_DEFS})

  if(YSKN_HIP)
    target_include_directories(q4_core BEFORE PUBLIC src/hip/compat)
    target_include_directories(q4_core PUBLIC "${ROCM_ROOT}/include")
    target_compile_definitions(q4_core PUBLIC __HIP_PLATFORM_AMD__=1 YSKN_HIP=1)
    set(_YSKN_Q4_RDNA4_INCLUDE "")
    set(_YSKN_Q4_RDNA4_FAST "")
    if(_YSKN_HIP_ALL_GFX12)
      # RDNA 4 (gfx1200/gfx1201): the sm_80 tensor-core kernels run on gfx12 WMMA (src/hip/qwen4/q4_hip.h,
      # src/hip/rdna4/rdna4_helpers.cuh) instead of the portable dp4a/FMA fallbacks.
      target_compile_definitions(q4_core PUBLIC YSKN_HIP_RDNA4=1)
      set(_YSKN_Q4_RDNA4_INCLUDE "-include;${CMAKE_SOURCE_DIR}/src/hip/qwen4/q4_hip.h")
      set(_YSKN_Q4_RDNA4_FAST "-ffast-math")
      message(STATUS "YSKN_WITH_QWEN4: RDNA 4 WMMA kernels (src/hip/qwen4)")
    endif()
    set_source_files_properties(${YSKN_Q4_GPU_SRCS} PROPERTIES
      LANGUAGE CXX
      COMPILE_OPTIONS "-x;hip;--rocm-path=${ROCM_ROOT};${_YSKN_HIP_DEVLIB_FLAGS};-include;${CMAKE_SOURCE_DIR}/src/hip/compat/cuda_runtime.h;${_YSKN_Q4_RDNA4_INCLUDE};-O3;${_YSKN_Q4_RDNA4_FAST};-Wno-unused-result;${_HIP_ARCH_FLAGS}"
    )
    if(_YSKN_HIP_ALL_GFX12)
      # The host engine picks its kernels from the compute capability that q4_hip.h reports, so it is compiled the same way.
      set_source_files_properties(${YSKN_Q4_HOST_SRCS} PROPERTIES
        LANGUAGE CXX
        COMPILE_OPTIONS "-x;hip;--rocm-path=${ROCM_ROOT};${_YSKN_HIP_DEVLIB_FLAGS};-include;${CMAKE_SOURCE_DIR}/src/hip/compat/cuda_runtime.h;${_YSKN_Q4_RDNA4_INCLUDE};-O3;-Wno-unused-result;${_HIP_ARCH_FLAGS}"
      )
    else()
      set_source_files_properties(${YSKN_Q4_HOST_SRCS} PROPERTIES
        COMPILE_OPTIONS "-O3;-Wno-unused-result"
      )
    endif()
    message(STATUS "YSKN_WITH_QWEN4: AMD ROCm HIP build (${YSKN_HIP_ARCHITECTURES})")
  else()
    set(YSKN_Q4_GENCODE_FLAGS "")
    set(_yskn_q4_has_pdl 0)
    set(_yskn_q4_arch_list "")
    foreach(_q4_arch IN LISTS YSKN_Q4_CUDA_ARCHITECTURES)
      string(REGEX REPLACE "-real$" "" _q4_clean "${_q4_arch}")
      if(_q4_clean MATCHES "^([0-9]+)" AND CMAKE_MATCH_1 LESS 70)
        message(FATAL_ERROR
          "YSKN_Q4_CUDA_ARCHITECTURES contains '${_q4_arch}': yskn_qwen4 requires compute capability 7.0 (Volta V100) or newer.")
      endif()
      if(_q4_clean MATCHES "^70" AND CUDAToolkit_VERSION_MAJOR GREATER_EQUAL 13)
        message(FATAL_ERROR
          "YSKN_Q4_CUDA_ARCHITECTURES contains '${_q4_arch}' (Volta V100 sm_70), but CUDA ${CUDAToolkit_VERSION} "
          "(CUDA 13+) removed sm_70 code generation.\n"
          "  - For native V100 sm_70 builds, configure with CUDA 12.x (e.g. -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DYSKN_Q4_CUDA_ARCHITECTURES=\"70\").\n"
          "  - For virtual-silicon V100 testing on CUDA 13+, keep -DYSKN_Q4_CUDA_ARCHITECTURES=\"86;89;120a\" and pass -DYSKN_Q4_FORCE_SM70_SIM=ON.")
      endif()
      if(_q4_clean STREQUAL "120")
        # Blackwell mma.sync.aligned.kind::mxf4nvf4 requires architecture-accelerated sm_120a.
        set(_q4_clean "120a")
      endif()
      if(_q4_clean MATCHES "^([0-9]+)" AND CMAKE_MATCH_1 GREATER_EQUAL 90)
        set(_yskn_q4_has_pdl 1)
      endif()
      list(APPEND _yskn_q4_arch_list "${_q4_clean}")
      list(APPEND YSKN_Q4_GENCODE_FLAGS "-gencode=arch=compute_${_q4_clean},code=sm_${_q4_clean}")
    endforeach()
    string(REPLACE ";" "," _yskn_q4_compiled_archs "${_yskn_q4_arch_list}")
    target_compile_definitions(q4_core PRIVATE
      YSKN_Q4_COMPILED_ARCHS="${_yskn_q4_compiled_archs}"
      YSKN_Q4_HAS_PDL=${_yskn_q4_has_pdl}
    )
    # Embed compute_89 PTX for forward JIT compatibility on Hopper (sm_90) and Spark (sm_121) unless opted out.
    if(YSKN_Q4_EMBED_PTX AND ("89" IN_LIST YSKN_Q4_CUDA_ARCHITECTURES OR "89-real" IN_LIST YSKN_Q4_CUDA_ARCHITECTURES))
      list(APPEND YSKN_Q4_GENCODE_FLAGS "-gencode=arch=compute_89,code=compute_89")
    endif()
    set_target_properties(q4_core PROPERTIES CUDA_ARCHITECTURES OFF)
    if(MSVC)
      target_compile_options(q4_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8;/O2;/bigobj;/d1trimfile:${CMAKE_SOURCE_DIR}/>
        $<$<COMPILE_LANGUAGE:CUDA>:${YSKN_Q4_GENCODE_FLAGS};-Xcompiler=/utf-8;-Xcompiler=/bigobj;-Xcompiler=/d1trimfile:${CMAKE_SOURCE_DIR}/;-O3;--use_fast_math>)
    else()
      target_compile_options(q4_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3>
        $<$<COMPILE_LANGUAGE:CUDA>:${YSKN_Q4_GENCODE_FLAGS};-O3;--use_fast_math>)
    endif()
    target_link_libraries(q4_core PUBLIC CUDA::cudart)
    message(STATUS "YSKN_WITH_QWEN4: NVIDIA CUDA ${CUDAToolkit_VERSION} build (archs=${YSKN_Q4_CUDA_ARCHITECTURES})")
    add_executable(test_q4_argmax EXCLUDE_FROM_ALL src/qwen4/tests/test_q4_argmax.cpp)
    target_link_libraries(test_q4_argmax PRIVATE q4_core)

    add_executable(test_q4_gdn_concurrent_scratch EXCLUDE_FROM_ALL
      src/qwen4/tests/test_q4_gdn_concurrent_scratch.cpp)
    target_link_libraries(test_q4_gdn_concurrent_scratch PRIVATE q4_core)
  endif()

  include(CTest)
  if(BUILD_TESTING)
    if(NOT YSKN_HIP)
      add_executable(test_q4_prefill_chunk src/qwen4/tests/test_q4_prefill_chunk.cpp)
      target_include_directories(test_q4_prefill_chunk PRIVATE src/qwen4)
      add_test(NAME q4_prefill_chunk COMMAND ${CMAKE_COMMAND} -E env --unset=YSKN_Q4_GDN_ALIGN_TAIL $<TARGET_FILE:test_q4_prefill_chunk>)
      add_test(NAME q4_prefill_chunk_aligned COMMAND test_q4_prefill_chunk aligned)
      set_tests_properties(q4_prefill_chunk_aligned PROPERTIES ENVIRONMENT "YSKN_Q4_GDN_ALIGN_TAIL=1")
    endif()
    add_executable(test_q4_kv_pages src/qwen4/tests/test_q4_kv_pages.cpp)
    target_include_directories(test_q4_kv_pages PRIVATE src/qwen4)
    add_test(NAME q4_kv_pages COMMAND test_q4_kv_pages)
    add_executable(test_q4_qsa_ring_snapshot src/qwen4/tests/test_q4_qsa_ring_snapshot.cpp)
    target_include_directories(test_q4_qsa_ring_snapshot PRIVATE $<TARGET_PROPERTY:q4_core,INCLUDE_DIRECTORIES>)
    if(YSKN_HIP)
      target_compile_definitions(test_q4_qsa_ring_snapshot PRIVATE __HIP_PLATFORM_AMD__=1 YSKN_HIP=1)
    else()
      target_link_libraries(test_q4_qsa_ring_snapshot PRIVATE CUDA::toolkit)
      add_executable(test_q4_kv_cuda EXCLUDE_FROM_ALL src/qwen4/tests/test_q4_kv_cuda.cpp)
      target_include_directories(test_q4_kv_cuda PRIVATE src/qwen4)
      target_compile_definitions(test_q4_kv_cuda PRIVATE NOMINMAX)
      target_link_libraries(test_q4_kv_cuda PRIVATE CUDA::cudart)
      add_executable(test_q4_qsa_ring_cuda EXCLUDE_FROM_ALL src/qwen4/tests/test_q4_qsa_ring_cuda.cu)
      set_target_properties(test_q4_qsa_ring_cuda PROPERTIES CUDA_ARCHITECTURES OFF)
      target_compile_definitions(test_q4_qsa_ring_cuda PRIVATE NOMINMAX)
      target_compile_options(test_q4_qsa_ring_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${YSKN_Q4_GENCODE_FLAGS}>)
      target_link_libraries(test_q4_qsa_ring_cuda PRIVATE q4_core)
      add_executable(test_q4_qsa_boundary_cuda EXCLUDE_FROM_ALL src/qwen4/tests/test_q4_qsa_boundary_cuda.cu)
      set_target_properties(test_q4_qsa_boundary_cuda PROPERTIES CUDA_ARCHITECTURES OFF)
      target_compile_definitions(test_q4_qsa_boundary_cuda PRIVATE NOMINMAX)
      target_compile_options(test_q4_qsa_boundary_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${YSKN_Q4_GENCODE_FLAGS}>)
      target_link_libraries(test_q4_qsa_boundary_cuda PRIVATE q4_core)
    endif()
    add_test(NAME q4_qsa_ring_snapshot COMMAND test_q4_qsa_ring_snapshot)
  endif()

  add_library(yskn_qwen4 SHARED
    src/qwen4/qwen4_capi.cpp
    src/qwen4/qwen4_v2_adapter.cpp
    src/v2/v2_capi.cpp
    $<TARGET_OBJECTS:q4_core>
  )
  target_compile_definitions(yskn_qwen4 PRIVATE YSKN_Q4_BUILD YSKN_V2_BUILD YSKN_V2_EXTERNAL_ONLY NOMINMAX _CRT_SECURE_NO_WARNINGS ${_YSKN_Q4_SIM_DEFS})
  target_include_directories(yskn_qwen4 PRIVATE src/qwen4 src include third_party)
  set_target_properties(yskn_qwen4 PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
  )
  if(NOT YSKN_HIP)
    add_executable(test_q4_logit_readout EXCLUDE_FROM_ALL src/qwen4/tests/test_q4_logit_readout.cu)
    set_target_properties(test_q4_logit_readout PROPERTIES CUDA_ARCHITECTURES OFF)
    target_compile_definitions(test_q4_logit_readout PRIVATE NOMINMAX)
    target_compile_options(test_q4_logit_readout PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${YSKN_Q4_GENCODE_FLAGS}>)
    target_link_libraries(test_q4_logit_readout PRIVATE q4_core)

    add_executable(test_q4_logit_readout_args EXCLUDE_FROM_ALL src/qwen4/tests/test_q4_logit_readout_args.cpp)
    target_include_directories(test_q4_logit_readout_args PRIVATE src/qwen4 include)
    target_link_libraries(test_q4_logit_readout_args PRIVATE yskn_qwen4 CUDA::toolkit)
  endif()
  if(YSKN_HIP)
    target_include_directories(yskn_qwen4 BEFORE PRIVATE src/hip/compat)
    target_include_directories(yskn_qwen4 PRIVATE "${ROCM_ROOT}/include")
    target_compile_definitions(yskn_qwen4 PRIVATE __HIP_PLATFORM_AMD__=1 YSKN_HIP=1)
    if(_YSKN_HIP_ALL_GFX12)
      # qwen4_capi.cpp allocates EngineQwen4: it must see the same class layout as q4_core.
      target_compile_definitions(yskn_qwen4 PRIVATE YSKN_HIP_RDNA4=1)
    endif()
    target_compile_options(yskn_qwen4 PRIVATE -O3 -Wno-unused-result)
    target_link_directories(yskn_qwen4 PRIVATE "${ROCM_ROOT}/lib")
    target_link_libraries(yskn_qwen4 PRIVATE amdhip64)
    target_link_options(yskn_qwen4 PRIVATE "--rocm-path=${ROCM_ROOT}" --hip-link ${_HIP_ARCH_FLAGS} "-Wl,-rpath,${ROCM_ROOT}/lib")
  elseif(MSVC)
    target_compile_definitions(yskn_qwen4 PRIVATE
      YSKN_Q4_COMPILED_ARCHS="${_yskn_q4_compiled_archs}"
      YSKN_Q4_HAS_PDL=${_yskn_q4_has_pdl}
    )
    target_compile_options(yskn_qwen4 PRIVATE /utf-8 /O2 /bigobj /d1trimfile:${CMAKE_SOURCE_DIR}/)
    target_link_libraries(yskn_qwen4 PRIVATE CUDA::cudart)
  else()
    target_compile_definitions(yskn_qwen4 PRIVATE
      YSKN_Q4_COMPILED_ARCHS="${_yskn_q4_compiled_archs}"
      YSKN_Q4_HAS_PDL=${_yskn_q4_has_pdl}
    )
    target_compile_options(yskn_qwen4 PRIVATE -O3)
    target_link_libraries(yskn_qwen4 PRIVATE CUDA::cudart)
  endif()

  add_executable(test_q4_lnord_reference EXCLUDE_FROM_ALL src/qwen4/tests/test_q4_lnord_reference.cpp)
  if(NOT YSKN_HIP)
    add_executable(test_q4_lnord_differential EXCLUDE_FROM_ALL src/qwen4/tests/test_q4_lnord_differential.cpp)
    target_link_libraries(test_q4_lnord_differential PRIVATE q4_core)
    target_compile_definitions(test_q4_lnord_differential PRIVATE NOMINMAX)
  endif()

  if(YSKN_QWEN4_CLI)
    add_executable(qwen4_cli src/qwen4/qwen4_cli.cpp $<TARGET_OBJECTS:q4_core>)
    target_compile_definitions(qwen4_cli PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS ${_YSKN_Q4_SIM_DEFS})
    target_include_directories(qwen4_cli PRIVATE src/qwen4 include third_party)
    set_target_properties(qwen4_cli PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    if(YSKN_HIP)
      target_include_directories(qwen4_cli BEFORE PRIVATE src/hip/compat)
      target_include_directories(qwen4_cli PRIVATE "${ROCM_ROOT}/include")
      target_compile_definitions(qwen4_cli PRIVATE __HIP_PLATFORM_AMD__=1 YSKN_HIP=1)
      if(_YSKN_HIP_ALL_GFX12)
        # qwen4_cli.cpp allocates EngineQwen4 on stack: it must see the same class layout as q4_core.
        target_compile_definitions(qwen4_cli PRIVATE YSKN_HIP_RDNA4=1)
      endif()
      target_compile_options(qwen4_cli PRIVATE -O3 -Wno-unused-result)
      target_link_directories(qwen4_cli PRIVATE "${ROCM_ROOT}/lib")
      target_link_libraries(qwen4_cli PRIVATE amdhip64)
      target_link_options(qwen4_cli PRIVATE "--rocm-path=${ROCM_ROOT}" --hip-link ${_HIP_ARCH_FLAGS} "-Wl,-rpath,${ROCM_ROOT}/lib")
    elseif(MSVC)
      target_compile_options(qwen4_cli PRIVATE /utf-8 /O2 /bigobj)
      target_link_libraries(qwen4_cli PRIVATE CUDA::cudart)
    else()
      target_compile_options(qwen4_cli PRIVATE -O3)
      target_link_libraries(qwen4_cli PRIVATE CUDA::cudart)
    endif()
  endif()
endif()
endif() # NOT YSKN_INK2_HOST_ONLY AND NOT _yskn_sanitizer_only

# Muse Glimmer 1.5 30B engine library (`yskn_glimmer.dll` / `libyskn_glimmer.so`).
# Independent of `yskn`: registers "glimmer" with yskn::register_v2_engine_factory via
# src/v2/v2_capi.cpp built with YSKN_V2_EXTERNAL_ONLY. NVIDIA CUDA only.
if(YSKN_WITH_GLM)
  if(YSKN_HIP OR YSKN_INK2_HOST_ONLY)
    message(FATAL_ERROR "YSKN_WITH_GLM requires the NVIDIA CUDA build (YSKN_HIP=OFF, YSKN_INK2_HOST_ONLY=OFF).")
  endif()
  add_library(yskn_glimmer SHARED
    src/glimmer/engine_glimmer.cpp
    src/glimmer/glimmer_kernels.cu
    src/glimmer/glimmer_v2_adapter.cpp
    src/v2/v2_capi.cpp
    src/core/gpu_caps.cu
    src/gpu_caps.cu
    src/lnord.cu
    src/pfa.cu
    src/misc_kernels.cu
    src/repack.cu
    src/q35_sample.cu
    src/devmem.cpp
    src/loader.cpp
  )
  target_compile_definitions(yskn_glimmer PRIVATE YSKN_GLM_BUILD YSKN_V2_BUILD YSKN_V2_EXTERNAL_ONLY NOMINMAX _CRT_SECURE_NO_WARNINGS)
  target_include_directories(yskn_glimmer PRIVATE src include third_party)
  set_target_properties(yskn_glimmer PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
  )
  if(MSVC)
    target_compile_options(yskn_glimmer PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:/utf-8;/O2;/bigobj;/EHsc;/fp:precise;/wd4996;/d1trimfile:${CMAKE_SOURCE_DIR}/>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false;-Xcompiler=/utf-8;-Xcompiler=/bigobj;-Xcompiler=/wd4996;-Xcompiler=/wd4819;-Xcompiler=/Zc:preprocessor;-Xcompiler=/d1trimfile:${CMAKE_SOURCE_DIR}/>)
    target_link_libraries(yskn_glimmer PRIVATE CUDA::cudart_static)
    target_link_options(yskn_glimmer PRIVATE /NODEFAULTLIB:LIBCMT)
  else()
    target_compile_options(yskn_glimmer PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O2;-fvisibility=hidden;-ffp-contract=off;-Wno-unused-result>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false;-Xcompiler=-fvisibility=hidden>)
    target_link_libraries(yskn_glimmer PRIVATE CUDA::cudart_static pthread dl rt)
  endif()
  message(STATUS "yskn_glimmer: NVIDIA CUDA ${CUDAToolkit_VERSION} build (archs=${CMAKE_CUDA_ARCHITECTURES})")
endif()

# Unified cuBLAS-free Inkling-2 engine library (`yskn_inkling2.dll` / `libyskn_inkling2.so` / `yskn_inkling2_host.dll`).
# Supports NVIDIA CUDA (-DYSKN_BUILD_INK2=ON), AMD ROCm HIP (-DYSKN_HIP=ON -DYSKN_HIP_INK2=ON or -DYSKN_BUILD_INK2=ON),
# and Windows CPU Fiber host emulator (-DYSKN_INK2_HOST_ONLY=ON, without CUDA/HIP). Zero BLAS library dependencies.
option(YSKN_INK2_NVFP4_TC "Build optional RTX 50 sm_120a NVFP4 tensor-core prompt kernels in yskn_inkling2" OFF)

set(YSKN_INK2_COMMON_HOST_SRCS
  src/inkling2/ink2_engine.cpp
  src/inkling2/ink2_selftest.cpp
  src/inkling2/ink2_tree.cpp
  src/inkling2/ink2_dflash2.cpp
  src/inkling2/ink2_accept.cpp
  src/inkling2/ink2_loader.cpp
  src/inkling2/ink2_v2_adapter.cpp
  src/v2/v2_capi.cpp
)

if(YSKN_INK2_HOST_ONLY)
  if(YSKN_BUILD_INK2 OR YSKN_HIP_INK2)
    message(FATAL_ERROR "YSKN_INK2_HOST_ONLY builds the CPU-only host emulator (yskn_inkling2_host) and cannot be combined with YSKN_BUILD_INK2 or YSKN_HIP_INK2.")
  endif()
  add_library(yskn_inkling2_host SHARED
    ${YSKN_INK2_COMMON_HOST_SRCS}
    src/inkling2/ink2_emu.cpp
  )
  target_include_directories(yskn_inkling2_host PRIVATE src/inkling2 src include third_party)
  target_compile_definitions(yskn_inkling2_host PRIVATE YSKN_V2_BUILD YSKN_V2_EXTERNAL_ONLY YSKN_V2_NO_CUDA NOMINMAX _CRT_SECURE_NO_WARNINGS)
  if(MSVC)
    target_compile_options(yskn_inkling2_host PRIVATE
      /utf-8 /O2 /bigobj /EHsc /arch:AVX2 /openmp /fp:precise /wd4996 /d1trimfile:${CMAKE_SOURCE_DIR}/)
  endif()
  set_target_properties(yskn_inkling2_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
  )
  message(STATUS "YSKN_INK2_HOST_ONLY: Windows CPU Fiber Inkling-2 host emulator build (yskn_inkling2_host)")
elseif(YSKN_BUILD_INK2 OR YSKN_HIP_INK2)
  if(YSKN_HIP_INK2 AND NOT YSKN_HIP)
    message(FATAL_ERROR "YSKN_HIP_INK2 requires -DYSKN_HIP=ON (for NVIDIA CUDA Inkling-2 builds pass -DYSKN_BUILD_INK2=ON).")
  endif()

  if(WIN32)
    set(YSKN_INK2_HOST_SRCS ${YSKN_INK2_COMMON_HOST_SRCS} src/inkling2/ink2_emu.cpp)
  else()
    set(YSKN_INK2_HOST_SRCS ${YSKN_INK2_COMMON_HOST_SRCS} src/inkling2/ink2_host_stub_linux.cpp)
  endif()

  set(YSKN_INK2_GPU_STRICT_LOCAL_SRCS
    src/inkling2/ink2_cuda.cu
    src/inkling2/ink2_micro.cu
    src/inkling2/ink2_vision.cu
    src/inkling2/ink2_tree.cu
  )
  set(YSKN_INK2_GPU_STRICT_SRCS
    ${YSKN_INK2_GPU_STRICT_LOCAL_SRCS}
    src/core/steer_hook.cu
  )
  set(YSKN_INK2_GPU_FAST_SRCS
    src/inkling2/ink2_fast.cu
  )

  set(_yskn_ink2_defs
    INK2_WITH_CUDA=1
    INK2_WITH_VISION=1
    INK2_WITH_STEER=1
    NOMINMAX
    _CRT_SECURE_NO_WARNINGS
  )
  set(_yskn_ink2_nvfp4_objs "")

  if(NOT YSKN_HIP)
    set(_yskn_ink2_nvfp4 OFF)
    if(YSKN_INK2_NVFP4_TC)
      if(CUDAToolkit_VERSION VERSION_LESS "12.8")
        message(FATAL_ERROR "YSKN_INK2_NVFP4_TC requires CUDA Toolkit 12.8 or newer for sm_120a.")
      endif()
      set(_yskn_ink2_nvfp4 ON)
    elseif(("120a" IN_LIST CMAKE_CUDA_ARCHITECTURES OR "120a-real" IN_LIST CMAKE_CUDA_ARCHITECTURES)
           AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
      set(_yskn_ink2_nvfp4 ON)
    endif()
    if(_yskn_ink2_nvfp4)
      list(APPEND _yskn_ink2_defs INK2_WITH_NVFP4_TC=1)
      add_library(ink2_nvfp4_obj OBJECT src/inkling2/ink2_nvfp4.cu)
      set_target_properties(ink2_nvfp4_obj PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CUDA_ARCHITECTURES OFF
      )
      target_include_directories(ink2_nvfp4_obj PRIVATE src/inkling2 src third_party ${CUDAToolkit_INCLUDE_DIRS})
      target_compile_definitions(ink2_nvfp4_obj PRIVATE ${_yskn_ink2_defs})
      if(MSVC)
        target_compile_options(ink2_nvfp4_obj PRIVATE
          $<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_120a,code=sm_120a;-O3;--fmad=false;-Xcompiler=/utf-8;-Xcompiler=/bigobj;-Xcompiler=/wd4996;-Xcompiler=/wd4819;-Xcompiler=/Zc:preprocessor;-Xcompiler=/d1trimfile:${CMAKE_SOURCE_DIR}/>)
      else()
        target_compile_options(ink2_nvfp4_obj PRIVATE
          $<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_120a,code=sm_120a;-O3;--fmad=false;-Xcompiler=-fvisibility=hidden>)
      endif()
      set(_yskn_ink2_nvfp4_objs $<TARGET_OBJECTS:ink2_nvfp4_obj>)
    endif()
  endif()

  add_library(ink2_gpu_strict OBJECT ${YSKN_INK2_GPU_STRICT_SRCS})
  add_library(ink2_gpu_fast OBJECT ${YSKN_INK2_GPU_FAST_SRCS})
  set_target_properties(ink2_gpu_strict ink2_gpu_fast PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(ink2_gpu_strict PRIVATE ${_yskn_ink2_defs})
  target_compile_definitions(ink2_gpu_fast PRIVATE ${_yskn_ink2_defs})

  add_library(yskn_inkling2 SHARED
    ${YSKN_INK2_HOST_SRCS}
    $<TARGET_OBJECTS:ink2_gpu_strict>
    $<TARGET_OBJECTS:ink2_gpu_fast>
    ${_yskn_ink2_nvfp4_objs}
  )
  target_compile_definitions(yskn_inkling2 PRIVATE ${_yskn_ink2_defs} YSKN_V2_BUILD YSKN_V2_EXTERNAL_ONLY)
  set_target_properties(yskn_inkling2 PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
  )

  if(YSKN_HIP)
    foreach(_t IN ITEMS ink2_gpu_strict ink2_gpu_fast yskn_inkling2)
      target_include_directories(${_t} BEFORE PRIVATE src/hip/compat)
      target_include_directories(${_t} PRIVATE src/inkling2 src include third_party "${ROCM_ROOT}/include")
      target_compile_definitions(${_t} PRIVATE __HIP_PLATFORM_AMD__=1 YSKN_HIP=1)
      if(_YSKN_HIP_ALL_GFX12)
        target_compile_definitions(${_t} PRIVATE YSKN_HIP_RDNA4=1)
      endif()
    endforeach()
    set_source_files_properties(${YSKN_INK2_GPU_STRICT_LOCAL_SRCS} PROPERTIES
      LANGUAGE CXX
      COMPILE_OPTIONS "-x;hip;--rocm-path=${ROCM_ROOT};${_YSKN_HIP_DEVLIB_FLAGS};-include;${CMAKE_SOURCE_DIR}/src/hip/compat/cuda_runtime.h;-O3;-ffp-contract=off;-Wno-unused-result;${_HIP_ARCH_FLAGS}"
    )
    target_compile_options(ink2_gpu_strict PRIVATE -fvisibility=hidden)
    set_source_files_properties(${YSKN_INK2_GPU_FAST_SRCS} PROPERTIES
      LANGUAGE CXX
      COMPILE_OPTIONS "-x;hip;--rocm-path=${ROCM_ROOT};${_YSKN_HIP_DEVLIB_FLAGS};-include;${CMAKE_SOURCE_DIR}/src/hip/compat/cuda_runtime.h;-O3;-fvisibility=hidden;-Wno-unused-result;${_HIP_ARCH_FLAGS}"
    )
    set_source_files_properties(${YSKN_INK2_HOST_SRCS} PROPERTIES
      COMPILE_OPTIONS "-include;${CMAKE_SOURCE_DIR}/src/hip/compat/cuda_runtime.h;-O2;-fvisibility=hidden;-ffp-contract=off;-Wno-unused-result"
    )
    target_link_directories(yskn_inkling2 PRIVATE "${ROCM_ROOT}/lib")
    target_link_libraries(yskn_inkling2 PRIVATE amdhip64 pthread dl rt)
    target_link_options(yskn_inkling2 PRIVATE "--rocm-path=${ROCM_ROOT}" --hip-link ${_HIP_ARCH_FLAGS} "-Wl,-rpath,${ROCM_ROOT}/lib")
    message(STATUS "yskn_inkling2: AMD ROCm HIP build (${YSKN_HIP_ARCHITECTURES})")
  else()
    foreach(_t IN ITEMS ink2_gpu_strict ink2_gpu_fast yskn_inkling2)
      target_include_directories(${_t} PRIVATE src/inkling2 src include third_party ${CUDAToolkit_INCLUDE_DIRS})
    endforeach()
    if(MSVC)
      target_compile_options(ink2_gpu_strict PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false;-Xcompiler=/utf-8;-Xcompiler=/bigobj;-Xcompiler=/wd4996;-Xcompiler=/wd4819;-Xcompiler=/Zc:preprocessor;-Xcompiler=/d1trimfile:${CMAKE_SOURCE_DIR}/>)
      target_compile_options(ink2_gpu_fast PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xcompiler=/utf-8;-Xcompiler=/bigobj;-Xcompiler=/wd4996;-Xcompiler=/wd4819;-Xcompiler=/Zc:preprocessor;-Xcompiler=/d1trimfile:${CMAKE_SOURCE_DIR}/>)
      target_compile_options(yskn_inkling2 PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8;/O2;/bigobj;/EHsc;/arch:AVX2;/fp:precise;/wd4996;/d1trimfile:${CMAKE_SOURCE_DIR}/>)
      target_link_libraries(yskn_inkling2 PRIVATE CUDA::cudart_static)
      target_link_options(yskn_inkling2 PRIVATE /NODEFAULTLIB:LIBCMT)
    else()
      target_compile_options(ink2_gpu_strict PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false;-Xcompiler=-fvisibility=hidden>)
      target_compile_options(ink2_gpu_fast PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xcompiler=-fvisibility=hidden>)
      target_compile_options(yskn_inkling2 PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2;-fvisibility=hidden;-ffp-contract=off;-Wno-unused-result>)
      target_link_libraries(yskn_inkling2 PRIVATE CUDA::cudart_static pthread dl rt)
    endif()
    message(STATUS "yskn_inkling2: NVIDIA CUDA ${CUDAToolkit_VERSION} build (archs=${CMAKE_CUDA_ARCHITECTURES}, nvfp4_tc=${_yskn_ink2_nvfp4})")
  endif()
endif()

if(YSKN_BUILD_SANITIZER_TESTS)
  include(CTest)
  enable_testing()
  find_path(_YSKN_MOCK_CUDA_INC cuda_runtime.h
    HINTS /usr/local/cuda/include /usr/local/cuda-13/include /usr/local/cuda-12/include /usr/include)
  if(NOT _YSKN_MOCK_CUDA_INC AND DEFINED CUDAToolkit_INCLUDE_DIRS)
    set(_YSKN_MOCK_CUDA_INC ${CUDAToolkit_INCLUDE_DIRS})
  endif()
  if(NOT _YSKN_MOCK_CUDA_INC)
    message(FATAL_ERROR "YSKN_BUILD_SANITIZER_TESTS needs CUDA headers (cuda_runtime.h) for type declarations (no libcudart linked).")
  endif()

  function(_yskn_add_sanitizer_test target)
    add_executable(${target} ${ARGN})
    target_include_directories(${target} PRIVATE src src/qwen4 src/inkling2 src/tests include third_party "${_YSKN_MOCK_CUDA_INC}")
    target_compile_definitions(${target} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS KVX_ROTG4=1)
    if(MSVC)
      target_compile_options(${target} PRIVATE /utf-8 /EHsc /O1 /Zi /fsanitize=address)
    else()
      target_compile_options(${target} PRIVATE -O1 -g -fno-omit-frame-pointer -fsanitize=address,leak)
      target_link_options(${target} PRIVATE -fsanitize=address,leak)
      target_link_libraries(${target} PRIVATE pthread dl)
    endif()
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES
      ENVIRONMENT "CUDA_VISIBLE_DEVICES=;ASAN_OPTIONS=detect_leaks=1:halt_on_error=1")
  endfunction()

  _yskn_add_sanitizer_test(test_engine35_lifetimes
    src/tests/test_engine35_lifetimes.cpp
    src/c_api.cpp
    src/devmem.cpp
    src/engine35.cpp
    src/engine_gemma4.cpp
    src/loader.cpp
    src/specx.cpp
    src/v2/v2_capi.cpp
  )
  _yskn_add_sanitizer_test(test_gemma4_lifetimes
    src/tests/test_gemma4_lifetimes.cpp
    src/devmem.cpp
    src/engine_gemma4.cpp
    src/loader.cpp
  )
  _yskn_add_sanitizer_test(test_qwen4_lifetimes
    src/tests/test_qwen4_lifetimes.cpp
    src/qwen4/engine_qwen4.cpp
    src/qwen4/qwen4_v2_adapter.cpp
    src/v2/v2_capi.cpp
  )
  target_compile_definitions(test_qwen4_lifetimes PRIVATE YSKN_V2_BUILD YSKN_V2_EXTERNAL_ONLY)

  _yskn_add_sanitizer_test(test_ink2_lifetimes
    src/tests/test_ink2_lifetimes.cpp
    src/inkling2/ink2_engine.cpp
    src/inkling2/ink2_selftest.cpp
    src/inkling2/ink2_tree.cpp
    src/inkling2/ink2_dflash2.cpp
    src/inkling2/ink2_accept.cpp
    src/inkling2/ink2_loader.cpp
    src/inkling2/ink2_v2_adapter.cpp
    src/v2/v2_capi.cpp
  )
  target_compile_definitions(test_ink2_lifetimes PRIVATE YSKN_V2_BUILD YSKN_V2_EXTERNAL_ONLY YSKN_V2_NO_CUDA)
endif()
