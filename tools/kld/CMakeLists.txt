# tools/kld/CMakeLists.txt - builds llama.cpp and tools/llm_logits_dump.cpp against it, in one go (tools/kld_vs_llama.py).
#
#   git clone https://github.com/ggml-org/llama.cpp <llama.cpp>
#   cmake -S tools/kld -B build-kld -DLLAMA_CPP_DIR=<llama.cpp> -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-kld --config Release -j
#
# -> build-kld/bin/llm_logits_dump(.exe), llama.cpp linked in statically (no DLL beside it but CUDA's own).  Without
# -DGGML_CUDA=ON it is CPU-only.  CMAKE_CUDA_ARCHITECTURES: 120 for an RTX 50, 89 for an RTX 40, 86 for an RTX 30.
cmake_minimum_required(VERSION 3.21)
project(llm_logits_dump C CXX)

# a single-config generator (Ninja, Makefiles) builds Debug unless told: llama.cpp would then run many times slower
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(LLAMA_CPP_DIR "" CACHE PATH "a llama.cpp source tree")
if(NOT EXISTS "${LLAMA_CPP_DIR}/include/llama.h")
    message(FATAL_ERROR "LLAMA_CPP_DIR must point at a llama.cpp source tree (git clone https://github.com/ggml-org/llama.cpp)")
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_CPP_DIR} llama.cpp EXCLUDE_FROM_ALL)

add_executable(llm_logits_dump ${CMAKE_CURRENT_SOURCE_DIR}/../llm_logits_dump.cpp)
target_compile_features(llm_logits_dump PRIVATE cxx_std_17)
target_link_libraries(llm_logits_dump PRIVATE llama ggml)
