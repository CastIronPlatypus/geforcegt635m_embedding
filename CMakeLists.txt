cmake_minimum_required(VERSION 3.16)
project(qwen3emb CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -fno-finite-math-only")

add_library(qwen3core STATIC
  src/gguf.cpp
  src/tokenizer.cpp
  src/model.cpp
)
target_include_directories(qwen3core PUBLIC src)

# CPU reference runtime. Correct first, fast later.
add_executable(qemb src/main.cpp src/cpu.cpp)
target_link_libraries(qemb PRIVATE qwen3core)

# OpenCL runtime for the GeForce GT 635M (Fermi, OpenCL 1.1 via Mesa rusticl/nouveau).
find_package(OpenCL)
if(OpenCL_FOUND)
  add_executable(qemb-ocl src/main.cpp src/ocl/backend_ocl.cpp)
  target_link_libraries(qemb-ocl PRIVATE qwen3core OpenCL::OpenCL)
  if(OpenCL_INCLUDE_DIRS)
    target_include_directories(qemb-ocl PRIVATE ${OpenCL_INCLUDE_DIRS})
  endif()
  target_compile_definitions(qemb-ocl PRIVATE
    QEMB_OCL=1
    QEMB_KERNEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/src/ocl")
else()
  message(STATUS "OpenCL not found: qemb-ocl will not be built")
endif()
