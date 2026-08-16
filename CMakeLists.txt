cmake_minimum_required(VERSION 3.24)
project(clipcu LANGUAGES CXX)

option(CLIPCU_ENABLE_CUDA "Build CUDA runtime" ON)
option(CLIPCU_REQUIRE_CUDA "Fail configuration when CUDA is unavailable" OFF)
option(CLIPCU_WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)

if(CLIPCU_REQUIRE_CUDA AND NOT CLIPCU_ENABLE_CUDA)
    message(FATAL_ERROR "CLIPCU_REQUIRE_CUDA=ON requires CLIPCU_ENABLE_CUDA=ON")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(clipcu_host
    src/tensor.cpp
    src/checkpoint.cpp
    src/model.cpp
)
target_include_directories(clipcu_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(clipcu_info src/main.cpp)
target_link_libraries(clipcu_info PRIVATE clipcu_host)

enable_testing()
add_executable(clipcu_smoke tests/smoke.cpp)
target_link_libraries(clipcu_smoke PRIVATE clipcu_host)
add_test(NAME clipcu_smoke COMMAND clipcu_smoke)

foreach(target IN ITEMS clipcu_host clipcu_info clipcu_smoke)
    target_compile_options(${target} PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>
    )
    if(CLIPCU_WARNINGS_AS_ERRORS)
        target_compile_options(${target} PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Werror>
        )
    endif()
endforeach()

if(CLIPCU_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)

        add_library(clipcu_cuda
            cuda/vector_ops.cu
            cuda/quickgelu.cu
            cuda/layernorm.cu
            cuda/softmax.cu
            cuda/embedding.cu
            cuda/attention.cu
            cuda/patch_embed.cu
        )
        target_include_directories(clipcu_cuda PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/cuda
        )
        target_link_libraries(clipcu_cuda PUBLIC CUDA::cudart CUDA::cublas CUDA::cublasLt)
        set_target_properties(clipcu_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

        add_executable(clipcu_cuda_driver clip.cu)
        target_include_directories(clipcu_cuda_driver PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/cuda
        )
        target_link_libraries(clipcu_cuda_driver PRIVATE clipcu_host clipcu_cuda CUDA::cudart CUDA::cublas CUDA::cublasLt)
    else()
        if(CLIPCU_REQUIRE_CUDA)
            message(FATAL_ERROR "CLIPCU_REQUIRE_CUDA=ON, but no CUDA compiler was found.")
        else()
            message(WARNING "CLIPCU_ENABLE_CUDA=ON, but no CUDA compiler was found. Building host-only targets.")
        endif()
    endif()
endif()
