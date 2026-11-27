cmake_minimum_required(VERSION 3.28)
project(inkling_xolotl LANGUAGES C CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
find_package(CUDAToolkit REQUIRED)
set(XOL "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/xolotl")
add_subdirectory(../vendor/llama-pinned/ggml ggml EXCLUDE_FROM_ALL)
add_executable(xolotl-inkling
    ../kernels/mapped_branch.cu
    ../kernels/virtual_kv.cpp
    ../kernels/kv_precision_trial.cu
    ../kernels/flashinfer_quality.cpp
    ../kernels/marlin_prefill.cpp
    ../kernels/verify_argmax.cu
    ../kernels/packed_head.cu
    ../kernels/packed_mma.cu
    ../kernels/draft_column_screen.cu
    ../kernels/q8_pages.cu
    ../kernels/draft_inputs.cu
    ../kernels/draft_choice.cu
    ../kernels/sparse_draft_fold.cu
    ../kernels/draft_vocab.cu
    ../kernels/rollback.cu
    ../kernels/sage_far.cu
    ../kernels/far_attention.cu
    ${XOL}/src/program/inkling_main.cpp ${XOL}/src/program/inkling_dspark.cpp
    ${XOL}/src/program/inkling_fused.cu ${XOL}/src/program/inkling_vision.cpp
    ${XOL}/src/kernels/cuda/sampler.cu)
set_source_files_properties(${XOL}/src/program/inkling_fused.cu PROPERTIES COMPILE_OPTIONS "-use_fast_math")
target_include_directories(xolotl-inkling PRIVATE ${XOL}/include)
target_link_libraries(xolotl-inkling PRIVATE ggml ggml-cuda ggml-cpu ggml-base CUDA::cudart CUDA::cuda_driver ${CMAKE_DL_LIBS})

target_include_directories(xolotl-inkling PRIVATE ../kernels ../vendor/kiln-fa/flash_attn/src ../vendor/kiln-fa/cutlass)
set_source_files_properties(../kernels/far_attention.cu PROPERTIES COMPILE_OPTIONS "--expt-relaxed-constexpr;-use_fast_math")

target_include_directories(xolotl-inkling PRIVATE ../vendor/sageattention/csrc/qattn)
set_source_files_properties(../kernels/sage_far.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math")

add_executable(mixed_weights ../tuning/mixed_weights.cpp)
target_link_libraries(mixed_weights PRIVATE ggml-base)

set_source_files_properties(../kernels/packed_mma.cu PROPERTIES INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/llama-pinned/ggml/src")
