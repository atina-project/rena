set(FASTTEXT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/fastText/src"
    CACHE STRING "fastText include directory"
    FORCE
)
set(FASTTEXT_SRC_LIST
    ${CMAKE_CURRENT_SOURCE_DIR}/fastText/src/args.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fastText/src/autotune.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fastText/src/densematrix.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fastText/src/dictionary.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fastText/src/fasttext.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fastText/src/loss.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fastText/src/main.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fastText/src/matrix.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fastText/src/meter.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fastText/src/model.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fastText/src/productquantizer.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fastText/src/quantmatrix.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fastText/src/utils.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fastText/src/vector.cc
)
add_library(fasttext-static STATIC
    ${FASTTEXT_SRC_LIST}
)
target_include_directories(fasttext-static
    PUBLIC
        ${FASTTEXT_INCLUDE_DIR}
)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
add_subdirectory(llama.cpp)
