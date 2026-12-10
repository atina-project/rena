project(rena-lexical-extractor)

find_package(Threads REQUIRED)

set(RENA_LEXICAL_EXTRACTOR_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
    CACHE STRING "rena lexical extractor include directory"
    FORCE
)

set(RENA_LEXICAL_EXTRACTOR_LIB_SRC_LIST
    ${CMAKE_CURRENT_SOURCE_DIR}/src/builtin_corpus_readers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/builtin_feature_sinks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/feature_extractor.cpp
)

add_library(rena-lexical-extractor-lib STATIC
    ${RENA_LEXICAL_EXTRACTOR_LIB_SRC_LIST}
)

target_include_directories(rena-lexical-extractor-lib
    PUBLIC
        ${RENA_LEXICAL_EXTRACTOR_INCLUDE_DIR}
        ${RENA_CORE_INCLUDE_DIR}
        ${RENA_CLASSIFIER_BACKEND_INCLUDE_DIR}
    PRIVATE
        ${CMAKE_SOURCE_DIR}/classifier_backend/src
)

target_link_libraries(rena-lexical-extractor-lib
    PUBLIC
        rena-core
        rena-classifier-backend
        Threads::Threads
)

add_executable(rena-lexical-extractor
    ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp
)

target_link_libraries(rena-lexical-extractor
    PRIVATE
        rena-lexical-extractor-lib
)

if(RENA_BUILD_TESTS)
    add_executable(rena-test-lexical-extractor
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_feature_extractor.cpp
    )

    target_link_libraries(rena-test-lexical-extractor
        PRIVATE
            rena-lexical-extractor-lib
    )
endif()
