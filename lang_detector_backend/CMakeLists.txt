project(rena-lang-detector-backend)
set(RENA_LANG_DETECTOR_BACKEND_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/include"
    CACHE STRING "rena lang_detector_backend include directory"
    FORCE
)
set(RENA_LANG_DETECTOR_BACKEND_SRC_LIST
    ${PROJECT_SOURCE_DIR}/src/fasttext_lid.cpp
)
add_library(${PROJECT_NAME} SHARED
    ${RENA_LANG_DETECTOR_BACKEND_SRC_LIST}
)
target_include_directories(${PROJECT_NAME}
    PUBLIC
        ${RENA_CORE_INCLUDE_DIR}
        ${RENA_LANG_DETECTOR_BACKEND_INCLUDE_DIR}
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(${PROJECT_NAME}
    PUBLIC
        rena-core
    PRIVATE
        fasttext-static
)
