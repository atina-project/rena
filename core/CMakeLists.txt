project(rena-core)

set(RENA_CORE_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/include"
    CACHE STRING "rena core include directory"
    FORCE
)
set(RENA_CORE_SRC_LIST
    ${PROJECT_SOURCE_DIR}/src/basic_text_normalizer.cpp
    ${PROJECT_SOURCE_DIR}/src/category_registry.cpp
    ${PROJECT_SOURCE_DIR}/src/common/urcu.cpp
    ${PROJECT_SOURCE_DIR}/src/log.cpp
)
add_library(${PROJECT_NAME} SHARED
    ${RENA_CORE_SRC_LIST}
)
target_include_directories(${PROJECT_NAME}
    PUBLIC
        ${RENA_CORE_INCLUDE_DIR}
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_include_directories(${PROJECT_NAME}
    SYSTEM PUBLIC
        ${CK_EPOCH_INCLUDE_DIR}
)
target_link_libraries(${PROJECT_NAME}
    PRIVATE
        ck-epoch
)
target_link_options(${PROJECT_NAME}
    PRIVATE
        "-Wl,--exclude-libs,libck-epoch.a"
)
