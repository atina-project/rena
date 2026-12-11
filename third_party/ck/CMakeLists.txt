project(ck-epoch)

set(CK_EPOCH_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/include"
    CACHE STRING "ck epoch include directory"
    FORCE
)
set(CK_EPOCH_SRC_LIST
    ${PROJECT_SOURCE_DIR}/src/ck_epoch.c
)
add_library(${PROJECT_NAME} STATIC
    ${CK_EPOCH_SRC_LIST}
)
target_include_directories(${PROJECT_NAME}
    PUBLIC
        ${CK_EPOCH_INCLUDE_DIR}
)
