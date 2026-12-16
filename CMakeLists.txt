
cmake_minimum_required(VERSION 3.28 FATAL_ERROR)

project(gpu-pro
    VERSION 0.1.0
    LANGUAGES C CXX
    DESCRIPTION "GPU-Pro Project"
)

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Vulkan REQUIRED)
find_package(glfw3 REQUIRED)
find_package(glm REQUIRED)
find_package(Ktx REQUIRED)

find_program(SLANGC_EXECUTABLE slangc REQUIRED)
find_path(VMA_INCLUDE_DIR vk_mem_alloc.h HINTS ${Vulkan_INCLUDE_DIRS} PATH_SUFFIXES vma REQUIRED)

add_executable(${PROJECT_NAME}
    engine/bvh.hpp
    engine/bvh.cpp
    engine/walk.hpp
    engine/walk.cpp
    engine/camera.hpp
    engine/camera.cpp
    engine/error.hpp
    engine/error.cpp
    engine/log.hpp
    engine/model.hpp
    engine/model.cpp
    engine/upload_context.hpp
    engine/upload_context.cpp
    engine/buffer.hpp
    engine/buffer.cpp
    engine/image.hpp
    engine/image.cpp
    engine/gpu_scene.hpp
    engine/gpu_scene.cpp
    engine/ray_tracing.hpp
    engine/ray_tracing.cpp
    engine/software_rt.hpp
    engine/software_rt.cpp
    engine/stb_image.h
    engine/tiny_obj_loader.h
    engine/transform.hpp
    engine/vertex.hpp
    engine/main.cpp
)

target_include_directories(${PROJECT_NAME} PRIVATE "${VMA_INCLUDE_DIR}")

target_link_libraries(${PROJECT_NAME}
    PRIVATE glfw
    PRIVATE Vulkan::Vulkan
    PRIVATE glm::glm
    PRIVATE KTX::ktx
)

set(SHADERS_SOURCE_DIR ${CMAKE_SOURCE_DIR}/shaders)
set(SHADERS_BINARY_DIR ${CMAKE_BINARY_DIR}/shaders)

if (EXISTS ${SHADERS_SOURCE_DIR})
    file(GLOB_RECURSE ABSOLUTE_SLANG_PATHS CONFIGURE_DEPENDS "${SHADERS_SOURCE_DIR}/*.slang")
    set(ABSOLUTE_SPIRV_PATHS)

    foreach(ABSOLUTE_SLANG_PATH ${ABSOLUTE_SLANG_PATHS})
        file(RELATIVE_PATH RELATIVE_SLANG_PATH "${SHADERS_SOURCE_DIR}" "${ABSOLUTE_SLANG_PATH}")
        string(REPLACE ".slang" ".spv" RELATIVE_SPIRV_PATH "${RELATIVE_SLANG_PATH}")
        set(ABSOLUTE_SPIRV_PATH ${SHADERS_BINARY_DIR}/${RELATIVE_SPIRV_PATH})

        get_filename_component(ABSOLUTE_SPIRV_SUBDIR ${ABSOLUTE_SPIRV_PATH} DIRECTORY)
        file(MAKE_DIRECTORY "${ABSOLUTE_SPIRV_SUBDIR}")

        set(SLANG_ENTRY_POINT_FLAGS)
        if (RELATIVE_SLANG_PATH STREQUAL "ray_tracing.slang" OR RELATIVE_SLANG_PATH STREQUAL "ray_present.slang")
            list(APPEND SLANG_ENTRY_POINT_FLAGS -fvk-use-entrypoint-name -emit-spirv-directly)
        endif()

        add_custom_command(
            OUTPUT ${ABSOLUTE_SPIRV_PATH}
            COMMAND ${SLANGC_EXECUTABLE}
                ${ABSOLUTE_SLANG_PATH}
                -target spirv
                -profile spirv_1_4
                ${SLANG_ENTRY_POINT_FLAGS}
                -o ${ABSOLUTE_SPIRV_PATH}
                DEPENDS ${ABSOLUTE_SLANG_PATH} "${SHADERS_SOURCE_DIR}/scene.slangh" "${SHADERS_SOURCE_DIR}/ray_access.slangh" "${SHADERS_SOURCE_DIR}/walk.slangh" "${SHADERS_SOURCE_DIR}/walk_data.slangh"
                COMMENT "Compiling ${RELATIVE_SLANG_PATH} to ${RELATIVE_SPIRV_PATH}"
            VERBATIM
        )

        list(APPEND ABSOLUTE_SPIRV_PATHS ${ABSOLUTE_SPIRV_PATH})
    endforeach()

    add_custom_target(compile_shaders ALL DEPENDS ${ABSOLUTE_SPIRV_PATHS})
    add_dependencies(${PROJECT_NAME} compile_shaders)
endif()

set(ASSETS_SOURCE_DIR ${CMAKE_SOURCE_DIR}/assets)
set(ASSETS_BINARY_DIR ${CMAKE_BINARY_DIR}/assets)

if (EXISTS ${ASSETS_SOURCE_DIR})
    add_custom_target(copy_assets ALL
        COMMAND ${CMAKE_COMMAND} -E remove_directory "${ASSETS_BINARY_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${ASSETS_SOURCE_DIR}" "${ASSETS_BINARY_DIR}"
        COMMENT "Copying assets to build directory"
        VERBATIM
    )
    add_dependencies(${PROJECT_NAME} copy_assets)
endif()

target_compile_definitions(${PROJECT_NAME} PRIVATE
    GLM_FORCE_RADIANS
    GLM_FORCE_DEPTH_ZERO_TO_ONE
    SHADERS_DIR="${SHADERS_BINARY_DIR}"
    MODELS_DIR="${CMAKE_SOURCE_DIR}/models"
    ASSETS_DIR="${ASSETS_BINARY_DIR}"
)

target_compile_options(${PROJECT_NAME} 
    PRIVATE
        $<$<CONFIG:Release>:-flto>    
        -Wall
        -Wextra
        -Wshadow
        -Wpedantic
        -Wcast-align
        -Wpointer-arith
        -Wno-missing-field-initializers
        -Wno-unused-function
        # -Wconversion
        # -Wsign-conversion
        # -Werror
)

target_link_options(${PROJECT_NAME} 
    PRIVATE $<$<CONFIG:Release>:-flto>
)

