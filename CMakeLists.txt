
cmake_minimum_required(VERSION 3.28 FATAL_ERROR)

project(gpu-pro
    VERSION 0.1.0
    LANGUAGES CXX
    DESCRIPTION "GPU-Pro Project"
)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Vulkan REQUIRED)
find_package(glfw3 REQUIRED)
find_package(glm REQUIRED)
find_package(Ktx REQUIRED)

find_program(SLANGC_EXECUTABLE slangc REQUIRED)
find_path(VMA_INCLUDE_DIR vk_mem_alloc.h HINTS ${Vulkan_INCLUDE_DIRS} PATH_SUFFIXES vma REQUIRED)

include(FetchContent)
# Dear ImGui v1.92.5. Offline builds can set FETCHCONTENT_SOURCE_DIR_IMGUI to a local copy.
FetchContent_Declare(imgui
    URL https://codeload.github.com/ocornut/imgui/tar.gz/6d910d5487d11ca567b61c7824b0c78c569d62f0
    URL_HASH SHA256=b715a3226320aaebaea79dc6af6405ae37cdcb479817fddaef12a17d8bd15a3a
    DOWNLOAD_NAME imgui-1.92.5.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP FALSE
)
FetchContent_MakeAvailable(imgui)

add_library(gpu-pro-imgui STATIC
    "${imgui_SOURCE_DIR}/imgui.cpp"
    "${imgui_SOURCE_DIR}/imgui_draw.cpp"
    "${imgui_SOURCE_DIR}/imgui_tables.cpp"
    "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
    "${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp"
    "${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp"
)
target_include_directories(gpu-pro-imgui SYSTEM PUBLIC "${imgui_SOURCE_DIR}" "${imgui_SOURCE_DIR}/backends")
target_compile_definitions(gpu-pro-imgui PRIVATE GLFW_INCLUDE_NONE)
target_link_libraries(gpu-pro-imgui PRIVATE glfw Vulkan::Vulkan)

add_executable(${PROJECT_NAME}
    engine/bvh.hpp
    engine/bvh.cpp
    engine/walk.hpp
    engine/walk.cpp
    engine/camera.hpp
    engine/camera.cpp
    engine/debug_menu.cpp
    engine/frame_history.hpp
    engine/debug_menu.hpp
    engine/error.hpp
    engine/error.cpp
    engine/log.hpp
    engine/tiny_obj_loader.h
    engine/transform.hpp
    engine/vertex.hpp
    engine/ray_tracing.cpp
    engine/ray_tracing.hpp
    engine/buffer.cpp
    engine/buffer.hpp
    engine/image.cpp
    engine/image.hpp
    engine/upload_context.cpp
    engine/upload_context.hpp
    engine/model.cpp
    engine/model.hpp
    engine/gpu_scene.cpp
    engine/gpu_scene.hpp
    engine/software_rt.cpp
    engine/software_rt.hpp
    engine/render_scene.cpp
    engine/render_scene.hpp
    engine/main.cpp
)

target_include_directories(${PROJECT_NAME} PRIVATE "${VMA_INCLUDE_DIR}")

target_link_libraries(${PROJECT_NAME}
    PRIVATE gpu-pro-imgui
    PRIVATE glfw
    PRIVATE Vulkan::Vulkan
    PRIVATE glm::glm
    PRIVATE KTX::ktx
)

if (WIN32)
    get_target_property(KTX_TYPE KTX::ktx TYPE)
    if (KTX_TYPE STREQUAL "SHARED_LIBRARY")
        add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:KTX::ktx>" "$<TARGET_FILE_DIR:${PROJECT_NAME}>"
            VERBATIM)
    endif()
endif()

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

if (MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE /W3 /utf-8)
else()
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
    )
    target_link_options(${PROJECT_NAME} PRIVATE $<$<CONFIG:Release>:-flto>)
endif()

# Optional developer checks may be absent from a renderer-only checkout.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/walk.cpp")
    # CPU-only motion and camera checks. Build explicitly to keep normal builds lean.
    add_executable(walk-tests EXCLUDE_FROM_ALL tests/walk.cpp engine/walk.cpp engine/bvh.cpp)
    target_include_directories(walk-tests PRIVATE engine)
    target_link_libraries(walk-tests PRIVATE glm::glm Vulkan::Headers)
    target_compile_definitions(walk-tests PRIVATE MODELS_DIR="${CMAKE_SOURCE_DIR}/models")
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/comparison.cpp")
    add_executable(comparison-tests EXCLUDE_FROM_ALL tests/comparison.cpp engine/debug_menu.cpp)
    target_include_directories(comparison-tests PRIVATE engine "${VMA_INCLUDE_DIR}")
    target_link_libraries(comparison-tests PRIVATE gpu-pro-imgui glfw Vulkan::Vulkan glm::glm)
    target_compile_definitions(comparison-tests PRIVATE MODELS_DIR="${CMAKE_SOURCE_DIR}/models")
endif()
