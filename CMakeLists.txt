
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

add_executable(${PROJECT_NAME}
    engine/tiny_obj_loader.h
    engine/transform.hpp
    engine/camera.hpp
    engine/camera.cpp
    engine/vertex.hpp
    engine/error.hpp
    engine/error.cpp
    engine/log.hpp
    engine/main.cpp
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
        # -Wconversion
        # -Wsign-conversion
        # -Werror
)

target_compile_definitions(${PROJECT_NAME} PRIVATE
    GLM_FORCE_RADIANS
    GLM_FORCE_DEPTH_ZERO_TO_ONE
)

target_link_options(${PROJECT_NAME} 
    PRIVATE $<$<CONFIG:Release>:-flto>
)

target_link_libraries(${PROJECT_NAME}
    PRIVATE glfw
    PRIVATE Vulkan::Vulkan
    PRIVATE glm::glm
    PRIVATE KTX::ktx
)

function(add_slang_shader_target TARGET)
    set(SHADER_OUTPUT_DIR ${CMAKE_BINARY_DIR}/shaders)
    file(MAKE_DIRECTORY ${SHADER_OUTPUT_DIR})

    set(OUTPUTS)

    foreach(INPUT_FILE ${ARGN})
        get_filename_component(INPUT_FILE_NAME ${INPUT_FILE} NAME_WE)
        set(OUTPUT_FILE ${SHADER_OUTPUT_DIR}/${INPUT_FILE_NAME}.spv)

        add_custom_command(
            OUTPUT ${OUTPUT_FILE}
            COMMAND ${SLANGC_EXECUTABLE}
                ${INPUT_FILE}
                -target spirv
                -profile spirv_1_4
                -o ${OUTPUT_FILE}
            DEPENDS ${INPUT_FILE}
            COMMENT "Compiling ${INPUT_FILE} -> ${OUTPUT_FILE}"
            VERBATIM
        )

        list(APPEND OUTPUTS ${OUTPUT_FILE})
    endforeach()

    add_custom_target(${TARGET} ALL DEPENDS ${OUTPUTS})
endfunction()

add_slang_shader_target(shaders
    ${CMAKE_SOURCE_DIR}/shaders/shader.slang
    # ${CMAKE_SOURCE_DIR}/shaders/compute.slang
    # List shaders here...
)

