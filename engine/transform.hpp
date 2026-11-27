
#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/matrix_operation.hpp>

struct Transform
{
    glm::vec3 position{};
    glm::quat rotation{};
    glm::vec3 scale{};

    inline glm::mat4 GetModelMatrix() const noexcept
    {
        return glm::scale(glm::translate(glm::identity<glm::mat4>(), position) * glm::mat4_cast(rotation), scale);
    }

    inline glm::mat3 GetNormalMatrix() const noexcept
    {
        // Inverse transpose of the model matrix's upper 3x3 (R * S): (R * S)^-T = R * S^-1.
        return glm::mat3_cast(rotation) * glm::diagonal3x3(1.0f / scale);
    }
};

