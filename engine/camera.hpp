
#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

class Camera final
{
public:
    Camera(const glm::vec3& position, const glm::quat& rotation, float fovWidth, float near, float far) noexcept;
    ~Camera() = default;

    void Translate(const glm::vec3& localDelta) noexcept;
    void Rotate(float dx, float dy, float sensitivity) noexcept;
    void Zoom(float scroll, float sensitivity) noexcept;

    glm::mat4 GetViewMatrix() const noexcept;
    glm::mat4 GetProjectionMatrix(float aspectRatio) const noexcept;

private:
    static constexpr float m_minFovWidth = glm::radians(15.0f);
    static constexpr float m_maxFovWidth = glm::radians(150.0f);

    static constexpr float m_minNear = 0.1f;
    static constexpr float m_maxNear = 1.0f;

    static constexpr float m_minFar = 10.0f;
    static constexpr float m_maxFar = 1000.0f;

    glm::vec3 m_position = glm::vec3(0.0f, 0.0f, 0.0f);
    glm::quat m_rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    glm::vec3 m_angles = glm::vec3(0.0f, 0.0f, 0.0f);

    float m_fovWidth = 0.0f;
    float m_near = 0.0f;
    float m_far = 0.0f;
};

