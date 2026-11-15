
#include "camera.hpp"

Camera::Camera(const glm::vec3& position, const glm::quat& rotation, float fovWidth, float near, float far) noexcept
{
    m_position = position;
    m_rotation = glm::normalize(rotation);
    m_angles   = glm::eulerAngles(m_rotation);

    m_fovWidth = glm::clamp(fovWidth, m_minFovWidth, m_maxFovWidth);
    m_near     = glm::clamp(near, m_minNear, m_maxNear);
    m_far      = glm::clamp(far, m_minFar, m_maxFar);
}

void Camera::Translate(const glm::vec3& localDelta) noexcept
{
    m_position += 
        (m_rotation * glm::vec3(1.0f, 0.0f, 0.0f)) * localDelta.x +
        (m_rotation * glm::vec3(0.0f, 1.0f, 0.0f)) * localDelta.y +
        (m_rotation * glm::vec3(0.0f, 0.0f, 1.0f)) * localDelta.z;
}

void Camera::Rotate(float dx, float dy, float sensitivity) noexcept
{
    m_angles.x -= dy * sensitivity;
    m_angles.y -= dx * sensitivity;

    m_angles.x = glm::clamp(m_angles.x, glm::radians(-88.0f), glm::radians(88.0f));

    const glm::quat quatX = glm::angleAxis(m_angles.x, glm::vec3(1.0f, 0.0f, 0.0f));
    const glm::quat quatY = glm::angleAxis(m_angles.y, glm::vec3(0.0f, 1.0f, 0.0f));

    m_rotation = glm::normalize(quatY * quatX);
}

void Camera::Zoom(float scroll, float sensitivity) noexcept
{
    const float updatedFovWidth = m_fovWidth - scroll * sensitivity;
    m_fovWidth = glm::clamp(updatedFovWidth, m_minFovWidth, m_maxFovWidth);
}

glm::mat4 Camera::GetViewMatrix() const noexcept
{
    return glm::translate(glm::mat4_cast(glm::inverse(m_rotation)), -m_position);
}

glm::mat4 Camera::GetProjectionMatrix(float aspectRatio) const noexcept
{
    glm::mat4 projection = glm::perspective(m_fovWidth, aspectRatio, m_near, m_far);
    projection[1][1] *= -1.0f; // +y axis points downward for Vulkan.
    return projection;
}

