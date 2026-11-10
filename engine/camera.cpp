
#include "camera.hpp"

Camera::Camera(const glm::vec3& position, const glm::quat& rotation, float fovWidth, float near, float far) noexcept :
    m_position(position),
    m_rotation(rotation),
    m_fovWidth(fovWidth),
    m_near(near),
    m_far(far)
{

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
    const float pitch = -dy * sensitivity;
    const float yaw   = -dx * sensitivity;

    const glm::quat quatPitch = glm::angleAxis(pitch, glm::vec3(1.0f, 0.0f, 0.0f));
    const glm::quat quatYaw   = glm::angleAxis(yaw,   glm::vec3(0.0f, 1.0f, 0.0f));

    m_rotation = glm::normalize(quatYaw * m_rotation * quatPitch);
}

void Camera::Zoom(float scroll, float sensitivity) noexcept
{
    const float deltaFovWidth = scroll * sensitivity;
    m_fovWidth += deltaFovWidth;
}

glm::mat4 Camera::GetViewMatrix() const noexcept
{
    return glm::translate(glm::mat4_cast(glm::inverse(m_rotation)), -m_position);
}

glm::mat4 Camera::GetProjectionMatrix(float aspectRatio) const noexcept
{
    glm::mat4 projection = glm::perspective(m_fovWidth, aspectRatio, m_near, m_far);
    projection[1][1] *= -1.0f;
    return projection;
}

