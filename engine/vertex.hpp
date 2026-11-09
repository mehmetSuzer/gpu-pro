
#pragma once

#include <array>
#include <glm/glm.hpp>
#include <vulkan/vulkan.h>

struct Vertex final
{
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec3 tangent;
    glm::vec3 colour;
    glm::vec2 texCoord;

    static inline constexpr VkVertexInputBindingDescription GetBindingDescription() noexcept
	{
		return VkVertexInputBindingDescription{
            .binding = 0, 
            .stride = sizeof(Vertex), 
            .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
        };
	}

	static inline constexpr std::array<VkVertexInputAttributeDescription, 5> GetAttributeDescriptions() noexcept
	{
		return std::array{
            VkVertexInputAttributeDescription{.location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, position)},
            VkVertexInputAttributeDescription{.location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, normal)},
            VkVertexInputAttributeDescription{.location = 2, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, tangent)},
            VkVertexInputAttributeDescription{.location = 3, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, colour)},
		    VkVertexInputAttributeDescription{.location = 4, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,    .offset = offsetof(Vertex, texCoord)},
        };
	}
};

