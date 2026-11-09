
#pragma once

#ifndef NDEBUG
    #include <vulkan/vulkan.h>
    VkResult __vkCheckErrorsImplementation(VkResult result, const char* filename, int line);
    #define vkCheckErrors(result) __vkCheckErrorsImplementation((result), __FILE_NAME__, __LINE__)
#else
    #define vkCheckErrors(result) (result)
#endif

