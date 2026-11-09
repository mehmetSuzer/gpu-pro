
#ifndef NDEBUG
#include "log.hpp"
#include "error.hpp"

static std::string vkResultToString(VkResult result)
{
    switch (result)
    {
        // Success

        case VK_SUCCESS:                                            return "Success";
        
        // More Action Needed
        
        case VK_NOT_READY:                                          return "Not ready";
        case VK_TIMEOUT:                                            return "Timeout";
        case VK_EVENT_SET:                                          return "Event set";
        case VK_EVENT_RESET:                                        return "Event reset";
        case VK_INCOMPLETE:                                         return "Incomplete";
        
        // Warning
        
        case VK_SUBOPTIMAL_KHR:                                     return "Suboptimal";
        case VK_PIPELINE_COMPILE_REQUIRED:                          return "Pipeline compile required";
        case VK_THREAD_IDLE_KHR:                                    return "Thread idle";
        case VK_THREAD_DONE_KHR:                                    return "Thread done";
        case VK_OPERATION_DEFERRED_KHR:                             return "Operation deferred";
        case VK_OPERATION_NOT_DEFERRED_KHR:                         return "Operation not deferred";
        case VK_INCOMPATIBLE_SHADER_BINARY_EXT:                     return "Incompatible shader binary";
        case VK_PIPELINE_BINARY_MISSING_KHR:                        return "Pipeline binary missing";
        
        // Error
        
        case VK_ERROR_OUT_OF_HOST_MEMORY:                           return "Out of host memory";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY:                         return "Out of device memory";
        case VK_ERROR_INITIALIZATION_FAILED:                        return "Initialisation failed";
        case VK_ERROR_DEVICE_LOST:                                  return "Device lost";
        case VK_ERROR_MEMORY_MAP_FAILED:                            return "Memory map failed";
        case VK_ERROR_LAYER_NOT_PRESENT:                            return "Layer not present";
        case VK_ERROR_EXTENSION_NOT_PRESENT:                        return "Extension not present";
        case VK_ERROR_FEATURE_NOT_PRESENT:                          return "Feature not present";
        case VK_ERROR_INCOMPATIBLE_DRIVER:                          return "Incompatible driver";
        case VK_ERROR_TOO_MANY_OBJECTS:                             return "Too many objects";
        case VK_ERROR_FORMAT_NOT_SUPPORTED:                         return "Format not supported";
        case VK_ERROR_FRAGMENTED_POOL:                              return "Fragmented pool";
        case VK_ERROR_UNKNOWN:                                      return "Unknown";
        case VK_ERROR_VALIDATION_FAILED:                            return "Validation failed";
        case VK_ERROR_OUT_OF_POOL_MEMORY:                           return "Out of pool memory";
        case VK_ERROR_INVALID_EXTERNAL_HANDLE:                      return "Invalid external handle";
        case VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS:               return "Invalid opaque capture address";
        case VK_ERROR_FRAGMENTATION:                                return "Fragmentation";
        case VK_ERROR_NOT_PERMITTED:                                return "Not permitted";
        case VK_ERROR_SURFACE_LOST_KHR:                             return "Surface lost";
        case VK_ERROR_NATIVE_WINDOW_IN_USE_KHR:                     return "Native window in use";
        case VK_ERROR_OUT_OF_DATE_KHR:                              return "Out of date";
        case VK_ERROR_INCOMPATIBLE_DISPLAY_KHR:                     return "Incompatible display";
        case VK_ERROR_INVALID_SHADER_NV:                            return "Invalid shader";
        case VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR:                return "Image usage not supported";
        case VK_ERROR_VIDEO_PICTURE_LAYOUT_NOT_SUPPORTED_KHR:       return "Video picture layout not supported";
        case VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR:    return "Video profile operation not supported";
        case VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR:       return "Video profile format not supported";
        case VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR:        return "Video profile codec not supported";
        case VK_ERROR_VIDEO_STD_VERSION_NOT_SUPPORTED_KHR:          return "Video std version not supported";
        case VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT: return "Invalid DRM format modifier plane layout";
        case VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT:                return "Present timing queue full";
        case VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT:          return "Full screen exclusive mode lost";
        case VK_ERROR_INVALID_VIDEO_STD_PARAMETERS_KHR:             return "Invalid video_std_parameters";
        case VK_ERROR_COMPRESSION_EXHAUSTED_EXT:                    return "Compression exhausted";
        case VK_ERROR_NOT_ENOUGH_SPACE_KHR:                         return "Not enough space";
        
        default:                                                    return "Unknown Vulkan result";
    }
}

VkResult __vkCheckErrorsImplementation(VkResult result, const char* filename, int line)
{
    if (result == VK_SUCCESS)
    {
        return result;
    }

    const std::string string = vkResultToString(result);
    if (result > 0)
    {
        Log::Warning("VULKAN", "{} | {} ({})", string, filename, line);
    }
    else
    {
        Log::Error("VULKAN", "{} | {} ({})", string, filename, line);
    }
    
    return result;
}
#endif

