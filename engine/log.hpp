
#pragma once

#include <iostream>
#include <format>
#include <string>
#include <chrono>
#include <mutex>

class Log
{
public:
    enum class Severity
    {
        Verbose,
        Info,
        Warning,
        Error,
    };
 
    template <typename... Args>
    static void Verbose(const std::string& category, std::format_string<Args...> format, Args&&... args) noexcept
    {
        Internal(Severity::Verbose, category, format, std::forward<Args>(args)...);
    }

    template <typename... Args>
    static void Info(const std::string& category, std::format_string<Args...> format, Args&&... args) noexcept
    {
        Internal(Severity::Info, category, format, std::forward<Args>(args)...);
    }

    template <typename... Args>
    static void Warning(const std::string& category, std::format_string<Args...> format, Args&&... args) noexcept
    {
        Internal(Severity::Warning, category, format, std::forward<Args>(args)...);
    }

    template <typename... Args>
    static void Error(const std::string& category, std::format_string<Args...> format, Args&&... args) noexcept
    {
        Internal(Severity::Error, category, format, std::forward<Args>(args)...);
    }

private:
    Log() = delete;
    ~Log() = delete;
    Log(const Log&) = delete;
    Log& operator=(const Log&) = delete;
    Log(Log&&) = delete;
    Log& operator=(Log&&) = delete;

    static std::mutex& GetMutex() noexcept
    {
        static std::mutex mutex;
        return mutex;
    }

    template <typename... Args>
    static void Internal(Severity severity, const std::string& category, std::format_string<Args...> format, Args&&... args) noexcept
    {
        const std::string severityName = 
            (severity == Severity::Verbose) ? "VERBOSE" :
            (severity == Severity::Info)    ? "INFO"    :
            (severity == Severity::Warning) ? "WARNING" :
            (severity == Severity::Error)   ? "ERROR"   : "ERROR";

        const std::chrono::system_clock::time_point now = std::chrono::system_clock::now();
        const std::chrono::sys_days date = std::chrono::floor<std::chrono::days>(now);
        const std::chrono::hh_mm_ss timeOfDay{now - date};
        
        const long long hours = timeOfDay.hours().count();
        const long long minutes = timeOfDay.minutes().count();
        const long long seconds = timeOfDay.seconds().count();
        const long long milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(timeOfDay.subseconds()).count();

        const std::string message = std::format("[{:02}:{:02}:{:02}:{:04}] [{:7}] [{:10}] {}", 
            hours, minutes, seconds, milliseconds, severityName, category, std::format(format, std::forward<Args>(args)...));

        const std::lock_guard<std::mutex> lock(GetMutex());
        std::cout << message << '\n';
    }
};

