#include "veyra/Log.h"
#include "veyra/NgxResult.h"

#include <cstdio>
#include <format>
#include <mutex>

namespace {

std::mutex gLogMutex;
std::string gLastError;

void write(const char* level, const char* component, const std::string& message)
{
    std::lock_guard lock(gLogMutex);
    std::fprintf(stderr, "[veyra-cam %s] %s: %s\n", level, component, message.c_str());
    std::fflush(stderr);
}

} // namespace

namespace veyra::log {

void trace(const char*, const std::string&) {}

void info(const char* component, const std::string& message) { write("info", component, message); }

void warn(const char* component, const std::string& message) { write("warn", component, message); }

void error(const char* component, const std::string& message)
{
    write("error", component, message);
    std::lock_guard lock(gLogMutex);
    gLastError = std::format("{}: {}", component, message);
}

const std::string& lastError() { return gLastError; }

} // namespace veyra::log

namespace veyra {

std::string hresultString(long hr) { return std::format("0x{:08X}", static_cast<unsigned long>(hr)); }

std::string ngxResultString(uint64_t result) { return std::format("0x{:X}", result); }

} // namespace veyra
