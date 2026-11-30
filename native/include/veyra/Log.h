#pragma once

// Minimal stand-in for Veyra's Logger: the forked NGX files only need these
// four calls, and the full logger drags in Veyra's diagnostics subsystem.

#include <string>

namespace veyra::log {

void trace(const char* component, const std::string& message);
void info(const char* component, const std::string& message);
void warn(const char* component, const std::string& message);
void error(const char* component, const std::string& message);

const std::string& lastError();

} // namespace veyra::log
