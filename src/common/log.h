#pragma once

#include <string>
#include <cstdarg>

namespace ds {

// Global last-error string (C ABI ds_last_error()).
void        set_last_error(const std::string& msg);
const char* last_error();

// Simple stderr logger; enabled by ds_options.verbose.
extern bool g_verbose;
void log_info(const char* fmt, ...);
void log_warn(const char* fmt, ...);
void log_error(const char* fmt, ...);

} // namespace ds
