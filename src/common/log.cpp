#include "common/log.h"

#include <cstdarg>
#include <cstdio>
#include <mutex>

namespace ds {

bool g_verbose = false;

static std::mutex& err_mutex() {
    static std::mutex m;
    return m;
}
static std::string& err_storage() {
    static std::string s;
    return s;
}

void set_last_error(const std::string& msg) {
    std::lock_guard<std::mutex> lock(err_mutex());
    err_storage() = msg;
}

const char* last_error() {
    std::lock_guard<std::mutex> lock(err_mutex());
    return err_storage().c_str();
}

static void vlog(const char* prefix, const char* fmt, va_list ap) {
    if (!g_verbose) return;
    std::fprintf(stderr, "[%s] ", prefix);
    std::vfprintf(stderr, fmt, ap);
    std::fprintf(stderr, "\n");
}

void log_info(const char* fmt, ...) {
    va_list ap; va_start(ap, fmt); vlog("ds", fmt, ap); va_end(ap);
}
void log_warn(const char* fmt, ...) {
    va_list ap; va_start(ap, fmt); vlog("ds:W", fmt, ap); va_end(ap);
}
void log_error(const char* fmt, ...) {
    std::fprintf(stderr, "[ds:E] ");
    va_list ap; va_start(ap, fmt); std::vfprintf(stderr, fmt, ap); va_end(ap);
    std::fprintf(stderr, "\n");
}

} // namespace ds
