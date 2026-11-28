// GlibcCompat.cpp — Weak C23 strtol-family shims for linking GLIBC 2.38+ prebuilt
// LLVM-21 static libraries (third_party/prebuilts/llvm-21) on GLIBC < 2.38 hosts.
// Compiles to an empty translation unit on GLIBC >= 2.38 or non-GLIBC platforms.

#include <cstdlib>

#if defined(__GLIBC__) && (__GLIBC__ == 2 && __GLIBC_MINOR__ < 38)
extern "C" {

__attribute__((weak)) long __isoc23_strtol(const char* nptr, char** endptr, int base) {
    return std::strtol(nptr, endptr, base);
}

__attribute__((weak)) long long __isoc23_strtoll(const char* nptr, char** endptr, int base) {
    return std::strtoll(nptr, endptr, base);
}

__attribute__((weak)) unsigned long __isoc23_strtoul(const char* nptr, char** endptr, int base) {
    return std::strtoul(nptr, endptr, base);
}

__attribute__((weak)) unsigned long long __isoc23_strtoull(const char* nptr, char** endptr, int base) {
    return std::strtoull(nptr, endptr, base);
}

} // extern "C"
#endif
