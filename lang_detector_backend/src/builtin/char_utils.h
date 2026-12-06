#pragma once

#ifndef RENA_LANG_DETECTOR_BACKEND_BUILTIN_CHAR_UTILS_H
#define RENA_LANG_DETECTOR_BACKEND_BUILTIN_CHAR_UTILS_H

#include <cstdint>

namespace rena::lang_detector_backend::builtin::char_utils {

    constexpr char to_lower_ascii(unsigned char c) noexcept {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c);
    }

    constexpr uint16_t pack_code2(char c0, char c1) noexcept {
        return static_cast<uint16_t>((static_cast<uint16_t>(static_cast<unsigned char>(c0)) << 8) |
                                     static_cast<unsigned char>(c1));
    }

} // namespace rena::lang_detector_backend::builtin::char_utils

#endif // RENA_LANG_DETECTOR_BACKEND_BUILTIN_CHAR_UTILS_H
