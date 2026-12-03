#pragma once

#ifndef RENA_CORE_BUILTIN_CHAR_UTILS_H
#define RENA_CORE_BUILTIN_CHAR_UTILS_H

namespace rena::core::builtin::char_utils {

    constexpr bool is_ascii_space(unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
    }

    constexpr char to_lower_ascii(unsigned char c) noexcept {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c);
    }

} // namespace rena::core::builtin::char_utils

#endif // RENA_CORE_BUILTIN_CHAR_UTILS_H
