#include "rena/core/basic_text_normalizer.h"

#include "builtin/char_utils.h"

using namespace rena::core;

std::string basic_text_normalizer::normalize(std::string_view text, lang) const {
    std::string out;
    out.reserve(text.size());
    // pre reserve space

    bool pending_space = false;
    auto push_char = [&](char c) {
        if (pending_space)
        {
            out.push_back(' ');
            pending_space = false;
        }
        out.push_back(c);
    };

    const std::size_t n = text.size();
    std::size_t i = 0;
    while (i < n)
    {
        const auto b = static_cast<unsigned char>(text[i]);

        // 1. ASCII (0x00..0x7F)
        if (b < 0x80)
        {
            if (builtin::char_utils::is_ascii_space(b))
            {
                if (!out.empty())
                {
                    pending_space = true;
                }
            }
            else if (b >= 0x20 && b != 0x7F)
            {
                push_char(builtin::char_utils::to_lower_ascii(b));
            }
            // else: drop ASCII control characters
            i += 1;
            continue;
        }

        // 2. UTF-8 NBSP: U+00A0 (C2 A0)
        if (b == 0xC2 && i + 1 < n && static_cast<unsigned char>(text[i + 1]) == 0xA0)
        {
            if (!out.empty())
            {
                pending_space = true;
            }
            i += 2;
            continue;
        }

        // 3. UTF-8 CJK Fullwidth Space: U+3000 (E3 80 80)
        if (b == 0xE3 && i + 2 < n && static_cast<unsigned char>(text[i + 1]) == 0x80 &&
            static_cast<unsigned char>(text[i + 2]) == 0x80)
        {
            if (!out.empty())
            {
                pending_space = true;
            }
            i += 3;
            continue;
        }

        // 4. UTF-8 Zero-Width chars: U+200B..U+200D (E2 80 8B..8D)
        if (b == 0xE2 && i + 2 < n && static_cast<unsigned char>(text[i + 1]) == 0x80)
        {
            const auto b2 = static_cast<unsigned char>(text[i + 2]);
            if (b2 >= 0x8B && b2 <= 0x8D)
            {
                i += 3;
                continue;
            }
        }

        // 5. UTF-8 BOM (U+FEFF) & Fullwidth ASCII (U+FF01..U+FF5E)
        if (b == 0xEF && i + 2 < n)
        {
            const auto b1 = static_cast<unsigned char>(text[i + 1]);
            const auto b2 = static_cast<unsigned char>(text[i + 2]);
            if (b1 == 0xBB && b2 == 0xBF)
            {
                // BOM: skip
                i += 3;
                continue;
            }
            if (b1 == 0xBC && b2 >= 0x81 && b2 <= 0xBF)
            {
                // U+FF01..U+FF3F -> ASCII 0x21..0x5F ('!'..'_')
                push_char(builtin::char_utils::to_lower_ascii(static_cast<unsigned char>(b2 - 0x60)));
                i += 3;
                continue;
            }
            if (b1 == 0xBD && b2 >= 0x80 && b2 <= 0x9E)
            {
                // U+FF40..U+FF5E -> ASCII 0x60..0x7E ('`'..'~')
                push_char(static_cast<char>(b2 - 0x20));
                i += 3;
                continue;
            }
        }

        // 6. All other UTF-8 bytes pass through untouched
        push_char(text[i]);
        i += 1;
    }

    return out;
}
