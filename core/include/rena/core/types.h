#pragma once

#ifndef RENA_CORE_TYPES_H
#define RENA_CORE_TYPES_H

#include <cstdint>
#include <limits>
#include <string>

namespace rena::core {

    // clang-format off

    enum class lang : uint8_t {
        UNKNOWN,
        AF, AM, AR, AS, AZ, BE, BG, BN,
        BR, BS, CA, CS, CY, DA, DE, EL,
        EN, EO, ES, ET, EU, FA, FI, FR,
        FY, GA, GD, GL, GU, HA, HE, HI,
        HR, HU, HY, ID, IS, IT, JA, JV,
        KA, KK, KM, KN, KO, KU, KY, LA,
        LO, LT, LV, MG, MK, ML, MN, MR,
        MS, MY, NE, NL, NO, OM, OR, PA,
        PL, PS, PT, RO, RU, SA, SD, SI,
        SK, SL, SO, SQ, SR, SU, SV, SW,
        TA, TE, TH, TL, TR, UG, UK, UR,
        UZ, VI, XH, YI, ZH,
        UNIVERSAL
    }; // enum class lang : uint8_t

#if defined(RENA_CATEGORY_ID_T_USE_UINT16)
    using category_id_t = uint16_t;
#elif defined(RENA_CATEGORY_ID_T_USE_UINT32)
    using category_id_t = uint32_t;
#elif defined(RENA_CATEGORY_ID_T_USE_UINT64)
    using category_id_t = uint64_t;
#else
    using category_id_t = uint32_t;
#endif

    struct category {
        std::string name;
        std::string description;
        std::string prompt;

        static inline constexpr category_id_t INVALID_CATEGORY_ID = std::numeric_limits<category_id_t>::max();
    }; // struct category

    struct classification_input {
        std::string text;
        std::string normalized_text;
        lang lang_hint = lang::UNKNOWN;
    }; // struct classification_input

    struct classification_result {
        category_id_t category_id;
        double score;
        double raw_score;
    }; // struct classification_result

    struct lang_detection_result {
        lang detected_lang = lang::UNKNOWN;
        double confidence = 0;
    }; // struct lang_detection_result

    // clang-format on

} // namespace rena::core

#endif // RENA_CORE_TYPES_H
