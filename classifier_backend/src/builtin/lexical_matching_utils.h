#pragma once

#ifndef RENA_CLASSIFIER_BACKEND_BUILTIN_LEXICAL_MATCHING_UTILS_H
#define RENA_CLASSIFIER_BACKEND_BUILTIN_LEXICAL_MATCHING_UTILS_H

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "rena/classifier_backend/lexical/lexical_types.h"

namespace rena::classifier_backend::builtin::lexical_matching_utils {

    // clang-format off

    struct raw_hit {
        lexical::keyword_id_t keyword_id;
        std::size_t begin_pos;
        std::size_t end_pos;
    }; // struct raw_hit

    // clang-format on

    inline double calc_term_frequency_scale(std::size_t tf, lexical::tf_mode mode, float bm25_k1) noexcept {
        if (tf <= 1)
        {
            return 1.0;
        }

        switch (mode)
        {
            case lexical::tf_mode::BINARY:
                return 1.0;
            case lexical::tf_mode::LOG:
                return 1.0 + std::log(static_cast<double>(tf));
            case lexical::tf_mode::BM25: {
                const double d_tf = static_cast<double>(tf);
                const double k1 = (bm25_k1 > 0.0f) ? static_cast<double>(bm25_k1) : 1.2;
                return (d_tf * (k1 + 1.0)) / (d_tf + k1);
            }
            case lexical::tf_mode::RAW:
            default:
                return static_cast<double>(tf);
        }
    }

    inline std::size_t resolve_hit_overlaps(raw_hit* p_hits, std::size_t n_hits, lexical::overlap_mode mode) noexcept {
        if (n_hits <= 1 || mode == lexical::overlap_mode::ALL)
        {
            return n_hits;
        } // keep all hits

        // *hits & n_hits are read from ac match ctx

        std::sort(p_hits, p_hits + n_hits, [](const raw_hit& a, const raw_hit& b) {
            if (a.begin_pos != b.begin_pos)
            {
                return a.begin_pos < b.begin_pos;
            }
            return a.end_pos > b.end_pos;
        }); // order by start byte ascending
        // then longer span first so covering/longest patterns precede shorter ones.

        std::size_t n_hits_left = 0;

        if (mode == lexical::overlap_mode::SUPPRESS_CONTAINED)
        {
            // Since begin_pos is non-decreasing, any earlier hit j < i has b_j <= b_i.
            // Thus hit i is completely contained in some earlier hit iff e_i <= max_{j < i} e_j.

            std::size_t max_end = 0;
            for (std::size_t i = 0; i < n_hits; i++)
            {
                if (p_hits[i].end_pos > max_end)
                {
                    max_end = p_hits[i].end_pos;
                    p_hits[n_hits_left] = p_hits[i];
                    n_hits_left++;
                }
            }
        } // SUPPRESS_CONTAINED
        else
        {
            std::size_t occupied_end = 0;
            for (std::size_t i = 0; i < n_hits; i++)
            {
                if (p_hits[i].begin_pos >= occupied_end)
                {
                    occupied_end = p_hits[i].end_pos;
                    p_hits[n_hits_left] = p_hits[i];
                    n_hits_left++;
                }
            }
        } // LEFTMOST_LONGEST

        return n_hits_left;
    }

} // namespace rena::classifier_backend::builtin::lexical_matching_utils

#endif // RENA_CLASSIFIER_BACKEND_BUILTIN_LEXICAL_MATCHING_UTILS_H
