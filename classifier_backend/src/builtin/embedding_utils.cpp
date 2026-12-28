#include "builtin/embedding_utils.h"

#include <algorithm>
#include <cmath>

using namespace rena;
using namespace rena::classifier_backend::builtin;

bool embedding_utils::l2_normalize(std::vector<float>& vec) noexcept {
    if (vec.empty())
    {
        return false;
    }

    double sum_sq = 0.0;
    for (float v : vec)
    {
        if (!std::isfinite(v))
        {
            return false;
        }
        sum_sq += static_cast<double>(v) * v;
    }
    double norm = std::sqrt(sum_sq);
    if (!std::isfinite(norm) || norm <= 1e-12)
    {
        return false;
    }

    const double inv_norm = 1.0 / norm;
    for (float& v : vec)
    {
        v = static_cast<float>(v * inv_norm);
    }

    return true;
}

std::optional<double> embedding_utils::dot_product(core::common::span<float> a, core::common::span<float> b) noexcept {
    if (a.empty() || a.size() != b.size())
    {
        return std::nullopt;
    }

    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        sum += static_cast<double>(a[i]) * b[i];
    }

    if (!std::isfinite(sum))
    {
        return std::nullopt;
    }

    return sum;
}

std::vector<core::classification_result>
embedding_utils::temperature_softmax(core::common::span<double> raw_scores, double temperature,
                                     core::common::span<core::category_id_t> category_filter,
                                     std::optional<double> bg_score) {
    if (raw_scores.empty() || raw_scores.size() >= core::category::INVALID_CATEGORY_ID || !std::isfinite(temperature) ||
        temperature <= 0.0)
    {
        return {};
    }
    if (bg_score.has_value() && !std::isfinite(*bg_score))
    {
        return {};
    }

    double max_score = raw_scores.front();
    for (auto it_score : raw_scores)
    {
        if (!std::isfinite(it_score))
        {
            return {};
        }
        max_score = std::max(max_score, it_score);
    }
    if (bg_score.has_value())
    {
        max_score = std::max(max_score, *bg_score);
    }

    double denom = bg_score.has_value() ? std::exp((*bg_score - max_score) / temperature) : 0.0;
    for (auto it_score : raw_scores)
    {
        denom += std::exp((it_score - max_score) / temperature);
    }
    if (!std::isfinite(denom) || denom <= 0.0)
    {
        return {};
    }

    std::vector<core::classification_result> results;
    results.reserve(category_filter.empty() ? raw_scores.size() : std::min(raw_scores.size(), category_filter.size()));

    for (std::size_t i = 0; i < raw_scores.size(); ++i)
    {
        const auto category_id = static_cast<core::category_id_t>(i);
        if (!category_filter.empty() && !category_filter.contains(category_id))
        {
            continue;
        }
        double score = std::exp((raw_scores[i] - max_score) / temperature) / denom;
        results.push_back({ category_id, score, raw_scores[i] });
    }

    return results;
}
