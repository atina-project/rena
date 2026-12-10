#include "builtin/embedding_utils.h"

#include <algorithm>
#include <cmath>

using namespace rena;
using namespace rena::classifier_backend::builtin;

void embedding_utils::l2_normalize(std::vector<float>& vec) {
    double sum_sq = 0.0;
    for (float v : vec)
    {
        sum_sq += static_cast<double>(v) * v;
    }
    double norm = std::sqrt(sum_sq);
    if (norm > 1e-12)
    {
        for (float& v : vec)
        {
            v = static_cast<float>(v / norm);
        }
    }
    return;
}

double embedding_utils::dot_product(core::common::span<float> a, core::common::span<float> b) {
    double sum = 0.0;
    std::size_t size = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < size; ++i)
    {
        sum += static_cast<double>(a[i]) * b[i];
    }
    return sum;
}

std::vector<core::classification_result>
embedding_utils::temperature_softmax(core::common::span<double> raw_scores, double temperature,
                                     core::common::span<core::category_id_t> category_filter,
                                     std::optional<double> bg_score) {
    if (raw_scores.empty() || temperature <= 0.0)
    {
        return {};
    }

    double max_score = raw_scores.front();
    for (auto it_score : raw_scores)
    {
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

    std::vector<core::classification_result> results;
    results.reserve(raw_scores.size());

    for (core::category_id_t i = 0; i < raw_scores.size(); i++)
    {
        if (!category_filter.empty() && !category_filter.contains(i))
        {
            continue;
        }
        double score = std::exp((raw_scores[i] - max_score) / temperature) / denom;
        results.push_back({ i, score, raw_scores[i] });
    }

    return results;
}
