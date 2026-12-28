#include "rena/classifier_backend/result_validator/cosine_similarity_result_validator.h"

#include <algorithm>
#include <cmath>

using namespace rena;
using namespace rena::classifier_backend::result_validator;

std::shared_ptr<cosine_similarity_result_validator> cosine_similarity_result_validator::create(
    const cosine_similarity_result_validator::category_registry_shared_ptr& p_category_registry,
    const cosine_similarity_result_validator_config& config, bool allow_single_category) {
    std::shared_ptr<cosine_similarity_result_validator> p_instance(new cosine_similarity_result_validator());
    if (!p_instance->_init(p_category_registry, config, allow_single_category))
    {
        return nullptr;
    }
    return p_instance;
}

bool cosine_similarity_result_validator::validate(core::common::span<core::classification_result> results,
                                                  core::lang) const noexcept {
    if (results.empty())
    {
        return false;
    }

    if (results.size() == 1)
    {
        if (this->_n_categories == 1)
        {
            return results[0].raw_score >= this->_min_single_similarity;
        } // single category allowed on create

        return (results[0].raw_score >= this->_min_single_similarity &&
                results[0].score >= this->_min_single_softmax_score);
    } // single result

    double s1 = results[0].raw_score;
    double s2 = results[1].raw_score;
    if (s1 <= s2 || s1 < this->_min_similarity || (s1 - s2) < this->_min_similarity_margin)
    {
        return false;
    }

    if (results.size() == this->_n_categories)
    {
        return true;
    }
    else
    {
        double softmax_score_sum = 0;
        for (const auto& it : results)
        {
            softmax_score_sum += it.score;
        }
        return (results[0].score >= this->_min_hidden_ratio * std::max(0.0, 1.0 - softmax_score_sum));
    }
}

bool cosine_similarity_result_validator::_init(
    const cosine_similarity_result_validator::category_registry_shared_ptr& p_category_registry,
    const cosine_similarity_result_validator_config& config, bool allow_single_category) {
    if (!p_category_registry || p_category_registry->empty())
    {
        return false;
    }
    if (p_category_registry->size() == 1 && !allow_single_category)
    {
        return false;
    } // single category not allowed but only one category in registry
    if (!std::isfinite(config.min_similarity) || config.min_similarity < -1 || config.min_similarity > 1)
    {
        return false;
    }
    if (!std::isfinite(config.min_similarity_margin) || config.min_similarity_margin <= 0 ||
        config.min_similarity_margin > 2)
    {
        return false;
    }
    if (!std::isfinite(config.min_single_similarity) || config.min_single_similarity < -1 ||
        config.min_single_similarity > 1)
    {
        return false;
    }
    if (!std::isfinite(config.min_single_softmax_score) || config.min_single_softmax_score <= 0.5 ||
        config.min_single_softmax_score > 1)
    {
        return false;
    } // softmax score: (0.5, 1.0]
    if (!std::isfinite(config.min_hidden_ratio) || config.min_hidden_ratio <= 1)
    {
        return false;
    }

    this->_min_similarity = config.min_similarity;
    this->_min_similarity_margin = config.min_similarity_margin;
    this->_min_single_similarity = config.min_single_similarity;
    this->_min_single_softmax_score = config.min_single_softmax_score;
    this->_min_hidden_ratio = config.min_hidden_ratio;
    this->_n_categories = p_category_registry->size();

    return true;
}
