#include "rena/classifier_backend/result_validator/softmax_result_validator.h"

#include <algorithm>
#include <cmath>

using namespace rena;
using namespace rena::classifier_backend::result_validator;

std::shared_ptr<softmax_result_validator>
softmax_result_validator::create(const softmax_result_validator::category_registry_shared_ptr& p_category_registry,
                                 const softmax_result_validator_config& config) {
    std::shared_ptr<softmax_result_validator> p_instance(new softmax_result_validator());
    if (!p_instance->_init(p_category_registry, config))
    {
        return nullptr;
    }
    return p_instance;
}

bool softmax_result_validator::validate(core::common::span<core::classification_result> results,
                                        core::lang) const noexcept {
    if (results.empty())
    {
        return false;
    }

    if (results.size() == 1)
    {
        double p1 = results[0].score;
        return (p1 >= this->_min_single_score && ((p1 * 2 - 1) >= this->_min_score_margin));
    }

    double p1 = results[0].score;
    double p2 = results[1].score;
    if (p1 <= p2 || p1 < this->_min_score || (p1 - p2) < this->_min_score_margin)
    {
        return false;
    }
    double score_sum = 0;
    for (const auto& it : results)
    {
        score_sum += it.score;
    }
    return ((p1 - std::max(0.0, 1.0 - score_sum)) >= this->_min_score_margin);
    // p1 - hidden_mass >= min_score_margin
}

bool softmax_result_validator::_init(const softmax_result_validator::category_registry_shared_ptr& p_category_registry,
                                     const softmax_result_validator_config& config) {
    if (!p_category_registry || p_category_registry->size() < 2)
    {
        return false;
    } // single category causes 1.0 score after softmax
    if (!std::isfinite(config.min_score) || config.min_score < 0 || config.min_score > 1)
    {
        return false;
    }
    if (!std::isfinite(config.min_score_margin) || config.min_score_margin <= 0 || config.min_score_margin > 1)
    {
        return false;
    }
    if (!std::isfinite(config.min_single_score) || config.min_single_score <= 0.5 || config.min_single_score > 1)
    {
        return false;
    } // min single score must be greater than 0.5

    this->_min_score = config.min_score;
    this->_min_score_margin = config.min_score_margin;
    this->_min_single_score = config.min_single_score;

    return true;
}
