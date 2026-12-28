#pragma once

#ifndef RENA_CLASSIFIER_BACKEND_RESULT_VALIDATOR_SOFTMAX_RESULT_VALIDATOR_H
#define RENA_CLASSIFIER_BACKEND_RESULT_VALIDATOR_SOFTMAX_RESULT_VALIDATOR_H

#include <memory>

#include "rena/classifier_backend/result_validator/result_validator_types.h"
#include "rena/core/category_registry.h"
#include "rena/core/common/span.h"
#include "rena/core/interface/result_validator_interface.h"
#include "rena/core/macros.h"
#include "rena/core/types.h"

namespace rena::classifier_backend::result_validator {

    class softmax_result_validator : public core::interface::result_validator_interface {
        public:
            using category_registry_shared_ptr = std::shared_ptr<const core::category_registry>;

        public:
            static std::shared_ptr<softmax_result_validator>
            create(const category_registry_shared_ptr& p_category_registry,
                   const softmax_result_validator_config& config = {});

        public:
            ~softmax_result_validator() override = default;
            RENA_DISABLE_COPY_CONSTRUCTOR(softmax_result_validator);
            RENA_DISABLE_MOVE_CONSTRUCTOR(softmax_result_validator);

            bool validate(core::common::span<core::classification_result> result,
                          core::lang = core::lang::UNKNOWN) const noexcept override;

        private:
            softmax_result_validator() = default;

            bool _init(const category_registry_shared_ptr& p_category_registry,
                       const softmax_result_validator_config& config);

            double _min_score;
            double _min_score_margin;
            double _min_single_score;
    }; // class softmax_result_validator

} // namespace rena::classifier_backend::result_validator

#endif // RENA_CLASSIFIER_BACKEND_RESULT_VALIDATOR_SOFTMAX_RESULT_VALIDATOR_H
