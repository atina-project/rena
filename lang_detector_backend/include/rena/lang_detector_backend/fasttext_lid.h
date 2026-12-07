#pragma once

#ifndef RENA_LANG_DETECTOR_BACKEND_FASTTEXT_LID_H
#define RENA_LANG_DETECTOR_BACKEND_FASTTEXT_LID_H

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

#include "rena/core/interface/lang_detector_interface.h"
#include "rena/core/macros.h"
#include "rena/core/types.h"

namespace fasttext {
    class FastText;
    class Dictionary;
} // namespace fasttext

namespace rena::lang_detector_backend {

    class fasttext_lid : public core::interface::lang_detector_interface {
        public:
            static std::shared_ptr<fasttext_lid> create(const std::filesystem::path& model_path,
                                                        uint32_t max_detect_bytes = 512);

        public:
            ~fasttext_lid() override;
            RENA_DISABLE_COPY_CONSTRUCTOR(fasttext_lid);
            RENA_DISABLE_MOVE_CONSTRUCTOR(fasttext_lid);

            core::lang_detection_result detect(std::string_view text) const override;

            uint32_t get_max_detect_bytes() const noexcept;

        private:
            static core::lang _parse_lang(std::string_view label, std::string_view prefix) noexcept;

        private:
            fasttext_lid() = default;

            bool _init(const std::filesystem::path& model_path, uint32_t max_detect_bytes);

            std::unique_ptr<fasttext::FastText> _model;
            std::shared_ptr<const fasttext::Dictionary> _dict;
            std::vector<core::lang> _lang_id_table;
            uint32_t _max_detect_bytes = 512;
    }; // class fasttext_lid

} // namespace rena::lang_detector_backend

#endif // RENA_LANG_DETECTOR_BACKEND_FASTTEXT_LID_H
