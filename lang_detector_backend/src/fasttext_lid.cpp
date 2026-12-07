#include "rena/lang_detector_backend/fasttext_lid.h"

#include "builtin/char_utils.h"
#include "fasttext.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <vector>

using namespace rena;
using namespace rena::lang_detector_backend;
namespace fs = std::filesystem;

std::shared_ptr<fasttext_lid> fasttext_lid::create(const fs::path& model_path, uint32_t max_detect_bytes) {
    std::shared_ptr<fasttext_lid> p_instance(new fasttext_lid());
    if (!p_instance->_init(model_path, max_detect_bytes))
    {
        return nullptr;
    }
    return p_instance;
}

fasttext_lid::~fasttext_lid() {
    this->_model.reset();
    return;
}

core::lang_detection_result fasttext_lid::detect(std::string_view text) const {
    if (!this->_model || text.empty())
    {
        return {};
    }

    std::size_t limit = std::min(text.size(), static_cast<std::size_t>(this->_max_detect_bytes));
    if (limit < text.size())
    {
        while (limit > 0 && (static_cast<unsigned char>(text[limit]) & 0xC0) == 0x80)
        {
            limit--;
        }
    } // cut lands on a UTF-8 continuation byte
    const std::string_view slice = text.substr(0, limit);

    thread_local std::vector<int32_t> words;
    thread_local std::vector<int32_t> labels;
    thread_local fasttext::Predictions predictions;
    words.clear();
    labels.clear();
    predictions.clear();

    this->_dict->getStringNoNewline(slice, words, labels);
    this->_model->predict(1, words, predictions, 0);
    if (predictions.empty())
    {
        return {};
    } // failed to predict

    const double confidence = std::clamp(std::exp(static_cast<double>(predictions[0].first)), 0.0, 1.0);
    const int32_t label_id = predictions[0].second;
    const core::lang detected_lang = (label_id >= 0 && static_cast<std::size_t>(label_id) < this->_lang_id_table.size())
                                         ? this->_lang_id_table[label_id]
                                         : core::lang::UNKNOWN;

    return { detected_lang, confidence };
}

uint32_t fasttext_lid::get_max_detect_bytes() const noexcept { return this->_max_detect_bytes; }

core::lang fasttext_lid::_parse_lang(std::string_view label, std::string_view prefix) noexcept {
    if (label.size() > prefix.size() && label.substr(0, prefix.size()) == prefix)
    {
        label.remove_prefix(prefix.size());
    }

    if (label.size() == 2)
    {
        const uint16_t code = builtin::char_utils::pack_code2(builtin::char_utils::to_lower_ascii(label[0]),
                                                              builtin::char_utils::to_lower_ascii(label[1]));
        switch (code)
        {
            case builtin::char_utils::pack_code2('a', 'f'):
                return core::lang::AF;
            case builtin::char_utils::pack_code2('a', 'm'):
                return core::lang::AM;
            case builtin::char_utils::pack_code2('a', 'r'):
                return core::lang::AR;
            case builtin::char_utils::pack_code2('a', 's'):
                return core::lang::AS;
            case builtin::char_utils::pack_code2('a', 'z'):
                return core::lang::AZ;
            case builtin::char_utils::pack_code2('b', 'e'):
                return core::lang::BE;
            case builtin::char_utils::pack_code2('b', 'g'):
                return core::lang::BG;
            case builtin::char_utils::pack_code2('b', 'n'):
                return core::lang::BN;
            case builtin::char_utils::pack_code2('b', 'r'):
                return core::lang::BR;
            case builtin::char_utils::pack_code2('b', 's'):
                return core::lang::BS;
            case builtin::char_utils::pack_code2('c', 'a'):
                return core::lang::CA;
            case builtin::char_utils::pack_code2('c', 's'):
                return core::lang::CS;
            case builtin::char_utils::pack_code2('c', 'y'):
                return core::lang::CY;
            case builtin::char_utils::pack_code2('d', 'a'):
                return core::lang::DA;
            case builtin::char_utils::pack_code2('d', 'e'):
                return core::lang::DE;
            case builtin::char_utils::pack_code2('e', 'l'):
                return core::lang::EL;
            case builtin::char_utils::pack_code2('e', 'n'):
                return core::lang::EN;
            case builtin::char_utils::pack_code2('e', 'o'):
                return core::lang::EO;
            case builtin::char_utils::pack_code2('e', 's'):
                return core::lang::ES;
            case builtin::char_utils::pack_code2('e', 't'):
                return core::lang::ET;
            case builtin::char_utils::pack_code2('e', 'u'):
                return core::lang::EU;
            case builtin::char_utils::pack_code2('f', 'a'):
                return core::lang::FA;
            case builtin::char_utils::pack_code2('f', 'i'):
                return core::lang::FI;
            case builtin::char_utils::pack_code2('f', 'r'):
                return core::lang::FR;
            case builtin::char_utils::pack_code2('f', 'y'):
                return core::lang::FY;
            case builtin::char_utils::pack_code2('g', 'a'):
                return core::lang::GA;
            case builtin::char_utils::pack_code2('g', 'd'):
                return core::lang::GD;
            case builtin::char_utils::pack_code2('g', 'l'):
                return core::lang::GL;
            case builtin::char_utils::pack_code2('g', 'u'):
                return core::lang::GU;
            case builtin::char_utils::pack_code2('h', 'a'):
                return core::lang::HA;
            case builtin::char_utils::pack_code2('h', 'e'):
                return core::lang::HE;
            case builtin::char_utils::pack_code2('h', 'i'):
                return core::lang::HI;
            case builtin::char_utils::pack_code2('h', 'r'):
                return core::lang::HR;
            case builtin::char_utils::pack_code2('h', 'u'):
                return core::lang::HU;
            case builtin::char_utils::pack_code2('h', 'y'):
                return core::lang::HY;
            case builtin::char_utils::pack_code2('i', 'd'):
                return core::lang::ID;
            case builtin::char_utils::pack_code2('i', 's'):
                return core::lang::IS;
            case builtin::char_utils::pack_code2('i', 't'):
                return core::lang::IT;
            case builtin::char_utils::pack_code2('j', 'a'):
                return core::lang::JA;
            case builtin::char_utils::pack_code2('j', 'v'):
                return core::lang::JV;
            case builtin::char_utils::pack_code2('k', 'a'):
                return core::lang::KA;
            case builtin::char_utils::pack_code2('k', 'k'):
                return core::lang::KK;
            case builtin::char_utils::pack_code2('k', 'm'):
                return core::lang::KM;
            case builtin::char_utils::pack_code2('k', 'n'):
                return core::lang::KN;
            case builtin::char_utils::pack_code2('k', 'o'):
                return core::lang::KO;
            case builtin::char_utils::pack_code2('k', 'u'):
                return core::lang::KU;
            case builtin::char_utils::pack_code2('k', 'y'):
                return core::lang::KY;
            case builtin::char_utils::pack_code2('l', 'a'):
                return core::lang::LA;
            case builtin::char_utils::pack_code2('l', 'o'):
                return core::lang::LO;
            case builtin::char_utils::pack_code2('l', 't'):
                return core::lang::LT;
            case builtin::char_utils::pack_code2('l', 'v'):
                return core::lang::LV;
            case builtin::char_utils::pack_code2('m', 'g'):
                return core::lang::MG;
            case builtin::char_utils::pack_code2('m', 'k'):
                return core::lang::MK;
            case builtin::char_utils::pack_code2('m', 'l'):
                return core::lang::ML;
            case builtin::char_utils::pack_code2('m', 'n'):
                return core::lang::MN;
            case builtin::char_utils::pack_code2('m', 'r'):
                return core::lang::MR;
            case builtin::char_utils::pack_code2('m', 's'):
                return core::lang::MS;
            case builtin::char_utils::pack_code2('m', 'y'):
                return core::lang::MY;
            case builtin::char_utils::pack_code2('n', 'e'):
                return core::lang::NE;
            case builtin::char_utils::pack_code2('n', 'l'):
                return core::lang::NL;
            case builtin::char_utils::pack_code2('n', 'o'):
                return core::lang::NO;
            case builtin::char_utils::pack_code2('n', 'b'):
                return core::lang::NO; // Norwegian Bokmal
            case builtin::char_utils::pack_code2('n', 'n'):
                return core::lang::NO; // Norwegian Nynorsk
            case builtin::char_utils::pack_code2('o', 'm'):
                return core::lang::OM;
            case builtin::char_utils::pack_code2('o', 'r'):
                return core::lang::OR;
            case builtin::char_utils::pack_code2('p', 'a'):
                return core::lang::PA;
            case builtin::char_utils::pack_code2('p', 'l'):
                return core::lang::PL;
            case builtin::char_utils::pack_code2('p', 's'):
                return core::lang::PS;
            case builtin::char_utils::pack_code2('p', 't'):
                return core::lang::PT;
            case builtin::char_utils::pack_code2('r', 'o'):
                return core::lang::RO;
            case builtin::char_utils::pack_code2('r', 'u'):
                return core::lang::RU;
            case builtin::char_utils::pack_code2('s', 'a'):
                return core::lang::SA;
            case builtin::char_utils::pack_code2('s', 'd'):
                return core::lang::SD;
            case builtin::char_utils::pack_code2('s', 'i'):
                return core::lang::SI;
            case builtin::char_utils::pack_code2('s', 'k'):
                return core::lang::SK;
            case builtin::char_utils::pack_code2('s', 'l'):
                return core::lang::SL;
            case builtin::char_utils::pack_code2('s', 'o'):
                return core::lang::SO;
            case builtin::char_utils::pack_code2('s', 'q'):
                return core::lang::SQ;
            case builtin::char_utils::pack_code2('s', 'r'):
                return core::lang::SR;
            case builtin::char_utils::pack_code2('s', 'u'):
                return core::lang::SU;
            case builtin::char_utils::pack_code2('s', 'v'):
                return core::lang::SV;
            case builtin::char_utils::pack_code2('s', 'w'):
                return core::lang::SW;
            case builtin::char_utils::pack_code2('t', 'a'):
                return core::lang::TA;
            case builtin::char_utils::pack_code2('t', 'e'):
                return core::lang::TE;
            case builtin::char_utils::pack_code2('t', 'h'):
                return core::lang::TH;
            case builtin::char_utils::pack_code2('t', 'l'):
                return core::lang::TL;
            case builtin::char_utils::pack_code2('t', 'r'):
                return core::lang::TR;
            case builtin::char_utils::pack_code2('u', 'g'):
                return core::lang::UG;
            case builtin::char_utils::pack_code2('u', 'k'):
                return core::lang::UK;
            case builtin::char_utils::pack_code2('u', 'r'):
                return core::lang::UR;
            case builtin::char_utils::pack_code2('u', 'z'):
                return core::lang::UZ;
            case builtin::char_utils::pack_code2('v', 'i'):
                return core::lang::VI;
            case builtin::char_utils::pack_code2('x', 'h'):
                return core::lang::XH;
            case builtin::char_utils::pack_code2('y', 'i'):
                return core::lang::YI;
            case builtin::char_utils::pack_code2('z', 'h'):
                return core::lang::ZH;
            default:
                return core::lang::UNKNOWN;
        }
    }

    if (label == "yue" || label == "wuu" || label == "lzh")
    {
        return core::lang::ZH;
    }

    return core::lang::UNKNOWN;
}

bool fasttext_lid::_init(const fs::path& model_path, uint32_t max_detect_bytes) {
    if (max_detect_bytes < 4)
    {
        return false;
    } // too small

    try
    {
        this->_model = std::make_unique<fasttext::FastText>();
        this->_model->loadModel(model_path.string());
        const auto& args = this->_model->getArgs();
        if (args.model != fasttext::model_name::sup)
        {
            this->_model.reset();
            return false;
        } // not supervised model

        this->_dict = this->_model->getDictionary();
        this->_max_detect_bytes = max_detect_bytes;

        const int32_t n_labels = this->_dict->nlabels();
        this->_lang_id_table.resize(n_labels);
        for (int32_t i = 0; i < n_labels; i++)
        {
            this->_lang_id_table[i] = this->_parse_lang(this->_dict->getLabel(i), args.label);
        }
    }
    catch (const std::exception&)
    {
        this->_model.reset();
        this->_dict.reset();
        this->_lang_id_table.clear();
        return false;
    }
    return true;
}
