#include "rena/tools/lexical_trainer/builtin_feature_sinks.h"

#include <cstring>
#include <iomanip>
#include <limits>
#include <utility>

using namespace rena::tools::lexical_trainer;

namespace {

    void write_u32_le(uint8_t* p, uint32_t v) noexcept {
        p[0] = static_cast<uint8_t>(v & 0xFFU);
        p[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
        p[2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
        p[3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
    }

    void write_u64_le(uint8_t* p, uint64_t v) noexcept {
        for (int i = 0; i < 8; i++)
        {
            p[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFU);
        }
    }

    void write_f32_le(uint8_t* p, float v) noexcept {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        write_u32_le(p, bits);
    }

    void write_f64_le(uint8_t* p, double v) noexcept {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        write_u64_le(p, bits);
    }

} // namespace

csr_binary_feature_sink::csr_binary_feature_sink(std::string out_path)
    : _out_path(std::move(out_path)) {}

bool csr_binary_feature_sink::begin(uint64_t n_vocab, const classifier_backend::lexical::lexical_config& cfg) {
    if (this->_begun || this->_out_path.empty())
    {
        return false;
    }

    this->_n_vocab = n_vocab;
    this->_cfg = cfg;
    this->_indptr.clear();
    this->_indices.clear();
    this->_data.clear();
    this->_indptr.push_back(0);
    this->_begun = true;
    this->_finished = false;
    return true;
}

bool csr_binary_feature_sink::write_row(uint64_t, core::common::span<feature_entry> entries) {
    if (!this->_begun || this->_finished)
    {
        return false;
    }

    for (const auto& entry : entries)
    {
        if (entry.keyword_id >= this->_n_vocab)
        {
            return false;
        }
        this->_indices.push_back(entry.keyword_id);
        this->_data.push_back(entry.value);
    }
    this->_indptr.push_back(static_cast<uint64_t>(this->_indices.size()));
    return true;
}

bool csr_binary_feature_sink::finish() {
    if (!this->_begun || this->_finished)
    {
        return false;
    }
    this->_finished = true;

    std::ofstream out(this->_out_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open())
    {
        return false;
    }

    const uint64_t n_docs = static_cast<uint64_t>(this->_indptr.size() - 1);
    const uint64_t nnz = static_cast<uint64_t>(this->_indices.size());

    uint8_t header[48] = {};
    std::memcpy(header, "RLFX", 4);
    write_u32_le(header + 4, 1U); // version
    write_u64_le(header + 8, n_docs);
    write_u64_le(header + 16, this->_n_vocab);
    write_u64_le(header + 24, nnz);
    header[32] = static_cast<uint8_t>(this->_cfg.tf);
    header[33] = static_cast<uint8_t>(this->_cfg.overlap);
    header[34] = static_cast<uint8_t>(this->_cfg.boundary);
    header[35] = 2U; // value_dtype = float64
    write_f32_le(header + 36, this->_cfg.bm25_k1);
    write_u32_le(header + 40, 0U); // flags
    write_u32_le(header + 44, 0U); // reserved

    if (!out.write(reinterpret_cast<const char*>(header), sizeof(header)))
    {
        return false;
    }

    std::vector<uint8_t> indptr_buf(this->_indptr.size() * 8);
    for (std::size_t i = 0; i < this->_indptr.size(); i++)
    {
        write_u64_le(indptr_buf.data() + i * 8, this->_indptr[i]);
    }
    if (!out.write(reinterpret_cast<const char*>(indptr_buf.data()),
                   static_cast<std::streamsize>(indptr_buf.size())))
    {
        return false;
    }

    if (nnz > 0)
    {
        std::vector<uint8_t> indices_buf(this->_indices.size() * 4);
        for (std::size_t i = 0; i < this->_indices.size(); i++)
        {
            write_u32_le(indices_buf.data() + i * 4, this->_indices[i]);
        }
        if (!out.write(reinterpret_cast<const char*>(indices_buf.data()),
                       static_cast<std::streamsize>(indices_buf.size())))
        {
            return false;
        }

        std::vector<uint8_t> data_buf(this->_data.size() * 8);
        for (std::size_t i = 0; i < this->_data.size(); i++)
        {
            write_f64_le(data_buf.data() + i * 8, this->_data[i]);
        }
        if (!out.write(reinterpret_cast<const char*>(data_buf.data()),
                       static_cast<std::streamsize>(data_buf.size())))
        {
            return false;
        }
    }

    out.flush();
    return out.good();
}

tsv_feature_sink::tsv_feature_sink(std::string out_path)
    : _out_path(std::move(out_path)) {}

bool tsv_feature_sink::begin(uint64_t, const classifier_backend::lexical::lexical_config&) {
    if (this->_begun || this->_out_path.empty())
    {
        return false;
    }
    this->_stream.open(this->_out_path, std::ios::trunc);
    if (!this->_stream.is_open())
    {
        return false;
    }
    this->_stream << std::setprecision(10);
    this->_begun = true;
    this->_finished = false;
    return true;
}

bool tsv_feature_sink::write_row(uint64_t doc_id, core::common::span<feature_entry> entries) {
    if (!this->_begun || this->_finished)
    {
        return false;
    }

    this->_stream << doc_id << '\t';
    for (std::size_t i = 0; i < entries.size(); i++)
    {
        if (i > 0)
        {
            this->_stream << ' ';
        }
        this->_stream << entries[i].keyword_id << ':' << entries[i].value;
    }
    this->_stream << '\n';
    return this->_stream.good();
}

bool tsv_feature_sink::finish() {
    if (!this->_begun || this->_finished)
    {
        return false;
    }
    this->_finished = true;
    this->_stream.flush();
    const bool ok = this->_stream.good();
    this->_stream.close();
    return ok;
}
