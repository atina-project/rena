#include "rena/tools/lexical_trainer/builtin_corpus_readers.h"

#include <cstring>
#include <limits>
#include <utility>

using namespace rena::tools::lexical_trainer;

namespace {

    uint32_t read_u32_le(const uint8_t* p) noexcept {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    }

    uint64_t read_u64_le(const uint8_t* p) noexcept {
        uint64_t v = 0;
        for (int i = 0; i < 8; i++)
        {
            v |= static_cast<uint64_t>(p[i]) << (i * 8);
        }
        return v;
    }

} // namespace

binary_corpus_reader::binary_corpus_reader(const std::string& path)
    : _stream(path, std::ios::binary) {
    if (!this->_stream.is_open())
    {
        this->_has_error = true;
        return;
    }

    uint8_t header[16] = {};
    if (!this->_stream.read(reinterpret_cast<char*>(header), sizeof(header)))
    {
        this->_has_error = true;
        return;
    }

    if (std::memcmp(header, "RLCP", 4) != 0)
    {
        this->_has_error = true;
        return;
    }

    const uint32_t version = read_u32_le(header + 4);
    if (version != 1)
    {
        this->_has_error = true;
        return;
    }

    this->_n_docs = read_u64_le(header + 8);
}

bool binary_corpus_reader::read_next(corpus_document& out) {
    if (this->_has_error || this->_read_count >= this->_n_docs)
    {
        return false;
    }

    uint8_t len_buf[4] = {};
    if (!this->_stream.read(reinterpret_cast<char*>(len_buf), sizeof(len_buf)))
    {
        this->_has_error = true;
        return false;
    }

    const uint32_t byte_len = read_u32_le(len_buf);
    out.doc_id = this->_read_count;
    out.text.resize(byte_len);
    if (byte_len > 0)
    {
        if (!this->_stream.read(out.text.data(), static_cast<std::streamsize>(byte_len)))
        {
            out.text.clear();
            this->_has_error = true;
            return false;
        }
    }

    this->_read_count++;
    return true;
}

bool binary_corpus_reader::has_error() const noexcept { return this->_has_error; }

uint64_t binary_corpus_reader::expected_doc_count() const noexcept { return this->_n_docs; }

tsv_corpus_reader::tsv_corpus_reader(const std::string& path, bool has_id_column)
    : _stream(path),
      _has_id_column(has_id_column) {
    if (!this->_stream.is_open())
    {
        this->_has_error = true;
    }
}

bool tsv_corpus_reader::read_next(corpus_document& out) {
    if (this->_has_error)
    {
        return false;
    }

    std::string line;
    if (!std::getline(this->_stream, line))
    {
        if (this->_stream.bad())
        {
            this->_has_error = true;
        }
        return false;
    }

    if (!line.empty() && line.back() == '\r')
    {
        line.pop_back();
    }

    if (this->_has_id_column)
    {
        const std::size_t tab_pos = line.find('\t');
        if (tab_pos == std::string::npos)
        {
            this->_has_error = true;
            return false;
        }
        const std::string id_str = line.substr(0, tab_pos);
        try
        {
            std::size_t parsed_len = 0;
            const unsigned long long parsed_id = std::stoull(id_str, &parsed_len, 10);
            if (parsed_len != id_str.size())
            {
                this->_has_error = true;
                return false;
            }
            out.doc_id = static_cast<uint64_t>(parsed_id);
        }
        catch (...)
        {
            this->_has_error = true;
            return false;
        }
        out.text = line.substr(tab_pos + 1);
    }
    else
    {
        out.doc_id = this->_next_doc_id++;
        out.text = std::move(line);
    }

    return true;
}

bool tsv_corpus_reader::has_error() const noexcept { return this->_has_error; }
