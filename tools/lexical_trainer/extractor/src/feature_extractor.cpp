#include "rena/tools/lexical_trainer/feature_extractor.h"

#include "builtin/da_ac_automaton.h"
#include "builtin/dfa_ac_automaton.h"
#include "builtin/lexical_matching_utils.h"
#include "builtin/word_boundary.h"
#include "rena/core/basic_text_normalizer.h"
#include "rena/core/common/hashmap.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <thread>
#include <utility>

using namespace rena;
using namespace rena::tools::lexical_trainer;
using raw_hit = rena::classifier_backend::builtin::lexical_matching_utils::raw_hit;

namespace {

    constexpr std::size_t STACK_HIT_CAPACITY = 64;

    // clang-format off

    struct extract_match_context {
        std::string_view text;
        const std::vector<extracted_vocab_entry>* p_vocab = nullptr;
        classifier_backend::lexical::boundary_mode bmode =
            classifier_backend::lexical::boundary_mode::AUTO_MULTILINGUAL;
        raw_hit stack_hits[STACK_HIT_CAPACITY];
        std::size_t n_stack_hits = 0;
        std::vector<raw_hit> heap_hits;
    };

    // clang-foramt on

    void on_ac_pattern_hit(const classifier_backend::lexical::keyword_id_t& keyword_id, std::size_t begin_pos,
                           std::size_t end_pos, void* user_data) {
        auto* ctx = static_cast<extract_match_context*>(user_data);
        const uint8_t boundary_flags = (*ctx->p_vocab)[keyword_id].boundary_flags;
        if (!classifier_backend::builtin::word_boundary::check_hit_boundary(ctx->text, begin_pos, end_pos,
                                                                            boundary_flags, ctx->bmode))
        {
            return;
        }

        if (ctx->heap_hits.empty())
        {
            if (ctx->n_stack_hits < STACK_HIT_CAPACITY)
            {
                ctx->stack_hits[ctx->n_stack_hits++] = { keyword_id, begin_pos, end_pos };
                return;
            }
            ctx->heap_hits.reserve(STACK_HIT_CAPACITY * 2);
            ctx->heap_hits.assign(ctx->stack_hits, ctx->stack_hits + ctx->n_stack_hits);
        }
        ctx->heap_hits.push_back({ keyword_id, begin_pos, end_pos });
    }

    const char* boundary_hint_to_str(classifier_backend::lexical::word_boundary_hint hint) noexcept {
        using hint_t = classifier_backend::lexical::word_boundary_hint;
        switch (hint)
        {
            case hint_t::NONE:
                return "NONE";
            case hint_t::LEFT_ONLY:
                return "LEFT_ONLY";
            case hint_t::RIGHT_ONLY:
                return "RIGHT_ONLY";
            case hint_t::BOTH:
                return "BOTH";
            case hint_t::AUTO:
            default:
                return "AUTO";
        }
    }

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

} // namespace

feature_extractor::feature_extractor(const extractor_config& cfg,
                                     std::shared_ptr<const core::interface::text_normalizer_interface> p_normalizer)
    : _cfg(cfg),
      _p_normalizer(std::move(p_normalizer)) {
    if (!this->_p_normalizer)
    {
        this->_p_normalizer = std::make_shared<core::basic_text_normalizer>();
    }
    if (this->_cfg.num_threads == 0)
    {
        this->_cfg.num_threads = 1;
    }
    if (this->_cfg.batch_size == 0)
    {
        this->_cfg.batch_size = 4096;
    }
}

feature_extractor::~feature_extractor() = default;

bool feature_extractor::compile_vocab(const std::vector<vocab_input_item>& raw_vocab) {
    using namespace classifier_backend::lexical;
    using namespace classifier_backend::builtin;

    if (!std::isfinite(this->_cfg.lexical.bm25_k1) || this->_cfg.lexical.bm25_k1 <= 0.0f)
    {
        return false;
    }

    this->_p_automaton.reset();
    this->_vocab.clear();
    this->_n_merged_dup = 0;
    this->_n_skipped_empty = 0;

    core::common::hashmap<std::string, keyword_id_t, keyword_id_t> seen_map(
        std::max<std::size_t>(16, raw_vocab.size()));

    for (const auto& item : raw_vocab)
    {
        std::string norm_kw = this->_p_normalizer->normalize(item.keyword);
        if (norm_kw.empty())
        {
            this->_n_skipped_empty++;
            continue;
        }

        const keyword_id_t* p_existing = seen_map.get(norm_kw);
        if (p_existing != nullptr)
        {
            this->_n_merged_dup++;
            auto& entry = this->_vocab[*p_existing];
            if (entry.boundary_hint == word_boundary_hint::AUTO && item.boundary_hint != word_boundary_hint::AUTO)
            {
                entry.boundary_hint = item.boundary_hint;
                entry.boundary_flags =
                    word_boundary::resolve_boundary_flags(entry.normalized_keyword, entry.boundary_hint);
            }
            continue;
        }

        if (this->_vocab.size() >= std::numeric_limits<keyword_id_t>::max())
        {
            return false;
        }

        const keyword_id_t kw_id = static_cast<keyword_id_t>(this->_vocab.size());
        if (!seen_map.insert(norm_kw, kw_id, /*allow_overwrite=*/false))
        {
            return false;
        }

        extracted_vocab_entry entry;
        entry.keyword_id = kw_id;
        entry.normalized_keyword = std::move(norm_kw);
        entry.boundary_hint = item.boundary_hint;
        entry.boundary_flags = word_boundary::resolve_boundary_flags(entry.normalized_keyword, entry.boundary_hint);
        entry.doc_freq = 0;
        this->_vocab.push_back(std::move(entry));
    }

    if (this->_vocab.empty())
    {
        return true;
    }

    std::vector<ac_automaton_interface<keyword_id_t>::pattern_data> patterns;
    patterns.reserve(this->_vocab.size());
    for (const auto& entry : this->_vocab)
    {
        patterns.push_back({ entry.normalized_keyword, entry.keyword_id });
    }

    if (this->_cfg.lexical.automaton == automaton_type::DENSE_DFA)
    {
        this->_p_automaton = std::make_unique<dfa_ac_automaton<keyword_id_t, uint32_t>>();
    }
    else
    {
        this->_p_automaton = std::make_unique<da_ac_automaton<keyword_id_t>>();
    }

    // Must use case_insensitive=false to stay 100% consistent with weight_table::compile_snapshot().
    if (!this->_p_automaton->compile(patterns, /*case_insensitive=*/false))
    {
        this->_p_automaton.reset();
        return false;
    }

    return true;
}

void feature_extractor::extract_document(std::string_view text, std::vector<feature_entry>& out_entries) const {
    out_entries.clear();
    if (text.empty() || !this->_p_automaton || this->_vocab.empty())
    {
        return;
    }

    if (this->_cfg.text_already_normalized)
    {
        this->_extract_normalized_document(text, out_entries);
    }
    else
    {
        const std::string norm_text = this->_p_normalizer->normalize(text);
        if (!norm_text.empty())
        {
            this->_extract_normalized_document(norm_text, out_entries);
        }
    }
}

void feature_extractor::_extract_normalized_document(std::string_view norm_text,
                                                     std::vector<feature_entry>& out_entries) const {
    using namespace classifier_backend::builtin;
    using namespace classifier_backend::lexical;

    out_entries.clear();
    if (norm_text.empty() || !this->_p_automaton || this->_vocab.empty())
    {
        return;
    }

    extract_match_context mctx;
    mctx.text = norm_text;
    mctx.p_vocab = &this->_vocab;
    mctx.bmode = this->_cfg.lexical.boundary;

    this->_p_automaton->match(norm_text, &on_ac_pattern_hit, &mctx);

    raw_hit* p_hits = mctx.heap_hits.empty() ? mctx.stack_hits : mctx.heap_hits.data();
    std::size_t n_hits = mctx.heap_hits.empty() ? mctx.n_stack_hits : mctx.heap_hits.size();
    if (n_hits == 0)
    {
        return;
    }

    n_hits = resolve_hit_overlaps(p_hits, n_hits, this->_cfg.lexical.overlap);
    assert(n_hits > 0);

    if (n_hits > 1)
    {
        std::sort(p_hits, p_hits + n_hits,
                  [](const raw_hit& a, const raw_hit& b) { return a.keyword_id < b.keyword_id; });
    }

    std::size_t index = 0;
    while (index < n_hits)
    {
        const keyword_id_t kw_id = p_hits[index].keyword_id;
        std::size_t next_index = index + 1;
        while (next_index < n_hits && p_hits[next_index].keyword_id == kw_id)
        {
            next_index++;
        }

        const std::size_t tf = next_index - index;
        const double val = classifier_backend::builtin::lexical_matching_utils::calc_term_frequency_scale(tf, this->_cfg.lexical.tf, this->_cfg.lexical.bm25_k1);
        out_entries.push_back({ kw_id, val });
        index = next_index;
    }
}

void feature_extractor::_extract_batch(const std::vector<corpus_document>& batch,
                                       std::vector<std::vector<feature_entry>>& out_batch_entries) const {
    const std::size_t n = batch.size();
    out_batch_entries.assign(n, {});
    if (n == 0 || !this->_p_automaton || this->_vocab.empty())
    {
        return;
    }

    const std::size_t n_workers = std::min(this->_cfg.num_threads, n);
    if (n_workers <= 1)
    {
        for (std::size_t i = 0; i < n; i++)
        {
            this->extract_document(batch[i].text, out_batch_entries[i]);
        }
        return;
    }

    std::vector<std::thread> workers;
    workers.reserve(n_workers);
    const std::size_t chunk = (n + n_workers - 1) / n_workers;
    for (std::size_t t = 0; t < n_workers; t++)
    {
        const std::size_t start = t * chunk;
        if (start >= n)
        {
            break;
        }
        const std::size_t end = std::min(n, start + chunk);
        workers.emplace_back([this, &batch, &out_batch_entries, start, end]() {
            for (std::size_t i = start; i < end; i++)
            {
                this->extract_document(batch[i].text, out_batch_entries[i]);
            }
        });
    }
    for (auto& w : workers)
    {
        w.join();
    }
}

bool feature_extractor::extract_corpus(corpus_reader_interface& reader, feature_sink_interface& sink,
                                       extraction_stats* p_stats) {
    if (this->_vocab.size() > 0 && !this->_p_automaton)
    {
        return false;
    }

    for (auto& entry : this->_vocab)
    {
        entry.doc_freq = 0;
    }

    if (!sink.begin(static_cast<uint64_t>(this->_vocab.size()), this->_cfg.lexical))
    {
        return false;
    }

    extraction_stats stats;
    stats.n_vocab = static_cast<uint64_t>(this->_vocab.size());
    stats.n_merged_dup_keywords = this->_n_merged_dup;
    stats.n_skipped_empty_keywords = this->_n_skipped_empty;

    std::vector<corpus_document> batch;
    batch.reserve(this->_cfg.batch_size);
    std::vector<std::vector<feature_entry>> batch_entries;

    auto flush_batch = [&]() -> bool {
        if (batch.empty())
        {
            return true;
        }
        this->_extract_batch(batch, batch_entries);
        for (std::size_t i = 0; i < batch.size(); i++)
        {
            const auto& row = batch_entries[i];
            for (const auto& fe : row)
            {
                this->_vocab[fe.keyword_id].doc_freq++;
            }
            stats.nnz += static_cast<uint64_t>(row.size());
            stats.n_docs++;
            if (!sink.write_row(batch[i].doc_id, core::common::span<feature_entry>(row)))
            {
                return false;
            }
        }
        batch.clear();
        return true;
    };

    corpus_document doc;
    while (reader.read_next(doc))
    {
        batch.push_back(std::move(doc));
        if (batch.size() >= this->_cfg.batch_size)
        {
            if (!flush_batch())
            {
                return false;
            }
        }
    }

    if (reader.has_error())
    {
        return false;
    }

    if (!flush_batch())
    {
        return false;
    }

    if (!sink.finish())
    {
        return false;
    }

    if (p_stats != nullptr)
    {
        *p_stats = stats;
    }
    return true;
}

bool feature_extractor::normalize_corpus(corpus_reader_interface& reader, const std::string& out_path,
                                         bool binary_output, uint64_t* p_doc_count) const {
    std::vector<std::string> normalized_docs;
    std::vector<corpus_document> batch;
    batch.reserve(this->_cfg.batch_size);
    std::vector<std::string> batch_norm;

    auto process_batch = [&]() {
        const std::size_t n = batch.size();
        if (n == 0)
        {
            return;
        }
        batch_norm.resize(n);
        const std::size_t n_workers = std::min(this->_cfg.num_threads, n);
        if (n_workers <= 1)
        {
            for (std::size_t i = 0; i < n; i++)
            {
                batch_norm[i] = this->_p_normalizer->normalize(batch[i].text);
            }
        }
        else
        {
            std::vector<std::thread> workers;
            workers.reserve(n_workers);
            const std::size_t chunk = (n + n_workers - 1) / n_workers;
            for (std::size_t t = 0; t < n_workers; t++)
            {
                const std::size_t start = t * chunk;
                if (start >= n)
                {
                    break;
                }
                const std::size_t end = std::min(n, start + chunk);
                workers.emplace_back([this, &batch, &batch_norm, start, end]() {
                    for (std::size_t i = start; i < end; i++)
                    {
                        batch_norm[i] = this->_p_normalizer->normalize(batch[i].text);
                    }
                });
            }
            for (auto& w : workers)
            {
                w.join();
            }
        }

        for (auto& s : batch_norm)
        {
            normalized_docs.push_back(std::move(s));
        }
        batch.clear();
    };

    corpus_document doc;
    while (reader.read_next(doc))
    {
        batch.push_back(std::move(doc));
        if (batch.size() >= this->_cfg.batch_size)
        {
            process_batch();
        }
    }

    if (reader.has_error())
    {
        return false;
    }

    process_batch();

    std::ofstream out(out_path, binary_output ? (std::ios::binary | std::ios::trunc) : std::ios::trunc);
    if (!out.is_open())
    {
        return false;
    }

    if (binary_output)
    {
        uint8_t header[16] = {};
        std::memcpy(header, "RLCP", 4);
        write_u32_le(header + 4, 1U);
        write_u64_le(header + 8, static_cast<uint64_t>(normalized_docs.size()));
        if (!out.write(reinterpret_cast<const char*>(header), sizeof(header)))
        {
            return false;
        }
        for (const auto& s : normalized_docs)
        {
            if (s.size() > std::numeric_limits<uint32_t>::max())
            {
                return false;
            }
            uint8_t len_buf[4] = {};
            write_u32_le(len_buf, static_cast<uint32_t>(s.size()));
            if (!out.write(reinterpret_cast<const char*>(len_buf), sizeof(len_buf)))
            {
                return false;
            }
            if (!s.empty() && !out.write(s.data(), static_cast<std::streamsize>(s.size())))
            {
                return false;
            }
        }
    }
    else
    {
        for (const auto& s : normalized_docs)
        {
            out << s << '\n';
        }
    }

    out.flush();
    if (!out.good())
    {
        return false;
    }
    if (p_doc_count != nullptr)
    {
        *p_doc_count = static_cast<uint64_t>(normalized_docs.size());
    }
    return true;
}

bool feature_extractor::write_vocab_tsv(const std::string& out_path) const {
    std::ofstream out(out_path, std::ios::trunc);
    if (!out.is_open())
    {
        return false;
    }

    out << "keyword_id\tkeyword\tboundary_hint\tboundary_flags\tdoc_freq\n";
    for (const auto& entry : this->_vocab)
    {
        out << entry.keyword_id << '\t' << entry.normalized_keyword << '\t' << boundary_hint_to_str(entry.boundary_hint)
            << '\t' << static_cast<unsigned int>(entry.boundary_flags) << '\t' << entry.doc_freq << '\n';
    }
    out.flush();
    return out.good();
}

const std::vector<extracted_vocab_entry>& feature_extractor::vocab() const noexcept { return this->_vocab; }

const extractor_config& feature_extractor::config() const noexcept { return this->_cfg; }

uint64_t feature_extractor::merged_duplicate_count() const noexcept { return this->_n_merged_dup; }

uint64_t feature_extractor::skipped_empty_count() const noexcept { return this->_n_skipped_empty; }

bool feature_extractor::is_compiled() const noexcept { return this->_vocab.empty() || this->_p_automaton != nullptr; }
