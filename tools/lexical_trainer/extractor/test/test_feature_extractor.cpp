#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "rena/classifier_backend/lexical/lexical_classifier.h"
#include "rena/core/basic_text_normalizer.h"
#include "rena/core/category_registry.h"
#include "rena/core/types.h"
#include "rena/tools/lexical_trainer/builtin_corpus_readers.h"
#include "rena/tools/lexical_trainer/builtin_feature_sinks.h"
#include "rena/tools/lexical_trainer/feature_extractor.h"

using namespace rena;
using namespace rena::classifier_backend::lexical;
using namespace rena::tools::lexical_trainer;

namespace {

    void check_impl(bool cond, const char* expr, int line) {
        if (!cond)
        {
            std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
            std::exit(1);
        }
    }

#define TEST_CHECK(expr) check_impl((expr), #expr, __LINE__)

    bool approx_eq(double a, double b, double eps = 1e-12) { return std::fabs(a - b) <= eps; }

    void write_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
        buf.push_back(static_cast<uint8_t>(v & 0xFFU));
        buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
        buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFU));
        buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFU));
    }

    void write_u64_le(std::vector<uint8_t>& buf, uint64_t v) {
        for (int i = 0; i < 8; i++)
        {
            buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFU));
        }
    }

    uint32_t read_u32_le(const uint8_t* p) {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    }

    uint64_t read_u64_le(const uint8_t* p) {
        uint64_t v = 0;
        for (int i = 0; i < 8; i++)
        {
            v |= static_cast<uint64_t>(p[i]) << (i * 8);
        }
        return v;
    }

    double read_f64_le(const uint8_t* p) {
        uint64_t bits = read_u64_le(p);
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }

    bool write_rlcp_file(const std::string& path, const std::vector<std::string>& docs) {
        std::vector<uint8_t> buf;
        buf.insert(buf.end(), { 'R', 'L', 'C', 'P' });
        write_u32_le(buf, 1U);
        write_u64_le(buf, static_cast<uint64_t>(docs.size()));
        for (const auto& d : docs)
        {
            write_u32_le(buf, static_cast<uint32_t>(d.size()));
            buf.insert(buf.end(), d.begin(), d.end());
        }
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out.is_open())
        {
            return false;
        }
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        return out.good();
    }

    // Verify exact parity between feature_extractor and lexical_classifier::classify()
    // across tf_mode, overlap_mode, boundary_mode, automaton_type, and word_boundary_hint.
    void test_exact_parity_with_lexical_classifier() {
        core::basic_text_normalizer norm;
        auto reg = core::category_registry::create({
            { "dining", "Food & coffee", "" },
            { "transport", "Taxi & transit", "" },
            { "shopping", "Retail & ecommerce", "" },
        });
        TEST_CHECK(reg != nullptr);

        struct rule_def {
            std::string raw_kw;
            word_boundary_hint hint;
            std::vector<std::pair<core::category_id_t, float>> weights;
        };

        const std::vector<rule_def> rules = {
            { "ＳＴＡＲＢＵＣＫＳ", word_boundary_hint::AUTO, { { 0, 2.4f }, { 2, -0.3f } } },
            { "星巴克", word_boundary_hint::AUTO, { { 0, 2.1f } } },
            { "咖啡", word_boundary_hint::AUTO, { { 0, 1.3f } } },
            { "星巴克咖啡", word_boundary_hint::AUTO, { { 0, 3.5f }, { 1, -0.2f } } },
            { "ai", word_boundary_hint::AUTO, { { 2, 1.8f } } },
            { "kfc", word_boundary_hint::BOTH, { { 0, 2.6f } } },
            { "美团外卖", word_boundary_hint::AUTO, { { 0, 1.9f }, { 1, 0.4f } } },
            { "外卖", word_boundary_hint::NONE, { { 0, 0.9f } } },
            { "uber", word_boundary_hint::LEFT_ONLY, { { 1, 2.2f } } },
            { "uber eats", word_boundary_hint::BOTH, { { 0, 2.8f }, { 1, -0.5f } } },
            { "滴滴", word_boundary_hint::RIGHT_ONLY, { { 1, 2.5f } } },
        };

        const std::vector<std::string> texts = {
            "ＳＴＡＲＢＵＣＫＳ　咖啡\u200b星巴克星巴克",
            "星巴克咖啡 拿铁",
            "rain ai AI",
            "美团外卖-肯德基KFC",
            "uber eats order #123",
            "ubereats delivery",
            "滴滴打车 滴滴出行",
            "今天天气不错",
            "",
        };

        const tf_mode tf_modes[] = { tf_mode::BINARY, tf_mode::LOG, tf_mode::BM25, tf_mode::RAW };
        const overlap_mode overlap_modes[] = { overlap_mode::ALL, overlap_mode::SUPPRESS_CONTAINED,
                                               overlap_mode::LEFTMOST_LONGEST };
        const boundary_mode boundary_modes[] = { boundary_mode::NONE, boundary_mode::ASCII_ONLY,
                                                 boundary_mode::AUTO_MULTILINGUAL };
        const automaton_type automata[] = { automaton_type::DOUBLE_ARRAY, automaton_type::DENSE_DFA };

        std::vector<vocab_input_item> raw_vocab;
        raw_vocab.reserve(rules.size());
        for (const auto& r : rules)
        {
            raw_vocab.push_back({ r.raw_kw, r.hint });
        }

        for (auto auto_type : automata)
        {
            for (auto bm : boundary_modes)
            {
                for (auto om : overlap_modes)
                {
                    for (auto tm : tf_modes)
                    {
                        lexical_config lcfg;
                        lcfg.tf = tm;
                        lcfg.bm25_k1 = 1.5f;
                        lcfg.overlap = om;
                        lcfg.boundary = bm;
                        lcfg.automaton = auto_type;
                        lcfg.default_bias = -2.0f;

                        auto clf = lexical_classifier::create(reg, lcfg);
                        TEST_CHECK(clf != nullptr);
                        for (const auto& r : rules)
                        {
                            const std::string norm_kw = norm.normalize(r.raw_kw);
                            std::vector<category_weight> cw;
                            for (const auto& [cid, w] : r.weights)
                            {
                                cw.push_back({ cid, w });
                            }
                            TEST_CHECK(clf->set_keyword_weights(norm_kw, cw));
                            TEST_CHECK(clf->set_keyword_boundary_hint(norm_kw, r.hint));
                        }
                        TEST_CHECK(clf->set_category_bias(0, -1.75f));
                        TEST_CHECK(clf->set_category_bias(1, -2.25f));
                        TEST_CHECK(clf->set_category_bias(2, -1.5f));
                        TEST_CHECK(clf->apply_weights());

                        extractor_config ecfg;
                        ecfg.lexical = lcfg;
                        feature_extractor ext(ecfg);
                        TEST_CHECK(ext.compile_vocab(raw_vocab));
                        TEST_CHECK(ext.vocab().size() == rules.size());

                        std::unordered_map<std::string, std::vector<std::pair<core::category_id_t, float>>> kw_weights;
                        for (const auto& r : rules)
                        {
                            kw_weights[norm.normalize(r.raw_kw)] = r.weights;
                        }
                        const double biases[3] = { -1.75, -2.25, -1.5 };

                        std::vector<feature_entry> feats;
                        for (const auto& text : texts)
                        {
                            core::classification_input in;
                            in.text = text;
                            in.normalized_text = norm.normalize(text);
                            auto clf_res = clf->classify(in);

                            ext.extract_document(text, feats);
                            if (feats.empty())
                            {
                                TEST_CHECK(clf_res.empty());
                                continue;
                            }

                            bool touched[3] = { false, false, false };
                            double z[3] = { biases[0], biases[1], biases[2] };
                            for (const auto& fe : feats)
                            {
                                const auto& kw = ext.vocab()[fe.keyword_id].normalized_keyword;
                                for (const auto& [cid, w] : kw_weights.at(kw))
                                {
                                    touched[cid] = true;
                                    z[cid] += fe.value * static_cast<double>(w);
                                }
                            }

                            std::size_t expected_count = 0;
                            for (bool t : touched)
                            {
                                if (t)
                                {
                                    expected_count++;
                                }
                            }
                            TEST_CHECK(clf_res.size() == expected_count);
                            for (const auto& res : clf_res)
                            {
                                TEST_CHECK(touched[res.category_id]);
                                // Note: lexical_classifier stores float weights and accumulates double, same as here.
                                TEST_CHECK(approx_eq(res.raw_score, z[res.category_id], 1e-6));
                            }
                        }
                    }
                }
            }
        }
    }

    // Verify duplicate normalized keyword deduplication, RLCP reader, RLFX sink, multithreading, and normalize_corpus.
    void test_binary_io_dedup_and_multithreading() {
        const std::string corpus_path = "/tmp/rena_test_corpus.rlcp";
        const std::string norm_path = "/tmp/rena_test_norm.rlcp";
        const std::string out_1t_path = "/tmp/rena_test_1t.rlfx";
        const std::string out_4t_path = "/tmp/rena_test_4t.rlfx";
        const std::string out_vocab_path = "/tmp/rena_test_vocab.tsv";

        std::vector<std::string> docs;
        for (int i = 0; i < 120; i++)
        {
            if (i % 4 == 0)
            {
                docs.push_back("ＳＴＡＲＢＵＣＫＳ 咖啡 " + std::to_string(i));
            }
            else if (i % 4 == 1)
            {
                docs.push_back("美团外卖-肯德基 KFC");
            }
            else if (i % 4 == 2)
            {
                docs.push_back("");
            }
            else
            {
                docs.push_back("普通转账备注");
            }
        }
        TEST_CHECK(write_rlcp_file(corpus_path, docs));

        const std::vector<vocab_input_item> raw_vocab = {
            { "STARBUCKS", word_boundary_hint::AUTO },
            { "starbucks", word_boundary_hint::BOTH }, // duplicate after normalize, should upgrade AUTO -> BOTH
            { "   ", word_boundary_hint::AUTO },       // empty after normalize, should skip
            { "kfc", word_boundary_hint::BOTH },
            { "美团外卖", word_boundary_hint::AUTO },
        };

        auto run_once = [&](std::size_t n_threads, const std::string& out_path) {
            extractor_config cfg;
            cfg.num_threads = n_threads;
            cfg.batch_size = 17; // intentionally non-aligned batch size
            feature_extractor ext(cfg);
            TEST_CHECK(ext.compile_vocab(raw_vocab));
            TEST_CHECK(ext.vocab().size() == 3);
            TEST_CHECK(ext.merged_duplicate_count() == 1);
            TEST_CHECK(ext.skipped_empty_count() == 1);
            TEST_CHECK(ext.vocab()[0].boundary_hint == word_boundary_hint::BOTH);

            binary_corpus_reader reader(corpus_path);
            TEST_CHECK(!reader.has_error());
            TEST_CHECK(reader.expected_doc_count() == docs.size());

            csr_binary_feature_sink sink(out_path);
            extraction_stats stats;
            TEST_CHECK(ext.extract_corpus(reader, sink, &stats));
            TEST_CHECK(stats.n_docs == docs.size());
            TEST_CHECK(stats.n_vocab == 3);
            TEST_CHECK(stats.nnz == 90); // 30 docs * 1 hit ("starbucks") + 30 docs * 2 hits ("美团外卖", "kfc")
            TEST_CHECK(ext.vocab()[0].doc_freq == 30);
            TEST_CHECK(ext.vocab()[1].doc_freq == 30);
            TEST_CHECK(ext.vocab()[2].doc_freq == 30);
            TEST_CHECK(ext.write_vocab_tsv(out_vocab_path));
        };

        run_once(1, out_1t_path);
        run_once(4, out_4t_path);

        auto read_bytes = [](const std::string& p) {
            std::ifstream in(p, std::ios::binary);
            TEST_CHECK(in.is_open());
            return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        };

        const auto b1 = read_bytes(out_1t_path);
        const auto b4 = read_bytes(out_4t_path);
        TEST_CHECK(b1 == b4);
        TEST_CHECK(b1.size() >= 48);
        TEST_CHECK(std::memcmp(b1.data(), "RLFX", 4) == 0);
        TEST_CHECK(read_u32_le(b1.data() + 4) == 1U);
        TEST_CHECK(read_u64_le(b1.data() + 8) == docs.size());
        TEST_CHECK(read_u64_le(b1.data() + 16) == 3ULL);
        TEST_CHECK(read_u64_le(b1.data() + 24) == 90ULL);

        // Verify payload of row 1 ("美团外卖-肯德基 KFC" -> ids 1 and 2 with value 1.0)
        const std::size_t indptr_offset = 48;
        const std::size_t indices_offset = indptr_offset + (docs.size() + 1) * 8;
        const std::size_t data_offset = indices_offset + 90 * 4;
        TEST_CHECK(read_u64_le(b1.data() + indptr_offset + 8) == 1ULL);
        TEST_CHECK(read_u64_le(b1.data() + indptr_offset + 16) == 3ULL);
        TEST_CHECK(read_u32_le(b1.data() + indices_offset + 4) == 1U);
        TEST_CHECK(read_u32_le(b1.data() + indices_offset + 8) == 2U);
        TEST_CHECK(approx_eq(read_f64_le(b1.data() + data_offset + 8), 1.0));

        // Verify normalize_corpus round-trip
        {
            extractor_config cfg;
            cfg.num_threads = 2;
            feature_extractor ext(cfg);
            binary_corpus_reader reader(corpus_path);
            uint64_t n_norm = 0;
            TEST_CHECK(ext.normalize_corpus(reader, norm_path, /*binary_output=*/true, &n_norm));
            TEST_CHECK(n_norm == docs.size());

            binary_corpus_reader norm_reader(norm_path);
            corpus_document d;
            TEST_CHECK(norm_reader.read_next(d));
            TEST_CHECK(d.text == "starbucks 咖啡 0");
        }

        // Verify empty corpus + empty vocab edge case
        {
            const std::string empty_corpus = "/tmp/rena_test_empty.rlcp";
            const std::string empty_fx = "/tmp/rena_test_empty.rlfx";
            TEST_CHECK(write_rlcp_file(empty_corpus, {}));
            feature_extractor ext;
            TEST_CHECK(ext.compile_vocab({}));
            binary_corpus_reader reader(empty_corpus);
            csr_binary_feature_sink sink(empty_fx);
            extraction_stats stats;
            TEST_CHECK(ext.extract_corpus(reader, sink, &stats));
            TEST_CHECK(stats.n_docs == 0);
            TEST_CHECK(stats.n_vocab == 0);
            TEST_CHECK(stats.nnz == 0);
            std::remove(empty_corpus.c_str());
            std::remove(empty_fx.c_str());
        }

        std::remove(corpus_path.c_str());
        std::remove(norm_path.c_str());
        std::remove(out_1t_path.c_str());
        std::remove(out_4t_path.c_str());
        std::remove(out_vocab_path.c_str());
    }

} // namespace

int main() {
    test_exact_parity_with_lexical_classifier();
    test_binary_io_dedup_and_multithreading();
    std::cout << "[PASS] all lexical_trainer feature_extractor tests passed\n";
    return 0;
}
