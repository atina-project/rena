#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "rena/core/basic_text_normalizer.h"
#include "rena/tools/lexical_trainer/builtin_corpus_readers.h"
#include "rena/tools/lexical_trainer/builtin_feature_sinks.h"
#include "rena/tools/lexical_trainer/feature_extractor.h"

using namespace rena;
using namespace rena::classifier_backend::lexical;
using namespace rena::tools::lexical_trainer;

namespace {

    void print_usage() {
        std::cerr << "Usage:\n"
                  << "  rena-lexical-extractor extract [options]\n"
                  << "  rena-lexical-extractor normalize [options]\n\n"
                  << "extract options:\n"
                  << "  --vocab <path>              Input vocab TSV (keyword[\\thint] per line) [required]\n"
                  << "  --corpus <path>             Input corpus file [required]\n"
                  << "  --corpus-format bin|tsv     Input corpus format (default: bin)\n"
                  << "  --out-matrix <path>         Output feature matrix path [required]\n"
                  << "  --out-vocab <path>          Output normalized vocab TSV path [optional]\n"
                  << "  --out-format csr_bin|tsv    Output matrix format (default: csr_bin)\n"
                  << "  --tf binary|log|bm25|raw    TF saturation mode (default: log)\n"
                  << "  --bm25-k1 <float>           BM25 k1 parameter (default: 1.2)\n"
                  << "  --overlap all|suppress_contained|leftmost_longest\n"
                  << "                              Overlap resolution mode (default: suppress_contained)\n"
                  << "  --boundary none|ascii_only|auto_multilingual\n"
                  << "                              Word boundary mode (default: auto_multilingual)\n"
                  << "  --automaton double_array|dense_dfa\n"
                  << "                              AC automaton backend (default: double_array)\n"
                  << "  --normalizer basic          Text normalizer implementation (default: basic)\n"
                  << "  --already-normalized        Skip normalizing corpus text during extraction\n"
                  << "  --threads <N>               Worker threads (default: 1)\n"
                  << "  --batch-size <N>            Batch size (default: 4096)\n\n"
                  << "normalize options:\n"
                  << "  --input <path>              Input corpus file [required]\n"
                  << "  --input-format bin|tsv      Input format (default: bin)\n"
                  << "  --output <path>             Output file [required]\n"
                  << "  --output-format bin|tsv     Output format (default: bin)\n"
                  << "  --normalizer basic          Text normalizer implementation (default: basic)\n"
                  << "  --threads <N>               Worker threads (default: 1)\n"
                  << "  --batch-size <N>            Batch size (default: 4096)\n";
    }

    bool parse_tf_mode(std::string_view s, tf_mode& out) {
        if (s == "binary")
        {
            out = tf_mode::BINARY;
            return true;
        }
        if (s == "log")
        {
            out = tf_mode::LOG;
            return true;
        }
        if (s == "bm25")
        {
            out = tf_mode::BM25;
            return true;
        }
        if (s == "raw")
        {
            out = tf_mode::RAW;
            return true;
        }
        return false;
    }

    bool parse_overlap_mode(std::string_view s, overlap_mode& out) {
        if (s == "all")
        {
            out = overlap_mode::ALL;
            return true;
        }
        if (s == "suppress_contained")
        {
            out = overlap_mode::SUPPRESS_CONTAINED;
            return true;
        }
        if (s == "leftmost_longest")
        {
            out = overlap_mode::LEFTMOST_LONGEST;
            return true;
        }
        return false;
    }

    bool parse_boundary_mode(std::string_view s, boundary_mode& out) {
        if (s == "none")
        {
            out = boundary_mode::NONE;
            return true;
        }
        if (s == "ascii_only")
        {
            out = boundary_mode::ASCII_ONLY;
            return true;
        }
        if (s == "auto_multilingual")
        {
            out = boundary_mode::AUTO_MULTILINGUAL;
            return true;
        }
        return false;
    }

    bool parse_automaton_type(std::string_view s, automaton_type& out) {
        if (s == "double_array")
        {
            out = automaton_type::DOUBLE_ARRAY;
            return true;
        }
        if (s == "dense_dfa")
        {
            out = automaton_type::DENSE_DFA;
            return true;
        }
        return false;
    }

    bool parse_boundary_hint(std::string_view s, word_boundary_hint& out) {
        if (s == "AUTO" || s == "auto")
        {
            out = word_boundary_hint::AUTO;
            return true;
        }
        if (s == "NONE" || s == "none")
        {
            out = word_boundary_hint::NONE;
            return true;
        }
        if (s == "LEFT_ONLY" || s == "left_only")
        {
            out = word_boundary_hint::LEFT_ONLY;
            return true;
        }
        if (s == "RIGHT_ONLY" || s == "right_only")
        {
            out = word_boundary_hint::RIGHT_ONLY;
            return true;
        }
        if (s == "BOTH" || s == "both")
        {
            out = word_boundary_hint::BOTH;
            return true;
        }
        return false;
    }

    std::shared_ptr<const core::interface::text_normalizer_interface> create_normalizer(std::string_view name) {
        if (name == "basic")
        {
            return std::make_shared<core::basic_text_normalizer>();
        }
        return nullptr;
    }

    bool load_vocab_tsv(const std::string& path, std::vector<vocab_input_item>& out) {
        std::ifstream in(path);
        if (!in.is_open())
        {
            return false;
        }
        out.clear();
        std::string line;
        std::size_t line_no = 0;
        while (std::getline(in, line))
        {
            line_no++;
            if (!line.empty() && line.back() == '\r')
            {
                line.pop_back();
            }
            if (line.empty())
            {
                continue;
            }
            const std::size_t tab_pos = line.find('\t');
            vocab_input_item item;
            if (tab_pos == std::string::npos)
            {
                item.keyword = line;
            }
            else
            {
                item.keyword = line.substr(0, tab_pos);
                const std::string_view hint_str(line.data() + tab_pos + 1, line.size() - tab_pos - 1);
                if (!parse_boundary_hint(hint_str, item.boundary_hint))
                {
                    std::cerr << "Invalid boundary hint at vocab line " << line_no << ": " << hint_str << "\n";
                    return false;
                }
            }
            out.push_back(std::move(item));
        }
        return !in.bad();
    }

    std::unique_ptr<corpus_reader_interface> make_corpus_reader(const std::string& path, std::string_view format) {
        if (format == "bin")
        {
            return std::make_unique<binary_corpus_reader>(path);
        }
        if (format == "tsv")
        {
            return std::make_unique<tsv_corpus_reader>(path, /*has_id_column=*/false);
        }
        return nullptr;
    }

    int run_extract(int argc, char** argv) {
        std::string vocab_path;
        std::string corpus_path;
        std::string corpus_format = "bin";
        std::string out_matrix_path;
        std::string out_vocab_path;
        std::string out_format = "csr_bin";
        std::string normalizer_name = "basic";
        extractor_config cfg;

        for (int i = 2; i < argc; i++)
        {
            const std::string_view arg = argv[i];
            auto need_val = [&](std::string& dst) -> bool {
                if (i + 1 >= argc)
                {
                    std::cerr << "Missing value for " << arg << "\n";
                    return false;
                }
                dst = argv[++i];
                return true;
            };

            if (arg == "--vocab")
            {
                if (!need_val(vocab_path))
                {
                    return 2;
                }
            }
            else if (arg == "--corpus")
            {
                if (!need_val(corpus_path))
                {
                    return 2;
                }
            }
            else if (arg == "--corpus-format")
            {
                if (!need_val(corpus_format))
                {
                    return 2;
                }
            }
            else if (arg == "--out-matrix")
            {
                if (!need_val(out_matrix_path))
                {
                    return 2;
                }
            }
            else if (arg == "--out-vocab")
            {
                if (!need_val(out_vocab_path))
                {
                    return 2;
                }
            }
            else if (arg == "--out-format")
            {
                if (!need_val(out_format))
                {
                    return 2;
                }
            }
            else if (arg == "--tf")
            {
                std::string val;
                if (!need_val(val) || !parse_tf_mode(val, cfg.lexical.tf))
                {
                    std::cerr << "Invalid --tf value\n";
                    return 2;
                }
            }
            else if (arg == "--bm25-k1")
            {
                std::string val;
                if (!need_val(val))
                {
                    return 2;
                }
                try
                {
                    cfg.lexical.bm25_k1 = std::stof(val);
                }
                catch (...)
                {
                    std::cerr << "Invalid --bm25-k1 value: " << val << "\n";
                    return 2;
                }
            }
            else if (arg == "--overlap")
            {
                std::string val;
                if (!need_val(val) || !parse_overlap_mode(val, cfg.lexical.overlap))
                {
                    std::cerr << "Invalid --overlap value\n";
                    return 2;
                }
            }
            else if (arg == "--boundary")
            {
                std::string val;
                if (!need_val(val) || !parse_boundary_mode(val, cfg.lexical.boundary))
                {
                    std::cerr << "Invalid --boundary value\n";
                    return 2;
                }
            }
            else if (arg == "--automaton")
            {
                std::string val;
                if (!need_val(val) || !parse_automaton_type(val, cfg.lexical.automaton))
                {
                    std::cerr << "Invalid --automaton value\n";
                    return 2;
                }
            }
            else if (arg == "--normalizer")
            {
                if (!need_val(normalizer_name))
                {
                    return 2;
                }
            }
            else if (arg == "--already-normalized")
            {
                cfg.text_already_normalized = true;
            }
            else if (arg == "--threads")
            {
                std::string val;
                if (!need_val(val))
                {
                    return 2;
                }
                try
                {
                    cfg.num_threads = std::stoull(val);
                }
                catch (...)
                {
                    std::cerr << "Invalid --threads value: " << val << "\n";
                    return 2;
                }
            }
            else if (arg == "--batch-size")
            {
                std::string val;
                if (!need_val(val))
                {
                    return 2;
                }
                try
                {
                    cfg.batch_size = std::stoull(val);
                }
                catch (...)
                {
                    std::cerr << "Invalid --batch-size value: " << val << "\n";
                    return 2;
                }
            }
            else if (arg == "--help" || arg == "-h")
            {
                print_usage();
                return 0;
            }
            else
            {
                std::cerr << "Unknown option: " << arg << "\n";
                return 2;
            }
        }

        if (vocab_path.empty() || corpus_path.empty() || out_matrix_path.empty())
        {
            std::cerr << "Missing required options (--vocab, --corpus, --out-matrix)\n";
            return 2;
        }

        auto p_normalizer = create_normalizer(normalizer_name);
        if (!p_normalizer)
        {
            std::cerr << "Unknown normalizer: " << normalizer_name << "\n";
            return 2;
        }

        std::vector<vocab_input_item> raw_vocab;
        if (!load_vocab_tsv(vocab_path, raw_vocab))
        {
            std::cerr << "Failed to load vocab file: " << vocab_path << "\n";
            return 1;
        }

        auto p_reader = make_corpus_reader(corpus_path, corpus_format);
        if (!p_reader || p_reader->has_error())
        {
            std::cerr << "Failed to open corpus (" << corpus_format << "): " << corpus_path << "\n";
            return 1;
        }

        std::unique_ptr<feature_sink_interface> p_sink;
        if (out_format == "csr_bin")
        {
            p_sink = std::make_unique<csr_binary_feature_sink>(out_matrix_path);
        }
        else if (out_format == "tsv")
        {
            p_sink = std::make_unique<tsv_feature_sink>(out_matrix_path);
        }
        else
        {
            std::cerr << "Unknown --out-format: " << out_format << "\n";
            return 2;
        }

        feature_extractor extractor(cfg, p_normalizer);
        if (!extractor.compile_vocab(raw_vocab))
        {
            std::cerr << "Failed to compile vocabulary / AC automaton\n";
            return 1;
        }

        extraction_stats stats;
        if (!extractor.extract_corpus(*p_reader, *p_sink, &stats))
        {
            std::cerr << "Feature extraction failed\n";
            return 1;
        }

        if (!out_vocab_path.empty() && !extractor.write_vocab_tsv(out_vocab_path))
        {
            std::cerr << "Failed to write normalized vocab TSV: " << out_vocab_path << "\n";
            return 1;
        }

        return 0;
    }

    int run_normalize(int argc, char** argv) {
        std::string input_path;
        std::string input_format = "bin";
        std::string output_path;
        std::string output_format = "bin";
        std::string normalizer_name = "basic";
        extractor_config cfg;

        for (int i = 2; i < argc; i++)
        {
            const std::string_view arg = argv[i];
            auto need_val = [&](std::string& dst) -> bool {
                if (i + 1 >= argc)
                {
                    std::cerr << "Missing value for " << arg << "\n";
                    return false;
                }
                dst = argv[++i];
                return true;
            };

            if (arg == "--input")
            {
                if (!need_val(input_path))
                {
                    return 2;
                }
            }
            else if (arg == "--input-format")
            {
                if (!need_val(input_format))
                {
                    return 2;
                }
            }
            else if (arg == "--output")
            {
                if (!need_val(output_path))
                {
                    return 2;
                }
            }
            else if (arg == "--output-format")
            {
                if (!need_val(output_format))
                {
                    return 2;
                }
            }
            else if (arg == "--normalizer")
            {
                if (!need_val(normalizer_name))
                {
                    return 2;
                }
            }
            else if (arg == "--threads")
            {
                std::string val;
                if (!need_val(val))
                {
                    return 2;
                }
                try
                {
                    cfg.num_threads = std::stoull(val);
                }
                catch (...)
                {
                    std::cerr << "Invalid --threads value: " << val << "\n";
                    return 2;
                }
            }
            else if (arg == "--batch-size")
            {
                std::string val;
                if (!need_val(val))
                {
                    return 2;
                }
                try
                {
                    cfg.batch_size = std::stoull(val);
                }
                catch (...)
                {
                    std::cerr << "Invalid --batch-size value: " << val << "\n";
                    return 2;
                }
            }
            else if (arg == "--help" || arg == "-h")
            {
                print_usage();
                return 0;
            }
            else
            {
                std::cerr << "Unknown option: " << arg << "\n";
                return 2;
            }
        }

        if (input_path.empty() || output_path.empty())
        {
            std::cerr << "Missing required options (--input, --output)\n";
            return 2;
        }
        if (output_format != "bin" && output_format != "tsv")
        {
            std::cerr << "Unknown --output-format: " << output_format << "\n";
            return 2;
        }

        auto p_normalizer = create_normalizer(normalizer_name);
        if (!p_normalizer)
        {
            std::cerr << "Unknown normalizer: " << normalizer_name << "\n";
            return 2;
        }

        auto p_reader = make_corpus_reader(input_path, input_format);
        if (!p_reader || p_reader->has_error())
        {
            std::cerr << "Failed to open input (" << input_format << "): " << input_path << "\n";
            return 1;
        }

        feature_extractor extractor(cfg, p_normalizer);
        if (!extractor.normalize_corpus(*p_reader, output_path, /*binary_output=*/(output_format == "bin")))
        {
            std::cerr << "Corpus normalization failed\n";
            return 1;
        }

        return 0;
    }

} // namespace

int main(int argc, char** argv) {
    if (argc < 2)
    {
        print_usage();
        return 2;
    }

    const std::string_view cmd = argv[1];
    if (cmd == "--help" || cmd == "-h")
    {
        print_usage();
        return 0;
    }
    if (cmd == "extract")
    {
        return run_extract(argc, argv);
    }
    if (cmd == "normalize")
    {
        return run_normalize(argc, argv);
    }

    std::cerr << "Unknown subcommand: " << cmd << "\n";
    print_usage();
    return 2;
}
