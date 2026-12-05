// The model's hyperparameters, read from the GGUF metadata and checked against
// what the kernels hard-code (the qwen35 family: Qwen3.8-27B dense, the
// qwen35moe expert models, #490).
#pragma once

#include "format/gguf.hh"

#include <cstdint>
#include <string>

namespace omph::model {

struct HParams {
    std::string arch;  // general.architecture (qwen35, qwen35moe, qwen4exp)
    int64_t n_embd = 0;
    int64_t n_layer = 0;
    int64_t n_vocab = 0;
    int64_t n_head = 0;
    int64_t n_head_kv = 0;
    int64_t gqa_group = 0;  // query heads per KV head, n_head / n_head_kv
    int64_t head_dim = 0;
    int64_t n_rot = 0;
    int64_t n_ff = 0;  // dense FFN width (0 on an expert model: see n_ff_exp)
    int64_t ssm_n_kh = 0;
    int64_t ssm_n_vh = 0;
    int64_t ssm_s = 0;
    int64_t ssm_inner = 0;
    int64_t ssm_conv_k = 0;
    // Mixture of experts (qwen35moe; 0 on a dense model)
    int64_t n_expert = 0;       // routed experts per layer
    int64_t n_expert_used = 0;  // experts one token goes through
    int64_t n_ff_exp = 0;       // an expert's FFN width
    int64_t n_ff_shexp = 0;     // the shared expert's FFN width
    double eps = 1e-6;
    double freq_base = 10000.0;
    int rope_sections[3] = {0, 0, 0};  // M-RoPE t / h / w frequency pairs (#160)

    // --- qwen4exp (#573) ---
    // Hyper-connections: `hc` residual streams of n_embd, mixed through a
    // low-rank (hc_low_rank) down/up pair instead of a layer norm.
    int64_t hc = 0;
    int64_t hc_low_rank = 0;
    // QSA indexer: `indexer_n_head` heads of `indexer_head_dim` score the keys
    // of every `compress_ratio` positions; the top `indexer_top_k` blocks plus
    // the incomplete tail are attended.
    int64_t indexer_n_head = 0;
    int64_t indexer_head_dim = 0;
    int64_t indexer_top_k = 0;
    std::vector<int> compress_ratio;         // per layer (0: no indexer)
    // Per-layer embeddings: the 1-gram-less n-gram hash table at `ple_layers`.
    int64_t ple_ngram = 0;
    int64_t ple_heads_per_ngram = 0;
    int64_t ple_n_heads = 0;  // (ple_ngram - 1) * ple_heads_per_ngram
    int64_t ple_head_dim = 0;
    int64_t ple_conv_kernel = 0;
    int64_t ple_eos = 0;
    int64_t ple_image = 0;
    std::vector<int> ple_layers;
    std::vector<int64_t> ple_layer_multipliers;
    std::vector<int64_t> ple_head_offsets;
    std::vector<int64_t> ple_head_vocab_sizes;

    bool moe() const { return n_expert > 0; }
    bool qwen4() const { return arch == "qwen4exp"; }
    bool is_ple(const int64_t il) const {
        for (const int l : ple_layers) {
            if (l == il) return true;
        }
        return false;
    }
};

// Throws when a hyperparameter is missing or outside what the kernels support.
HParams read_hparams(const omph::gguf::File & f);

// Elements of a tensor.
int64_t numel(const omph::gguf::TensorInfo & t);

} // namespace omph::model
