// The engine's generation loop (#152): the model, its tokenizer, and one
// sequence in the caches. Chunked prefill (continuing the cached sequence when
// a prompt extends it), greedy decode with the device argmax or speculative
// MTP decoding, host sampling otherwise, stopping on the end-of-generation
// tokens. Shared by the C ABI, the server and omph-generate.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "format/gguf.hh"
#include "model/runner.hh"
#include "model/diskcache.hh"
#include "model/sampler.hh"
#include "runtime/options.hh"
#include "text/json_grammar.hh"
#include "text/tokenizer.hh"

namespace omph::model {

// An encoded image (#160): nx x ny embedding rows (n_embd floats each, row
// major), and the SHA-256 of the bytes it was decoded from -- the identity of
// its rows and the encoder's cache key (#339: FNV's low bits were easy to
// collide on purpose).
struct Image {
    std::vector<float> embd;
    int nx = 0;
    int ny = 0;
    std::string digest;  // lowercase hex of the bytes, 64 characters
    int64_t n_tokens() const { return (int64_t) nx * ny; }
};

struct GenerateRequest {
    int64_t max_tokens = 256;
    Sampling sampling;
    bool speculative = true;   // MTP drafts when the model has them: greedy gets plain greedy's tokens,
                               // sampling plain sampling's distribution (speculative sampling, #197)
    std::vector<int32_t> stop;  // extra stop tokens (the end-of-generation ones always stop)
    // Constrained JSON (`response_format`): the generated text conforms to the
    // schema, and the generation ends when the JSON does. With
    // `json_after_think` the constraint starts after `</think>`.
    std::shared_ptr<const omph::text::JsonSchema> json;
    bool json_after_think = false;
    // The images of the prompt, one per <|image_pad|> token, in order (#160).
    std::vector<std::shared_ptr<const Image>> images;
    std::vector<float> * prefill_logits = nullptr;  // validation: the logits after the prompt
    // validation: decode these tokens instead of choosing (one per step, no
    // speculation), appending every step's logits row (the prompt's first)
    const std::vector<int32_t> * force = nullptr;
    std::vector<float> * forced_logits = nullptr;
    // A long prompt is minutes of work with nothing to show: the server turns
    // this into a progress line every few seconds (#310). Called after every
    // prefill chunk with the tokens fed so far and the total.
    // Called after every prefill chunk with the tokens fed so far and the
    // total, both counted from where this request's prefill started (a resumed
    // prefix is not fed again, #338). False aborts the prefill: the caller's
    // client is gone, or the run must stop.
    std::function<bool(int64_t done, int64_t total)> on_prefill;
};

struct GenerateResult {
    enum class Stop { Length, EndOfGeneration, StopToken, Callback, ContextFull, Error };
    std::vector<int32_t> tokens;  // generated, including a final stop token
    Stop stop = Stop::Length;
    int64_t prompt_tokens = 0;    // with each image's tokens
    int64_t cached_tokens = 0;    // of the prompt, already in the caches
    bool restored = false;        // ... from a checkpoint (#158) or a saved conversation (#179)
    bool restored_disk = false;   // ... from the on-disk conversation (#437)
    bool saved = false;           // the previous conversation went to host RAM (#179)
    double checkpoint_ms = 0.0;   // saving / restoring checkpoints and conversations (in prefill_ms)
    double disk_ms = 0.0;         // reading a saved conversation back (#437)
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int64_t drafted = 0;
    int64_t accepted = 0;
    int64_t ngram_steps = 0;      // verifications whose drafts came from n-gram lookup (#199)
};

class Generator {
public:
    struct Config {
        std::string model;
        int64_t context = 8192;  // KV capacity
        int64_t chunk = 512;     // prefill chunk (activation buffers)
        bool mtp = true;         // load the MTP block for speculative decoding
        int64_t draft_k = 3;     // drafts per speculative step (#126: 3 is the best)
        std::string dflash;      // a DFlash2 drafter .omph (#245): its drafts (block - 1 per step)
                                 // instead of the MTP block's, which is then not loaded
        int64_t cache_mib = 2048;  // host RAM for sequence checkpoints (#158); 0: none
        int64_t kv_ram_mib = 8192;  // host RAM for whole conversations (#179); 0: none
        std::string cache_dir;      // the saved conversations mirrored to disk (#437); empty: off
        int64_t cache_dir_mib = 8192;  // the disk budget, least recently used first
    };
    Generator(const Config & config, const omph::runtime::EnvOptions & env);
    ~Generator();
    Generator(const Generator &) = delete;
    Generator & operator=(const Generator &) = delete;

    const omph::text::Tokenizer & tokenizer() const { return *tokenizer_; }
    int64_t context() const { return config_.context; }

    // The source GGUF's `tokenizer.chat_template` metadata (the .omph copies
    // the KV block): the server's /props reports it to the web UI (#378).
    // Empty when the file carries none.
    std::string chat_template() const;

    // Generates after `prompt`. on_token(id) gets every generated token as it
    // is decided; returning false stops (Stop::Callback). The prompt continues
    // the cached sequence when it starts with it, else the latest checkpoint
    // within their common prefix (#158), else the caches restart. A throw
    // anywhere inside leaves the caches reset, not half-advanced (#337).
    GenerateResult generate(const std::vector<int32_t> & prompt, const GenerateRequest & request,
                            const std::function<bool(int32_t)> & on_token);
    // Prefills a text-only prompt prefix into the caches, generating nothing,
    // unless the cached sequence already starts with it: the text before a
    // prompt's first image while the CPU encodes it (#180). False on error.
    bool prefill(const std::vector<int32_t> & prefix);
    // The request being generated, its counters so far (drafted, accepted):
    // valid inside on_token only (progress reports, #231).
    const GenerateResult & running() const { return *running_; }

private:
    const GenerateResult * running_ = nullptr;
    bool is_eog(int32_t id) const;
    // generate(), without the unwind guard (#337)
    GenerateResult generate_inner(const std::vector<int32_t> & prompt, const GenerateRequest & request,
                                  const std::function<bool(int32_t)> & on_token);
    // A prompt with its images expanded: an image's positions hold the id
    // `-1 - its occurrence index` (negative: never a vocabulary token), and
    // the digests table says which image each index is; prefix reuse compares
    // the digests, not only the ids (#363). M-RoPE positions when there are
    // images.
    struct Expanded {
        std::vector<int32_t> tokens;
        std::vector<const Image *> image_of;  // per position: its image, or null
        std::vector<int64_t> image_row;       // per position: the row in its image
        std::vector<std::string> images;      // per image occurrence: its digest (#363)
        std::vector<int64_t> image_start;     // per occurrence: its first position (#363)
        std::vector<int32_t> mpos;            // 3 per position, or empty (text only)
        int64_t rope_end = 0;                 // the RoPE position after the prompt
    };
    bool expand(const std::vector<int32_t> & prompt, const GenerateRequest & req, Expanded & out) const;
    bool feed(const Expanded & p, const GenerateRequest & req, int64_t from,
              std::vector<float> & last_logits, const std::vector<int64_t> & cuts, GenerateResult & res);
    // Sequence checkpoints (#158): the state after tokens[0, pos), in pinned
    // host RAM; valid while seq_ starts with `tokens` -- images compared by
    // their digests (#363).
    struct Checkpoint {
        std::vector<int32_t> tokens;
        void * host = nullptr;
        uint64_t used = 0;  // LRU clock
        std::vector<std::string> images;  // the prefix's image occurrences, in order
    };
    bool valid(const Checkpoint & c) const;
    int64_t resume(const std::vector<int32_t> & prompt, const std::vector<std::string> & images,
                   GenerateResult & res);
    std::vector<int64_t> checkpoint_positions(const std::vector<int32_t> & prompt, int64_t from) const;
    bool save_checkpoint(const std::vector<int32_t> & prompt, int64_t pos, std::vector<std::string> images);
    void drop_checkpoints(bool all);
    // Conversations (#179): when a prompt leaves the cached sequence (another
    // conversation), that sequence goes to pinned host RAM first: its whole
    // quantized KV and its state at several points -- its end, and its valid
    // checkpoints (a chat's next turn drops the reasoning, so it continues the
    // sequence only up to the last <|im_start|>). A later prompt that continues
    // one of those points restores it with an upload instead of a prefill. LRU
    // within kv_ram_mib; points before kSnapshotMin are cheaper to prefill.
    static constexpr int64_t kSnapshotMin = 2048;
    struct Snapshot {
        std::vector<int32_t> tokens;
        void * host = nullptr;          // the KV prefix (kv bytes), then one checkpoint per point
        size_t bytes = 0;
        size_t kv = 0;
        std::vector<int64_t> points;    // ascending
        uint64_t used = 0;
        std::vector<std::string> images;  // the sequence's image occurrences, in order (#363)
        // #437: the disk write of this snapshot is pending while the flag is
        // false; the eviction skips it (the writer reads the pinned buffer).
        std::unique_ptr<std::atomic<bool>> disk;
    };
    void save_snapshot(const std::vector<int32_t> & prompt, const std::vector<std::string> & images,
                       GenerateResult & res);
    // Pinned buffers for the snapshot store, kept and handed back out instead of
    // hipHostMalloc + hipHostFree per conversation switch. Multi-GB pinned
    // alloc/free churn stalls the amdgpu driver: #375 is the server spinning in
    // kernel time with no syscall and the GPU idle, reproduced by switching
    // conversations with --kv-ram. One spare buffer is held at most - what a
    // save already needed transiently - and the eviction accounting ignores it.
    void * snap_host(size_t bytes);
    void snap_release(void * host, size_t bytes);
    std::vector<std::pair<void *, size_t>> snap_free_;

    Config config_;
    omph::runtime::EnvOptions env_;
    std::unique_ptr<omph::gguf::File> file_;
    std::unique_ptr<omph::text::Tokenizer> tokenizer_;
    std::unique_ptr<Runner> runner_;
    std::vector<int32_t> eog_;
    std::unique_ptr<omph::text::TokenBytes> token_bytes_;  // built by the first constrained request
    std::vector<int32_t> seq_;  // the tokens whose KV / state are in the caches
    // The digest of each image occurrence in seq_ (index = -1 - id, #363):
    // prefix matching compares these, so a different image at the same set of
    // positions never reuses the other one's KV.
    std::vector<std::string> seq_images_;
    std::vector<Checkpoint> checkpoints_;
    std::vector<void *> spare_;  // host buffers of evicted checkpoints
    std::vector<Snapshot> snapshots_;
    DiskCache disk_;              // #437
    std::string disk_key_;        // the model's digest, for the file names
    size_t snapshot_total_ = 0;
    size_t max_checkpoints_ = 0;
    size_t n_buffers_ = 0;
    uint64_t clock_ = 0;
    int32_t im_start_ = -1;
    int32_t image_pad_ = -1;
    std::mt19937_64 rng_;
};

} // namespace omph::model
