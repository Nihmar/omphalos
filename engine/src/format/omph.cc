#include "format/omph.hh"

#include "format/gguf.hh"
#include "format/repack.hh"
#include "format/sha256.hh"

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace omph::format {

namespace {

constexpr uint64_t kTensorAlign = 256;

void fail(const std::string & msg) { throw std::runtime_error("omph-convert: " + msg); }

class Writer {
public:
    explicit Writer(const std::string & path) : f_(std::fopen(path.c_str(), "wb")) {
        if (f_ == nullptr) {
            fail("cannot create " + path);
        }
    }
    ~Writer() {
        if (f_ != nullptr) {
            std::fclose(f_);
        }
    }
    void bytes(const void * p, const size_t n) {
        if (n > 0 && std::fwrite(p, 1, n, f_) != n) {
            fail("write failed");
        }
        pos_ += n;
    }
    template <class T>
    void pod(const T v) { bytes(&v, sizeof v); }
    void str(const std::string & s) {
        pod<uint64_t>(s.size());
        bytes(s.data(), s.size());
    }
    void pad_to(const uint64_t off) {
        static const uint8_t zero[4096] = {};
        while (pos_ < off) {
            const size_t n = (size_t) std::min<uint64_t>(off - pos_, sizeof zero);
            bytes(zero, n);
        }
    }
    uint64_t pos() const { return pos_; }
    void close() {
        if (std::fclose(f_) != 0) {
            f_ = nullptr;
            fail("close failed");
        }
        f_ = nullptr;
    }

private:
    std::FILE * f_;
    uint64_t pos_ = 0;
};

// GGUF value type ids (gguf::ValueType)
constexpr uint32_t kU32 = 4, kStr = 8, kArr = 9, kU64 = 10;

// One tensor of the .omph file: a whole GGUF tensor, or a row range of one.
// The qwen4exp quants merge projections that read the same input into one
// matrix (#573); the engine resolves them as separate tensors, so the
// converter splits them by rows (a quantized row is independent of the
// others: the split is bit-exact and costs no dequantization).
struct Out {
    std::string name;
    const gguf::TensorInfo * src = nullptr;
    uint64_t row0 = 0;
    uint64_t rows = 0;  // 0: every row of src
    std::vector<uint64_t> ne;  // the output's dimensions (ne[1] == rows)
    // Keep the rows' GGUF bytes instead of the engine layout: the engine
    // dequantizes this tensor to f32 at load (qwen4exp's Q8_0 beta / alpha,
    // #573).
    bool raw = false;
};

uint64_t meta_u64(const gguf::File & f, const std::string & key, const uint64_t fallback = 0) {
    uint64_t v = 0;
    if (const gguf::Value * m = f.find(key); m != nullptr && m->as_u64(v)) {
        return v;
    }
    return fallback;
}

// The output tensors of a source tensor: itself, or its row split.
void split_tensor(const gguf::File & src, const gguf::TensorInfo & t, std::vector<Out> & out) {
    const auto whole = [&]() {
        Out o;
        o.name = t.name;
        o.src = &t;
        o.ne = t.ne;
        out.push_back(std::move(o));
    };
    const int64_t k = (int64_t) t.ne[0];
    const int64_t n_out = (int64_t) t.ne[1];
    const int64_t total = quant_rows(t.type, k, t.nbytes);
    // `prefix` is the tensor's name up to the projection (with the dot), e.g.
    // "blk.3.hc_attn_"; `a` and `b` are the two merged parts' names.
    const auto split = [&](const std::string & prefix, const std::string & a, const int64_t n_a,
                           const std::string & b, const int64_t n_b) {
        if (n_a <= 0 || n_b <= 0 || n_a + n_b != n_out || total != n_out) {
            return false;
        }
        for (int which = 0; which < 2; ++which) {
            Out o;
            o.name = prefix + (which == 0 ? a : b);
            o.src = &t;
            o.row0 = (uint64_t) (which == 0 ? 0 : n_a);
            o.rows = (uint64_t) (which == 0 ? n_a : n_b);
            o.ne = t.ne;
            o.ne[1] = o.rows;
            out.push_back(std::move(o));
        }
        return true;
    };
    const std::string ssm = "qwen4exp.";
    for (const char * which : {"hc_attn", "hc_ffn"}) {
        const std::string merged = std::string(".") + which + "_down_inject.weight";
        if (t.name.size() > merged.size() &&
            t.name.compare(t.name.size() - merged.size(), merged.size(), merged) == 0) {
            const int64_t hc = (int64_t) meta_u64(src, ssm + "hyper_connection.count");
            const int64_t lr = (int64_t) meta_u64(src, ssm + "hyper_connection.low_rank");
            const std::string prefix = t.name.substr(0, t.name.size() - merged.size()) + "." + which + "_";
            if (split(prefix, "down.weight", lr, "inject.weight", hc)) {
                // the inject rows are fewer than a tile (hc = 4): keep them as
                // GGUF blocks, which the legacy Q8_0 GEMV reads (the tiled
                // layouts need a multiple of 16 rows)
                out[out.size() - 1].raw = true;
                return;
            }
        }
    }
    const std::string qkv = ".attn_qkv_gate.weight";
    if (t.name.size() > qkv.size() &&
        t.name.compare(t.name.size() - qkv.size(), qkv.size(), qkv) == 0) {
        const int64_t s = (int64_t) meta_u64(src, ssm + "ssm.state_size");
        const int64_t n_kh = (int64_t) meta_u64(src, ssm + "ssm.group_count");
        const int64_t n_vh = (int64_t) meta_u64(src, ssm + "ssm.time_step_rank");
        const std::string prefix = t.name.substr(0, t.name.size() - qkv.size()) + ".";
        if (split(prefix, "attn_qkv.weight", s * (2 * n_kh + n_vh), "attn_gate.weight", s * n_vh)) {
            return;
        }
    }
    const std::string ba = ".ssm_beta_alpha.weight";
    if (t.name.size() > ba.size() && t.name.compare(t.name.size() - ba.size(), ba.size(), ba) == 0) {
        const int64_t n_vh = (int64_t) meta_u64(src, ssm + "ssm.time_step_rank");
        const std::string prefix = t.name.substr(0, t.name.size() - ba.size()) + ".";
        if (split(prefix, "ssm_beta.weight", n_vh, "ssm_alpha.weight", n_vh)) {
            // the delta rule reads both as f32 (or BF16) weights; a quantized
            // pair stays in its GGUF blocks so the loader can dequantize it
            // exactly (#573)
            out[out.size() - 2].raw = true;
            out[out.size() - 1].raw = true;
            return;
        }
    }
    whole();
}

} // namespace

ConvertStats convert_to_omph(const std::string & in_path, const std::string & out_path,
                             const std::function<void(uint64_t, uint64_t)> & progress) {
    const gguf::File src(in_path);
    if (src.omph()) {
        fail(in_path + " is already an .omph file");
    }
    ConvertStats st;
    st.bytes_in = src.size();
    st.source_sha256 = sha256_hex(src.base(), src.size());

    // The output tensor list: the source tensors, some split by rows (#573).
    const std::vector<gguf::TensorInfo> & ts = src.tensors();
    std::vector<Out> outs;
    outs.reserve(ts.size() + 128);
    for (const gguf::TensorInfo & t : ts) {
        split_tensor(src, t, outs);
    }

    // every output tensor's layout and stored size, in table order
    std::vector<uint32_t> layouts(outs.size(), gguf::kLayoutGguf);
    std::vector<uint64_t> stored(outs.size());
    std::vector<uint64_t> offsets(outs.size());
    uint64_t off = 0;
    for (size_t i = 0; i < outs.size(); ++i) {
        const Out & o = outs[i];
        const gguf::TensorInfo & t = *o.src;
        const int64_t k = (int64_t) t.ne[0];
        const int64_t rows = o.rows > 0 ? (int64_t) o.rows : quant_rows(t.type, k, t.nbytes);
        const uint32_t layout = rows > 0 && !o.raw ? engine_layout(t.type, rows) : 0;
        // the token embedding and qwen4exp's per-layer embedding table stay as
        // they are: the engine gathers their rows on the host
        const bool gather = t.name == "token_embd.weight" || t.name == "per_layer_token_embd.weight";
        if (layout != 0 && !gather) {
            const int64_t bytes = engine_layout_bytes(t.type, rows, k);
            if (bytes <= 0) {
                fail(o.name + " does not fit its engine layout (rows " + std::to_string(rows) + ")");
            }
            layouts[i] = layout;
            stored[i] = (uint64_t) bytes;
        } else {
            // a split keeps its rows' GGUF bytes as they are
            stored[i] = o.rows > 0 ? (uint64_t) ((t.nbytes / (uint64_t) (t.ne.size() > 1 ? t.ne[1] : 1)) * o.rows)
                                   : t.nbytes;
        }
        offsets[i] = off;
        off = (off + stored[i] + kTensorAlign - 1) / kTensorAlign * kTensorAlign;
    }

    Writer w(out_path);
    w.pod<uint32_t>(0x48504D4Fu);  // "OMPH"
    w.pod<uint32_t>(3);            // the GGUF v3 container
    w.pod<uint64_t>(outs.size());
    w.pod<uint64_t>(src.kv_count() + 4);
    w.bytes(src.base() + src.kv_begin(), (size_t) (src.kv_end() - src.kv_begin()));
    w.str("omph.format_version");
    w.pod<uint32_t>(kU32);
    w.pod<uint32_t>(gguf::kOmphFormatVersion);
    w.str("omph.source_sha256");
    w.pod<uint32_t>(kStr);
    w.str(st.source_sha256);
    w.str("omph.tensor_layouts");
    w.pod<uint32_t>(kArr);
    w.pod<uint32_t>(kU32);
    w.pod<uint64_t>(layouts.size());
    w.bytes(layouts.data(), layouts.size() * sizeof(uint32_t));
    w.str("omph.tensor_bytes");
    w.pod<uint32_t>(kArr);
    w.pod<uint32_t>(kU64);
    w.pod<uint64_t>(stored.size());
    w.bytes(stored.data(), stored.size() * sizeof(uint64_t));
    for (size_t i = 0; i < outs.size(); ++i) {
        w.str(outs[i].name);
        w.pod<uint32_t>((uint32_t) outs[i].ne.size());
        for (const uint64_t n : outs[i].ne) {
            w.pod<uint64_t>(n);
        }
        w.pod<uint32_t>(outs[i].src->type);
        w.pod<uint64_t>(offsets[i]);
    }
    // the data section: aligned as the copied general.alignment (or the
    // default) says, which divides the 256-byte tensor alignment
    uint64_t alignment = 32;
    if (const gguf::Value * a = src.find("general.alignment")) {
        uint64_t v = 0;
        if (a->as_u64(v) && v > 0) {
            alignment = v;
        }
    }
    if (kTensorAlign % alignment != 0) {
        fail("general.alignment " + std::to_string(alignment) + " does not divide 256");
    }
    const uint64_t data_start = (w.pos() + alignment - 1) / alignment * alignment;
    w.pad_to(data_start);
    std::vector<uint8_t> packed;
    std::vector<uint8_t> rebuilt;
    for (size_t i = 0; i < outs.size(); ++i) {
        const Out & o = outs[i];
        const gguf::TensorInfo & t = *o.src;
        w.pad_to(data_start + offsets[i]);
        const int64_t k = (int64_t) t.ne[0];
        const int64_t all_rows = quant_rows(t.type, k, t.nbytes);
        const uint64_t row_bytes = all_rows > 0 ? t.nbytes / (uint64_t) all_rows : 0;
        const uint8_t * gguf_bytes =
            src.tensor_data(t) + (uint64_t) o.row0 * row_bytes;
        const int64_t rows = o.rows > 0 ? (int64_t) o.rows : all_rows;
        const uint64_t slice_bytes = o.rows > 0 ? row_bytes * (uint64_t) rows : t.nbytes;
        if (layouts[i] != gguf::kLayoutGguf) {
            packed.clear();  // the layouts' padding is left unwritten: zeros, not the previous tensor
            if (!to_engine_layout(t.type, gguf_bytes, rows, k, packed) || packed.size() != stored[i]) {
                fail("repack failed for " + o.name);
            }
            // bit-exact: the stored layout must rebuild the GGUF bytes
            if (!from_engine_layout(t.type, packed.data(), rows, k, rebuilt) ||
                rebuilt.size() != slice_bytes ||
                std::memcmp(rebuilt.data(), gguf_bytes, (size_t) slice_bytes) != 0) {
                fail("the repacked " + o.name + " does not rebuild the GGUF bytes");
            }
            w.bytes(packed.data(), packed.size());
            ++st.repacked;
        } else {
            w.bytes(gguf_bytes, (size_t) slice_bytes);
        }
        ++st.tensors;
        if (progress) {
            progress(i + 1, outs.size());
        }
    }
    st.bytes_out = w.pos();
    w.close();
    return st;
}

} // namespace omph::format
