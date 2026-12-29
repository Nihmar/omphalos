#include "model/generator.hh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>

#include "model/ngram.hh"
#include "runtime/timing.hh"

#include <hip/hip_runtime.h>

namespace omph::model {

Generator::Generator(const Config & config, const omph::runtime::EnvOptions & env)
    : config_(config), env_(env) {
    if (config_.chunk <= 0 || config_.context <= 0) {
        throw std::runtime_error("generator: chunk and context must be positive");
    }
    if (std::min(config_.chunk, config_.context) < 16) {
        // The n-gram drafts verify up to 16 tokens by default (#199): a smaller
        // activation or KV would make enable_speculation below throw with an
        // internal-sounding message (#343).
        throw std::runtime_error("generator: the prefill chunk (and the context) must be at least 16 "
                                 "tokens: a verification reads up to 16");
    }
    file_ = std::make_unique<omph::gguf::File>(config_.model);
    tokenizer_ = std::make_unique<omph::text::Tokenizer>(*file_);
    // The decode configuration: repacked weights for the GEMVs, one logits
    // row, the KV for the whole context.
    if (!config_.dflash.empty()) {
        config_.mtp = false;
    }
    runner_ = std::make_unique<Runner>(config_.model, std::min(config_.chunk, config_.context),
                                       /*use_gemv=*/true, env_, /*last_logits_only=*/true,
                                       config_.context, config_.mtp, config_.dflash);
    if (runner_->dflash_on()) {
        config_.draft_k = runner_->dflash_block() - 1;
    } else if (runner_->hparams().moe()) {
        // the second model's MTP: one draft per step (#496: 10-16 % faster than
        // the plain decode; K = 2 is even, 3 loses - a verification's tokens
        // read different experts, so the verified rows are not cheap)
        config_.draft_k = 1;
    }
    // #437: mirror the saved conversations to disk. The key is the .omph's
    // source digest: a reconverted or re-quantized model never reuses a file.
    if (!config_.cache_dir.empty()) {
        disk_key_ = "nomodel0";
        if (const omph::gguf::Value * v = file_->find("omph.source_sha256")) {
            std::string_view sha;
            if (v->as_str(sha) && sha.size() >= 8) {
                disk_key_.assign(sha.substr(0, 8));
            }
        }
        (void) disk_.open(config_.cache_dir, disk_key_, config_.cache_dir_mib);
    }
    if (config_.mtp || runner_->dflash_on()) {
        // n-gram drafts (#199) verify up to OMPH_SPEC_ROWS tokens: an edit or a
        // quote chains to the match's end, which #415 measured always hits the
        // budget (#454)
        runner_->enable_speculation(env_.ngram ? std::max<int64_t>(config_.draft_k + 1, env_.spec_rows)
                                              : config_.draft_k + 1);
    }
    for (const char * t : {"<|im_end|>", "<|endoftext|>"}) {
        const int32_t id = tokenizer_->find(t);
        if (id >= 0) eog_.push_back(id);
    }
    if (tokenizer_->eos() >= 0 && !is_eog(tokenizer_->eos())) {
        eog_.push_back(tokenizer_->eos());
    }
    im_start_ = tokenizer_->find("<|im_start|>");
    image_pad_ = tokenizer_->find("<|image_pad|>");
    if (config_.cache_mib > 0) {
        max_checkpoints_ = (size_t) (config_.cache_mib << 20) / runner_->checkpoint_bytes();
    }
}

Generator::~Generator() {
    for (const Snapshot & s : snapshots_) {
        (void) hipHostFree(s.host);
    }
    for (const auto & [p, bytes] : snap_free_) {
        (void) p;
        (void) bytes;
        (void) hipHostFree(p);
    }
}

// One spare pinned buffer, reused by the next save (#375: the driver stalls on
// the alloc/free churn of multi-GB regions, not on their content).
void * Generator::snap_host(const size_t bytes) {
    for (size_t i = 0; i < snap_free_.size(); ++i) {
        if (snap_free_[i].second >= bytes) {
            void * p = snap_free_[i].first;
            snap_free_.erase(snap_free_.begin() + (std::ptrdiff_t) i);
            return p;
        }
    }
    void * p = nullptr;
    if (hipHostMalloc(&p, bytes) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    return p;
}

void Generator::snap_release(void * host, const size_t bytes) {
    if (host == nullptr) {
        return;
    }
    if (snap_free_.empty()) {  // keep at most one: the peak does not grow
        snap_free_.emplace_back(host, bytes);
        return;
    }
    (void) hipHostFree(host);
}

std::string Generator::chat_template() const {
    const omph::gguf::Value * v = file_->find("tokenizer.chat_template");
    std::string_view s;
    if (v != nullptr && v->as_str(s)) {
        return std::string(s);
    }
    return {};
}

bool Generator::is_eog(const int32_t id) const {
    return std::find(eog_.begin(), eog_.end(), id) != eog_.end();
}

namespace {
// One position of two sequences: the ids equal, and when they are negative (an
// image's rows) the digests of that occurrence equal too (#363).
bool token_equal(const std::vector<int32_t> & a, const std::vector<std::string> & ai, const size_t i,
                 const std::vector<int32_t> & b, const std::vector<std::string> & bi) {
    if (a[i] != b[i]) {
        return false;
    }
    if (a[i] >= 0) {
        return true;
    }
    const size_t idx = (size_t) (-1 - a[i]);
    return idx < ai.size() && idx < bi.size() && ai[idx] == bi[idx];
}

bool prefix_equal(const std::vector<int32_t> & a, const std::vector<std::string> & ai,
                  const std::vector<int32_t> & b, const std::vector<std::string> & bi, const size_t n) {
    if (n > a.size() || n > b.size()) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!token_equal(a, ai, i, b, bi)) {
            return false;
        }
    }
    return true;
}
} // namespace

// Runs toks[from..] at positions from.. in prefill chunks; the last chunk's
// logits row ends in last_logits. A chunk also ends at each of `cuts`, where
// a checkpoint is saved.
bool Generator::feed(const Expanded & p, const GenerateRequest & req, const int64_t from,
                     std::vector<float> & last_logits, const std::vector<int64_t> & cuts,
                     GenerateResult & res) {
    const std::vector<int32_t> & toks = p.tokens;
    const int64_t n = (int64_t) toks.size();
    const int64_t ne = runner_->hparams().n_embd;
    size_t ci = 0;
    std::vector<float> rows;  // the chunk's image rows
    for (int64_t off = from; off < n;) {
        while (ci < cuts.size() && cuts[ci] <= off) ++ci;
        int64_t end = std::min<int64_t>(off + config_.chunk, n);
        const bool cut = ci < cuts.size() && cuts[ci] <= end;
        if (cut) end = cuts[ci];
        const std::vector<int32_t> part(toks.begin() + off, toks.begin() + end);
        ForwardInputs in;
        rows.clear();
        for (int64_t j = off; j < end; ++j) {
            if (const Image * im = p.image_of[(size_t) j]) {
                in.rows.push_back(j - off);
                const float * src = im->embd.data() + p.image_row[(size_t) j] * ne;
                rows.insert(rows.end(), src, src + ne);
            }
        }
        in.embd = rows.data();
        if (!p.mpos.empty()) in.mpos.assign(p.mpos.begin() + 3 * off, p.mpos.begin() + 3 * end);
        const bool with_inputs = !in.rows.empty() || !in.mpos.empty();
        if (!runner_->forward(part, last_logits, std::string(), off, end == n, nullptr,
                              with_inputs ? &in : nullptr)) {
            return false;
        }
        if (cut) {
            const double t0 = omph::runtime::now_ms();
            // the prefix's image occurrences, for the checkpoint's digest table (#363)
            std::vector<std::string> images;
            for (size_t k = 0; k < p.images.size() && p.image_start[k] < end; ++k) {
                images.push_back(p.images[k]);
            }
            if (!save_checkpoint(toks, end, std::move(images))) return false;
            res.checkpoint_ms += omph::runtime::now_ms() - t0;
        }
        if (req.on_prefill && !req.on_prefill(end - from, n - from)) {
            return false;  // the client went away: the caches are mid-chunk
        }
        off = end;
    }
    return true;
}

// The cached sequence still holds the checkpoint's tokens: its KV positions
// are the ones the checkpoint's state was computed with. The images of its
// prefix are compared by digest, not only by their occurrence ids (#363).
bool Generator::valid(const Checkpoint & c) const {
    return c.tokens.size() <= seq_.size() &&
           prefix_equal(c.tokens, c.images, seq_, seq_images_, c.tokens.size());
}

// Where to save checkpoints in toks[from..]: before <|im_start|> tokens (a
// special token: the tokens before it do not depend on what follows), the
// first two and the last one -- the start, the system/user boundary (a shared
// or rewritten system prompt keeps it; the start itself is usually position
// 0 and saves nothing) and the generation prompt (a retried answer, a history
// whose reasoning the client dropped). Only where the prefill it saves is at
// least kMinSaved tokens: each cut costs one more pass over the weights for
// the tokens after it, plus the copy (~150 ms, #158).
std::vector<int64_t> Generator::checkpoint_positions(const std::vector<int32_t> & toks, const int64_t from) const {
    constexpr int64_t kMinSaved = 512;
    std::vector<int64_t> cand;
    if (max_checkpoints_ == 0 || im_start_ < 0) return cand;
    for (int64_t p = std::max<int64_t>(from + 1, 1); p < (int64_t) toks.size(); ++p) {
        if (toks[(size_t) p] == im_start_) cand.push_back(p);
    }
    std::vector<int64_t> cuts;
    int64_t base = from;  // where a restore of this prompt would start without these cuts
    std::vector<int64_t> probe;
    if (!cand.empty()) probe.push_back(cand.front());
    if (cand.size() > 1) probe.push_back(cand[1]);
    if (cand.size() > 2) probe.push_back(cand.back());
    for (const int64_t p : probe) {
        if (p > base && p - base >= kMinSaved && (cuts.empty() || cuts.back() != p)) {
            cuts.push_back(p);
            base = p;
        }
    }
    return cuts;
}

bool Generator::save_checkpoint(const std::vector<int32_t> & toks, const int64_t pos,
                                std::vector<std::string> images) {
    void * buf = nullptr;
    if (checkpoints_.size() >= max_checkpoints_) {  // the least recently used goes
        auto lru = std::min_element(checkpoints_.begin(), checkpoints_.end(),
                                    [](const Checkpoint & a, const Checkpoint & b) { return a.used < b.used; });
        buf = lru->host;
        checkpoints_.erase(lru);
    } else if (!spare_.empty()) {
        buf = spare_.back();
        spare_.pop_back();
    } else {
        try {
            buf = runner_->checkpoint_alloc();
        } catch (const std::exception &) {  // no more pinned memory: keep what we have
            max_checkpoints_ = checkpoints_.size();
            return true;
        }
    }
    if (!runner_->checkpoint_save(buf)) {
        spare_.push_back(buf);
        return false;
    }
    checkpoints_.push_back(
        {std::vector<int32_t>(toks.begin(), toks.begin() + pos), buf, ++clock_, std::move(images)});
    return true;
}

// Drops the checkpoints that cannot become valid again (the cached sequence
// differs within their tokens), or all of them.
void Generator::drop_checkpoints(const bool all) {
    for (size_t i = checkpoints_.size(); i-- > 0;) {
        const Checkpoint & c = checkpoints_[i];
        const size_t m = std::min(c.tokens.size(), seq_.size());
        if (all || !prefix_equal(c.tokens, c.images, seq_, seq_images_, m)) {
            spare_.push_back(c.host);
            checkpoints_.erase(checkpoints_.begin() + (std::ptrdiff_t) i);
        }
    }
}

// Before a prompt that does not continue the cached sequence overwrites it:
// that sequence to host RAM (#179), with its state at its end and at its valid
// checkpoints, unless it is short or already saved. Saved conversations it
// extends are merged into it (their points kept); the least recently used go
// past the budget.
void Generator::save_snapshot(const std::vector<int32_t> & prompt, const std::vector<std::string> & images,
                              GenerateResult & res) {
    const int64_t n = (int64_t) seq_.size();
    if (config_.kv_ram_mib <= 0 || n < kSnapshotMin || prefix_equal(seq_, seq_images_, prompt, images, (size_t) n)) {
        return;
    }
    for (Snapshot & s : snapshots_) {  // already saved at this point
        if (prefix_equal(seq_, seq_images_, s.tokens, s.images, (size_t) n) &&
            std::count(s.points.begin(), s.points.end(), n) > 0) {
            s.used = ++clock_;
            return;
        }
    }
    const size_t kv = runner_->kv_prefix_bytes(n);
    const size_t cp = runner_->checkpoint_bytes();
    if (kv == 0) return;
    // the points and where their state comes from: the device (the end), a
    // checkpoint, or a saved conversation this one extends
    struct Point {
        int64_t pos;
        const void * from;
    };
    std::vector<Point> pts{{n, nullptr}};
    for (const Checkpoint & c : checkpoints_) {
        const int64_t p = (int64_t) c.tokens.size();
        if (p >= kSnapshotMin && p < n && valid(c)) pts.push_back({p, c.host});
    }
    std::vector<size_t> merged;
    for (size_t k = 0; k < snapshots_.size(); ++k) {
        const Snapshot & s = snapshots_[k];
        if (!prefix_equal(s.tokens, s.images, seq_, seq_images_, s.tokens.size())) continue;
        merged.push_back(k);
        for (size_t q = 0; q < s.points.size(); ++q) {
            pts.push_back({s.points[q], static_cast<const uint8_t *>(s.host) + s.kv + q * cp});
        }
    }
    std::sort(pts.begin(), pts.end(), [](const Point & a, const Point & b) { return a.pos < b.pos; });
    pts.erase(std::unique(pts.begin(), pts.end(), [](const Point & a, const Point & b) { return a.pos == b.pos; }),
              pts.end());
    const size_t bytes = kv + pts.size() * cp;
    const size_t budget = (size_t) config_.kv_ram_mib << 20;
    if (bytes > budget) return;
    const double t0 = omph::runtime::now_ms();
    void * host = snap_host(bytes);
    if (host == nullptr) {
        return;  // no pinned memory: the conversation will be prefilled again
    }
    Snapshot snap{seq_, host, bytes, kv, {}, ++clock_, seq_images_, nullptr};
    bool ok = runner_->kv_prefix_save(host, n);
    for (size_t q = 0; q < pts.size() && ok; ++q) {
        void * dst = static_cast<uint8_t *>(host) + kv + q * cp;
        if (pts[q].from == nullptr) {
            ok = runner_->checkpoint_save(dst);
        } else {
            std::memcpy(dst, pts[q].from, cp);
        }
        snap.points.push_back(pts[q].pos);
    }
    if (!ok) {
        // The snapshots it would have merged stay valid: they used to be freed
        // before this check, losing every saved conversation (#337).
        snap_release(host, bytes);
        return;
    }
    for (size_t q = merged.size(); q-- > 0;) {  // their points live on in snap
        Snapshot & old = snapshots_[merged[q]];
        if (old.disk != nullptr && !old.disk->load()) {
            continue;  // the writer is still reading its buffer (#437): keep it, its points are in snap
        }
        snap_release(old.host, old.bytes);
        snapshot_total_ -= old.bytes;
        snapshots_.erase(snapshots_.begin() + (std::ptrdiff_t) merged[q]);
    }
    while (!snapshots_.empty() && snapshot_total_ + bytes > budget) {  // the least recently used go
        auto lru = snapshots_.end();
        for (auto it = snapshots_.begin(); it != snapshots_.end(); ++it) {
            if (it->disk != nullptr && !it->disk->load()) {
                continue;  // the disk writer reads its pinned buffer (#437)
            }
            if (lru == snapshots_.end() || it->used < lru->used) {
                lru = it;
            }
        }
        if (lru == snapshots_.end()) {
            break;  // every snapshot is being written: over budget until the writer catches up
        }
        snap_release(lru->host, lru->bytes);
        snapshot_total_ -= lru->bytes;
        snapshots_.erase(lru);
    }
    snapshots_.push_back(std::move(snap));
    snapshot_total_ += bytes;
    // #437: mirror it to disk (the writer thread; it reads the pinned buffer, so
    // the eviction skips the snapshot until the write is done)
    if (disk_.enabled()) {
        Snapshot & fresh = snapshots_.back();
        DiskCache::Entry de;
        de.n = (int64_t) fresh.tokens.size();
        de.tokens = fresh.tokens;
        de.images = fresh.images;
        de.kv_bytes = (int64_t) fresh.kv;
        de.cp_bytes = runner_->checkpoint_bytes();
        de.points = fresh.points;
        de.file = disk_file_name(disk_key_, de.n, de.tokens);
        de.blob_hash = 0;  // filled by the writer (DiskCache::save hashes it there)
        fresh.disk = std::make_unique<std::atomic<bool>>(false);
        disk_.save(de, fresh.host, (int64_t) fresh.bytes, fresh.disk.get());
    }
    res.saved = true;
    res.checkpoint_ms += omph::runtime::now_ms() - t0;
}

// Brings the caches to the longest usable prefix of `prompt`: the cached
// sequence when the prompt extends it, else the latest valid checkpoint
// within their common prefix, else nothing. Returns its length. Prefixes with
// images compare the digests of each occurrence (#363).
int64_t Generator::resume(const std::vector<int32_t> & prompt, const std::vector<std::string> & images,
                          GenerateResult & res) {
    size_t common = 0;
    while (common < seq_.size() && common < prompt.size() &&
           token_equal(seq_, seq_images_, common, prompt, images)) {
        ++common;
    }
    // The caches already hold seq_ up to `common` for free when it is a prefix
    // of the prompt -- but that is not a reason to stop looking: prefill() fed
    // the text before an image while the CPU encoded it (#180), leaving seq_
    // shorter than a saved conversation the prompt continues (#339).
    const bool extends = !seq_.empty() && common == seq_.size() && common < prompt.size();
    const int64_t free_reach = extends ? (int64_t) common : 0;

    Checkpoint * best = nullptr;
    for (Checkpoint & c : checkpoints_) {
        if (c.tokens.size() <= common && c.tokens.size() < prompt.size() && valid(c) &&
            (best == nullptr || c.tokens.size() > best->tokens.size())) {
            best = &c;
        }
    }
    // a point of a saved conversation (#179) the prompt continues, when it
    // reaches further than the checkpoints -- or further than what the caches
    // already hold (#339)
    Snapshot * snap = nullptr;
    size_t at = 0;
    int64_t reach = best != nullptr ? (int64_t) best->tokens.size() : 0;
    if (free_reach > reach) {
        reach = free_reach;
    }
    for (Snapshot & s : snapshots_) {
        for (size_t q = 0; q < s.points.size(); ++q) {
            const int64_t p = s.points[q];
            if (p > reach && p < (int64_t) prompt.size() &&
                prefix_equal(s.tokens, s.images, prompt, images, (size_t) p)) {
                snap = &s;
                at = q;
                reach = p;
            }
        }
    }
    // #437: no in-RAM conversation matches; a file may. The lookup uses the
    // same prefix rule as the in-RAM store (the entry carries the tokens), so a
    // request that matches an inner checkpoint restores that point.
    if (snap == nullptr && disk_.enabled()) {
        const double t0 = omph::runtime::now_ms();
        const auto fits = [&](const DiskCache::Entry & e, const int64_t p) {
            return p > reach && p < (int64_t) prompt.size() &&
                   prefix_equal(e.tokens, e.images, prompt, images, (size_t) p);
        };
        if (const DiskCache::Entry * e = disk_.match(fits)) {
            std::vector<uint8_t> blob;
            if (disk_.load(*e, blob) && !blob.empty() &&
                blob.size() <= (size_t) config_.kv_ram_mib << 20) {
                void * host = snap_host(blob.size());
                if (host != nullptr) {
                    std::memcpy(host, blob.data(), blob.size());
                    Snapshot s;
                    s.tokens = e->tokens;
                    s.images = e->images;
                    s.host = host;
                    s.bytes = blob.size();
                    s.kv = (size_t) e->kv_bytes;
                    s.points = e->points;
                    s.used = ++clock_;
                    snapshots_.push_back(std::move(s));
                    snapshot_total_ += blob.size();
                    Snapshot & fresh = snapshots_.back();
                    for (size_t q = 0; q < fresh.points.size(); ++q) {
                        const int64_t p = fresh.points[q];
                        if (p > reach && p < (int64_t) prompt.size() &&
                            prefix_equal(fresh.tokens, fresh.images, prompt, images, (size_t) p)) {
                            snap = &fresh;
                            at = q;
                            reach = p;
                        }
                    }
                    res.disk_ms += omph::runtime::now_ms() - t0;
                    res.restored_disk = snap != nullptr;
                } else {
                    (void) hipGetLastError();
                }
            }
        }
    }
    if (snap != nullptr) {
        const double t0 = omph::runtime::now_ms();
        const int64_t n = (int64_t) snap->tokens.size();
        if (!runner_->kv_prefix_restore(snap->host, n, reach) ||
            !runner_->checkpoint_restore(static_cast<const uint8_t *>(snap->host) + snap->kv +
                                         at * runner_->checkpoint_bytes())) {
            seq_.clear();  // the KV may be half overwritten: start over
            seq_images_.clear();
            return runner_->reset_sequence() ? 0 : -1;
        }
        res.checkpoint_ms += omph::runtime::now_ms() - t0;
        res.restored = true;
        snap->used = ++clock_;
        seq_.assign(snap->tokens.begin(), snap->tokens.begin() + reach);
        // the whole table: entries past reach are unreferenced (#363)
        seq_images_ = snap->images;
        return reach;
    }
    if (extends) {
        return free_reach;  // already in the caches, no restore and no reset
    }
    if (best != nullptr) {
        const double t0 = omph::runtime::now_ms();
        if (runner_->checkpoint_restore(best->host)) {
            res.checkpoint_ms += omph::runtime::now_ms() - t0;
            res.restored = true;
            best->used = ++clock_;
            runner_->mtp_rewind((int64_t) best->tokens.size());
            seq_.resize(best->tokens.size());
            seq_images_ = best->images;
            return (int64_t) seq_.size();
        }
    }
    seq_.clear();
    seq_images_.clear();
    return runner_->reset_sequence() ? 0 : -1;
}

// The prompt with each <|image_pad|> replaced by its image's rows, and the
// positions: text advances by 1, an image starting at p0 gives its row i
// (t, h, w) = (p0, p0 + i / nx, p0 + i % nx) and advances by max(nx, ny), as
// llama.cpp's mtmd does for M-RoPE models.
bool Generator::expand(const std::vector<int32_t> & prompt, const GenerateRequest & req, Expanded & out) const {
    const int64_t ne = runner_->hparams().n_embd;
    const bool mrope = !req.images.empty();
    size_t next = 0;
    int64_t r = 0;
    for (const int32_t t : prompt) {
        if (t < 0 || t >= tokenizer_->size()) return false;
        if (t != image_pad_ || image_pad_ < 0) {
            out.tokens.push_back(t);
            out.image_of.push_back(nullptr);
            out.image_row.push_back(0);
            if (mrope) out.mpos.insert(out.mpos.end(), {(int32_t) r, (int32_t) r, (int32_t) r});
            ++r;
            continue;
        }
        if (next >= req.images.size()) return false;  // a placeholder without an image
        const Image * im = req.images[next++].get();
        if (im == nullptr || im->nx <= 0 || im->ny <= 0 || (int64_t) im->embd.size() != im->n_tokens() * ne) {
            return false;
        }
        const int32_t id = -1 - (int32_t) out.images.size();  // this occurrence's index (#363)
        out.images.push_back(im->digest);
        out.image_start.push_back((int64_t) out.tokens.size());
        for (int64_t i = 0; i < im->n_tokens(); ++i) {
            out.tokens.push_back(id);
            out.image_of.push_back(im);
            out.image_row.push_back(i);
            int32_t h = (int32_t) (r + i / im->nx), w = (int32_t) (r + i % im->nx);
            if (env_.test_mrope == 1) std::swap(h, w);           // validation ablations
            if (env_.test_mrope == 2) h = w = (int32_t) (r + i);
            out.mpos.insert(out.mpos.end(), {env_.test_mrope == 2 ? h : (int32_t) r, h, w});
        }
        r += env_.test_mrope == 2 ? im->n_tokens() : std::max(im->nx, im->ny);
    }
    out.rope_end = r;
    return next == req.images.size();
}

bool Generator::prefill(const std::vector<int32_t> & prefix) {
    static const std::vector<std::string> kNoImages;
    if (prefix.empty() || prefix_equal(prefix, kNoImages, seq_, seq_images_, prefix.size())) return true;
    GenerateRequest req;
    req.max_tokens = 0;
    return generate(prefix, req, nullptr).stop != GenerateResult::Stop::Error;
}

// A mid-request throw -- a lazy device allocation, a kernel wrapper's
// runtime_error, the caller's on_token, bad_alloc -- must not leave seq_
// naming chunks the caches no longer match (feed absorbed some, the state
// advanced), nor a verification armed with a verify_argmax_ that points at a
// dead vector: reset everything so the next request starts cold instead of
// answering from a state that never was (#337).
GenerateResult Generator::generate(const std::vector<int32_t> & prompt, const GenerateRequest & req,
                                   const std::function<bool(int32_t)> & on_token) {
    try {
        return generate_inner(prompt, req, on_token);
    } catch (...) {
        seq_.clear();
        seq_images_.clear();
        drop_checkpoints(true);
        runner_->abort_verification();
        (void) runner_->reset_sequence();  // the conv tails / delta-net / conv_flip_
        throw;
    }
}

GenerateResult Generator::generate_inner(const std::vector<int32_t> & prompt_ids, const GenerateRequest & req,
                                         const std::function<bool(int32_t)> & on_token) {
    GenerateResult res;
    // running() is valid only while this call runs: reset it before the
    // GenerateResult copy goes out of scope, so a late reader cannot dangle.
    struct RunningGuard {
        const GenerateResult ** slot;
        ~RunningGuard() { *slot = nullptr; }
    } running_guard{&running_};
    running_ = &res;
    Expanded ex;
    if (prompt_ids.empty() || !expand(prompt_ids, req, ex)) {
        res.stop = GenerateResult::Stop::Error;
        return res;
    }
    const std::vector<int32_t> & prompt = ex.tokens;
    res.prompt_tokens = (int64_t) prompt.size();
    if ((int64_t) prompt.size() >= config_.context) {
        res.stop = GenerateResult::Stop::ContextFull;
        return res;
    }
    rng_.seed(req.sampling.seed);
    runner_->draft_reset();  // a request's drafter starts over: the same seed, the same text (#340)
    const double t0 = omph::runtime::now_ms();
    save_snapshot(prompt, ex.images, res);
    const int64_t from = resume(prompt, ex.images, res);
    runner_->mtp_prompt((int64_t) prompt.size());
    runner_->dflash_prompt((int64_t) prompt.size());  // #449: only the rows the ring can hold
    if (from < 0) {
        drop_checkpoints(true);
        res.stop = GenerateResult::Stop::Error;
        return res;
    }
    res.cached_tokens = from;
    std::vector<float> logits;
    runner_->set_rope_delta(0);  // text-only prompts; with images every chunk has its positions
    if (!feed(ex, req, from, logits, checkpoint_positions(prompt, from), res)) {
        seq_.clear();
        seq_images_.clear();
        drop_checkpoints(true);
        res.stop = GenerateResult::Stop::Error;
        return res;
    }
    seq_ = prompt;
    seq_images_ = ex.images;
    drop_checkpoints(false);
    // generated tokens: RoPE position = cache position + delta (0 without images)
    runner_->set_rope_delta(ex.rope_end - (int64_t) prompt.size());
    if (req.prefill_logits != nullptr) *req.prefill_logits = logits;
    const double t1 = omph::runtime::now_ms();
    res.prefill_ms = t1 - t0;

    const bool forcing = req.force != nullptr && !req.force->empty();
    const bool greedy = req.sampling.temperature <= 0.0f && !forcing;
    // the penalties are host-side (apply_penalties), so a penalized greedy step
    // takes the argmax on the host; the verifications' device argmax cannot see
    // them, so that step gives up the speculative drafts (#298). The sampled
    // path keeps speculating: each row's window carries the drafts accepted so
    // far, and the acceptance test still keeps plain sampling's distribution.
    const bool dev_argmax = greedy && !req.sampling.penalizes();
    const bool speculate = !(greedy && req.sampling.penalizes());
    // Sampled MTP drafts (#394): the drafter samples its token from its own
    // distribution q (the request's sampling settings over the draft
    // vocabulary prefix) and the target verifies with min(1, p/q), the
    // residual from norm(max(0, p - q)). OMPH_SPEC_POINTMASS=1 keeps the
    // pre-#394 point-mass rule for the A/B.
    const bool sampled_mtp = !greedy && !env_.spec_pointmass;
    // Constrained JSON: `json` is the state after every token chosen so far, so
    // it is what the next row's token is checked against. Drafts never move it
    // unless they are accepted, and nothing accepted is taken back.
    std::unique_ptr<omph::text::JsonConstraint> json;
    if (req.json != nullptr && !forcing) {
        if (token_bytes_ == nullptr) {
            token_bytes_ = std::make_unique<omph::text::TokenBytes>(*tokenizer_, eog_);
        }
        json = std::make_unique<omph::text::JsonConstraint>(*req.json, *token_bytes_, req.json_after_think);
    }
    std::vector<float> json_row;
    // The greedy token of row `t`: the device's argmax when it is legal (it is
    // then the best legal token too), else the best legal one of the row, which
    // only then comes to the host. -1: none, or the copy failed.
    const auto greedy_pick = [&](const int32_t argmax, const int64_t t) {
        if (json == nullptr || json->allowed(argmax)) return argmax;
        if (!runner_->greedy_row(t, json_row)) return -1;
        return argmax_allowed(json_row.data(), (int64_t) json_row.size(), *json);
    };
    int32_t next = forcing ? (*req.force)[0] : sample_row(logits, req.sampling, seq_, rng_, json.get());
    if (forcing && req.forced_logits != nullptr) {
        req.forced_logits->insert(req.forced_logits->end(), logits.begin(), logits.end());
    }
    // a token decided: report it, and say whether to go on. `at` is the
    // position the token will occupy: an accepted draft is emitted before it is
    // committed, so seq_.size() is not it (#340).
    // `last`: the token completes the constrained JSON.
    const auto emit = [&](const int32_t t, const int64_t at, const bool last) {
        res.tokens.push_back(t);
        // The elapsed decode so far, before the callback: a live `timings`
        // chunk (#388) needs predicted_ms / predicted_per_second, and both
        // were zero until the end of the run (they are set below too).
        res.decode_ms = omph::runtime::now_ms() - t1;
        const bool cont = on_token ? on_token(t) : true;
        if (last || is_eog(t)) {
            res.stop = GenerateResult::Stop::EndOfGeneration;
            return false;
        }
        if (std::find(req.stop.begin(), req.stop.end(), t) != req.stop.end()) {
            res.stop = GenerateResult::Stop::StopToken;
            return false;
        }
        if (!cont) {
            res.stop = GenerateResult::Stop::Callback;
            return false;
        }
        if ((int64_t) res.tokens.size() >= req.max_tokens) {
            res.stop = GenerateResult::Stop::Length;
            return false;
        }
        if (at + 1 >= config_.context) {
            res.stop = GenerateResult::Stop::ContextFull;
            return false;
        }
        return true;
    };
    if (req.max_tokens <= 0) {
        res.stop = GenerateResult::Stop::Length;
        return res;
    }
    // A decided token enters the constraint and is reported. A token it refuses
    // (a row with no legal token: not finite) ends the run with an error.
    const auto decide = [&](const int32_t t) {
        if (json != nullptr && !json->accept(t)) {
            res.stop = GenerateResult::Stop::Error;
            return false;
        }
        return emit(t, (int64_t) seq_.size(), json != nullptr && json->complete());
    };
    bool go = decide(next);
    if (req.speculative && (config_.mtp || runner_->dflash_on()) && !forcing && speculate) {
        // Speculative decoding (#122, #124): draft k tokens with the MTP block (or DFlash2, #245),
        // verify [next, drafts] in one forward, keep the drafts the model
        // agrees with plus its own next token. Greedy: the same tokens as
        // plain greedy. Sampled (#197): speculative sampling (Leviathan et al.,
        // Chen et al.; PLAN.md §12): the drafts are the MTP block's argmax, a
        // point mass, so draft x is kept with probability p(x) under the
        // row's sampling distribution, and the first rejected position draws
        // from p without x; with every draft kept, the last row draws from p.
        // The tokens follow plain sampling's distribution exactly (not its
        // random stream for a seed). The verification rows are the decode
        // step's logits bit for bit (#161).
        const int64_t nv = runner_->hparams().n_vocab;
        std::vector<float> rows;
        Dist dist;
        // One penalty window per step (#315): the rows of a verification differ
        // by one token at each end, so it is extended, not rebuilt, per row.
        PenaltyWindow pen;
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        // n-gram drafts (#199): when the text so far repeats, the tokens that
        // followed it last time (up to 15) replace the model's drafts
        NgramIndex ngram;
        std::vector<int32_t> hist(seq_);
        while (go) {
            const int64_t pos = (int64_t) seq_.size();
            // Drafting past the token budget only verifies tokens nobody will
            // read (#340): at most what the cap still allows, minus one for the
            // step's own `after`.
            const int64_t budget = std::max<int64_t>(0, req.max_tokens - (int64_t) res.tokens.size() - 1);
            const int64_t k = std::min<int64_t>(config_.draft_k,
                                                std::min(budget, config_.context - pos - 1));
            std::vector<int32_t> batch{next};
            std::vector<int32_t> drafts;
            std::vector<Dist> draft_q;  // sampled MTP proposals' q, per draft (#394)
            const int64_t kn = std::min<int64_t>(std::min(runner_->spec_max() - 1, budget),
                                                 config_.context - pos - 1);
            if (env_.ngram && kn > 0) {
                hist.push_back(next);
                ngram.propose(hist, kn, drafts);
                hist.pop_back();
                if ((int64_t) drafts.size() < std::max(1, env_.ngram_min)) {
                    drafts.clear();
                } else {
                    runner_->dflash_no_draft();
                    ++res.ngram_steps;
                }
            }
            if (drafts.empty() && k > 0) {
                bool ok = false;
                if (runner_->dflash_on()) {
                    // DFlash2 drafts are a greedy path (measured: rejection
                    // sampling does not help it, upstream and here, #245/#394)
                    ok = runner_->dflash_draft(next, pos, k, drafts);
                } else if (sampled_mtp) {
                    // The MTP head's distribution over the draft vocabulary's
                    // prefix is q; the chain continues on the drawn token, so
                    // each row is the proposal distribution of its draft, and
                    // q is kept for the verification's acceptance ratio.
                    std::vector<float> dlogits;
                    std::function<int32_t(float *, int64_t)> pick = [&](float * row, const int64_t nq) {
                        PenaltyWindow no_pen;  // q is the head's own distribution
                        Dist q;
                        distribution(row, nq, req.sampling, no_pen, q);
                        const int32_t x = draw(q, -1, rng_);
                        draft_q.push_back(std::move(q));
                        return x;
                    };
                    ok = runner_->mtp_draft(next, pos, k, drafts, &dlogits, &pick, /*prefix_logits=*/true);
                } else {
                    ok = runner_->mtp_draft(next, pos, k, drafts);
                }
                if (!ok) {
                    res.stop = GenerateResult::Stop::Error;
                    break;
                }
            }
            res.drafted += (int64_t) drafts.size();
            batch.insert(batch.end(), drafts.begin(), drafts.end());
            std::vector<int32_t> am;
            if (!runner_->verify(batch, pos, am, greedy ? nullptr : &rows)) {
                res.stop = GenerateResult::Stop::Error;
                break;
            }
            int64_t a = 0;
            int32_t after = -1;  // the token after the kept drafts
            if (greedy) {
                after = greedy_pick(am[0], 0);
                while (a + 1 < (int64_t) batch.size() && batch[(size_t) a + 1] == after) {
                    ++a;
                    if (json != nullptr && json->accept(after) && json->complete()) break;
                    after = greedy_pick(am[(size_t) a], a);
                }
            } else {
                if (req.sampling.penalizes()) {
                    pen.reset(seq_, req.sampling.penalty_last_n);
                }
                while (after < 0) {
                    // the drafts accepted so far in this step are the freshest
                    // tokens of the penalty window (#298): the row drops the
                    // oldest token of the sequence's part and takes batch[a]
                    if (req.sampling.penalizes()) {
                        pen.next(seq_, batch[(size_t) a]);
                    }
                    distribution(rows.data() + a * nv, nv, req.sampling, pen, dist, json.get());
                    if (a + 1 == (int64_t) batch.size()) {
                        after = draw(dist, -1, rng_);
                        break;
                    }
                    const int32_t x = batch[(size_t) a + 1];
                    const double px = prob_of(dist, x);  // 0 for a draft the constraint refuses
                    const int64_t kept = a;
                    if (!draft_q.empty()) {
                        // speculative sampling (#394): keep with min(1, p/q),
                        // reject into norm(max(0, p - q))
                        const Dist & q = draft_q[(size_t) a];
                        const double qx = prob_of(q, x);
                        const double keep = qx > 0.0 ? std::min(1.0, px / qx) : 1.0;
                        if (unit(rng_) < keep) {
                            ++a;
                        } else {
                            after = draw_residual(dist, q, x, rng_);
                        }
                    } else if (unit(rng_) < px) {
                        ++a;  // point mass: the draft is an argmax, so q(x) = 1
                    } else {
                        after = draw(dist, x, rng_);
                    }
                    if (json != nullptr && a > kept && json->accept(x) && json->complete()) {
                        break;  // the draft closed the JSON: nothing comes after it
                    }
                }
            }
            res.accepted += a;
            // The accepted drafts in order; when one ends the generation, the
            // caches keep the tokens before it, as the plain path never feeds
            // its last token (else an end-of-generation and what the model
            // drafted after it would sit in the cached sequence, #160).
            int64_t keep = a + 1;
            for (int64_t j = 1; j <= a; ++j) {
                if (!emit(batch[(size_t) j], pos + j, j == a && json != nullptr && json->complete())) {
                    keep = j;
                    go = false;
                    break;
                }
            }
            // `a` drafts were verified accepted, even when the run stops before
            // committing them all: the drafter's keep rates must see that (#340)
            if (!runner_->commit(keep, a)) {
                res.stop = GenerateResult::Stop::Error;
                break;
            }
            seq_.insert(seq_.end(), batch.begin(), batch.begin() + keep);
            hist.insert(hist.end(), batch.begin(), batch.begin() + keep);
            if (go) {
                next = after;
                go = decide(next);
            }
        }
    } else {
        std::vector<float> step;
        while (go) {
            const std::vector<int32_t> one{next};
            int32_t on_device = -1;
            if (!runner_->forward(one, step, std::string(), (int64_t) seq_.size(), true,
                                  dev_argmax ? &on_device : nullptr)) {
                res.stop = GenerateResult::Stop::Error;
                break;
            }
            seq_.push_back(next);
            if (forcing) {
                if (req.forced_logits != nullptr) {
                    req.forced_logits->insert(req.forced_logits->end(), step.begin(), step.end());
                }
                if (res.tokens.size() >= req.force->size()) break;
                next = (*req.force)[res.tokens.size()];
            } else {
                next = on_device >= 0 ? greedy_pick(on_device, 0)
                                      : sample_row(step, req.sampling, seq_, rng_, json.get());
            }
            go = decide(next);
        }
    }
    if (res.stop == GenerateResult::Stop::Error) {
        seq_.clear();  // the caches are in an unknown state: start over next time
        seq_images_.clear();
        drop_checkpoints(true);
    }
    res.decode_ms = omph::runtime::now_ms() - t1;
    return res;
}

} // namespace omph::model
