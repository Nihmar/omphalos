#include "format/gguf.hh"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>

namespace omph::gguf {
namespace {

constexpr uint32_t kMagic = 0x46554747u;      // "GGUF" little-endian
constexpr uint32_t kOmphMagic = 0x48504D4Fu;  // "OMPH" little-endian
// The cursor reads the file's little-endian fields with plain loads.
static_assert(std::endian::native == std::endian::little, "little-endian host required");

[[noreturn]] void fail(const std::string & msg) {
    throw std::runtime_error("gguf: " + msg);
}

struct Cursor {
    const uint8_t * p;
    const uint8_t * end;

    void need(size_t n) const {
        if ((size_t) (end - p) < n) {
            fail("truncated file");
        }
    }
    uint8_t u8() {
        need(1);
        return *p++;
    }
    uint16_t u16() {
        need(2);
        uint16_t v;
        std::memcpy(&v, p, 2);
        p += 2;
        return v;
    }
    uint32_t u32() {
        need(4);
        uint32_t v;
        std::memcpy(&v, p, 4);
        p += 4;
        return v;
    }
    uint64_t u64() {
        need(8);
        uint64_t v;
        std::memcpy(&v, p, 8);
        p += 8;
        return v;
    }
    std::string str() {
        const uint64_t n = u64();
        need((size_t) n);
        std::string s(reinterpret_cast<const char *>(p), (size_t) n);
        p += n;
        return s;
    }
};

Value read_value(Cursor & c, ValueType t) {
    Value v;
    v.type = t;
    switch (t) {
        case ValueType::UINT8: v.u = c.u8(); break;
        case ValueType::INT8: v.i = (int8_t) c.u8(); break;
        case ValueType::UINT16: v.u = c.u16(); break;
        case ValueType::INT16: v.i = (int16_t) c.u16(); break;
        case ValueType::UINT32: v.u = c.u32(); break;
        case ValueType::INT32: v.i = (int32_t) c.u32(); break;
        case ValueType::FLOAT32: {
            const uint32_t bits = c.u32();
            float f;
            std::memcpy(&f, &bits, 4);
            v.f = f;
            break;
        }
        case ValueType::BOOL: v.u = c.u8() != 0; break;
        case ValueType::STRING: v.s = c.str(); break;
        case ValueType::UINT64: v.u = c.u64(); break;
        case ValueType::INT64: v.i = (int64_t) c.u64(); break;
        case ValueType::FLOAT64: {
            const uint64_t bits = c.u64();
            double d;
            std::memcpy(&d, &bits, 8);
            v.f = d;
            break;
        }
        case ValueType::ARRAY: {
            const ValueType elem_type = (ValueType) c.u32();
            const uint64_t n = c.u64();
            if (elem_type == ValueType::ARRAY) {
                fail("nested arrays are not supported");
            }
            v.array_len = n;
            v.elem_type = elem_type;
            v.array_offset = (uint64_t) (uintptr_t) c.p;  // made relative by the caller
            constexpr uint64_t kKeep = 256;  // keep big arrays cheap
            for (uint64_t k = 0; k < n; ++k) {
                Value elem = read_value(c, elem_type);
                if (k < kKeep) {
                    v.array.push_back(std::move(elem));
                }
            }
            v.truncated = n > kKeep;
            break;
        }
        default:
            // An unknown type has an unknown size: parsing on would desync.
            fail("unknown value type " + std::to_string((uint32_t) t));
    }
    return v;
}

constexpr TypeInfo kTypes[] = {
    {0, 1, 4, "F32"},      {1, 1, 2, "F16"},        {2, 32, 18, "Q4_0"},    {3, 32, 20, "Q4_1"},
    {6, 32, 22, "Q5_0"},   {7, 32, 24, "Q5_1"},     {8, 32, 34, "Q8_0"},    {9, 32, 36, "Q8_1"},
    {10, 256, 84, "Q2_K"}, {11, 256, 110, "Q3_K"},  {12, 256, 144, "Q4_K"}, {13, 256, 176, "Q5_K"},
    {14, 256, 210, "Q6_K"}, {15, 256, 292, "Q8_K"},
    {16, 256, 66, "IQ2_XXS"}, {17, 256, 74, "IQ2_XS"}, {18, 256, 98, "IQ3_XXS"},
    {19, 256, 50, "IQ1_S"}, {20, 32, 18, "IQ4_NL"},   {21, 256, 110, "IQ3_S"},
    {22, 256, 82, "IQ2_S"}, {23, 256, 136, "IQ4_XS"},
    {24, 1, 1, "I8"},      {25, 1, 2, "I16"},        {26, 1, 4, "I32"},      {27, 1, 8, "I64"},
    {28, 1, 8, "F64"},     {29, 256, 56, "IQ1_M"},   {30, 1, 2, "BF16"},
    {34, 256, 54, "TQ1_0"}, {35, 256, 66, "TQ2_0"},
};

} // namespace

bool Value::as_u64(uint64_t & out) const {
    if (type == ValueType::UINT8 || type == ValueType::UINT16 || type == ValueType::UINT32 ||
        type == ValueType::UINT64 || type == ValueType::BOOL) {
        out = u;
        return true;
    }
    if (type == ValueType::INT8 || type == ValueType::INT16 || type == ValueType::INT32 ||
        type == ValueType::INT64) {
        out = (uint64_t) i;
        return true;
    }
    return false;
}

bool Value::as_str(std::string_view & out) const {
    if (type != ValueType::STRING) {
        return false;
    }
    out = s;
    return true;
}

const TypeInfo * type_info(uint32_t type) {
    for (const TypeInfo & t : kTypes) {
        if (t.type == type) {
            return &t;
        }
    }
    return nullptr;
}

uint64_t type_nbytes(uint32_t type, const std::vector<uint64_t> & ne) {
    const TypeInfo * info = type_info(type);
    if (info == nullptr || ne.empty() || ne[0] % info->block != 0) {
        return 0;
    }
    const uint64_t rows = ne[0] / info->block;
    if (info->bytes != 0 && rows > UINT64_MAX / info->bytes) {
        return 0;  // would wrap: the file's bounds check must not be bypassed (#346)
    }
    uint64_t n = rows * info->bytes;
    for (size_t d = 1; d < ne.size(); ++d) {
        if (ne[d] != 0 && n > UINT64_MAX / ne[d]) {
            return 0;  // the product would wrap (e.g. ne = {256, 2^60 + 1}) (#346)
        }
        n *= ne[d];
    }
    return n;
}

void File::will_need(const TensorInfo & t, const uint64_t from, const size_t n) const {
    if (t.shard < shards_.size() && shards_[t.shard].fd >= 0) {
        (void) ::posix_fadvise(shards_[t.shard].fd, (off_t) (shards_[t.shard].data_offset + t.offset + from),
                               (off_t) n, POSIX_FADV_WILLNEED);
    }
}

void File::advise_random(const TensorInfo & t) const {
    if (t.shard >= shards_.size() || shards_[t.shard].fd < 0) {
        return;
    }
    const Shard & s = shards_[t.shard];
    (void) ::posix_fadvise(s.fd, (off_t) (s.data_offset + t.offset), (off_t) t.stored,
                           POSIX_FADV_RANDOM);
}

void File::release_data() const {
    const size_t page = (size_t) ::sysconf(_SC_PAGESIZE);
    for (const Shard & s : shards_) {
        const size_t from = ((size_t) s.data_offset + page - 1) / page * page;
        if (from < s.size) {
            (void) ::madvise(const_cast<uint8_t *>(s.base) + from, s.size - from, MADV_DONTNEED);
        }
        // The weight reads already drop their own pages (read_data's `drop`,
        // #573): a whole-file DONTNEED here would also evict the per-layer
        // embedding table, whose rows are read on demand during prefill.
    }
}

namespace {

// Skips a metadata value of a split shard by its encoded length; the values
// themselves were read from shard 0 already.
void skip_value(Cursor & c, const ValueType t) {
    switch (t) {
        case ValueType::UINT8:
        case ValueType::INT8:
        case ValueType::BOOL: (void) c.u8(); break;
        case ValueType::UINT16:
        case ValueType::INT16: (void) c.u16(); break;
        case ValueType::UINT32:
        case ValueType::INT32:
        case ValueType::FLOAT32: (void) c.u32(); break;
        case ValueType::UINT64:
        case ValueType::INT64:
        case ValueType::FLOAT64: (void) c.u64(); break;
        case ValueType::STRING: {
            const uint64_t n = c.u64();
            c.need((size_t) n);
            c.p += n;
            break;
        }
        case ValueType::ARRAY: {
            const ValueType elem = (ValueType) c.u32();
            const uint64_t n = c.u64();
            for (uint64_t k = 0; k < n; ++k) {
                skip_value(c, elem);
            }
            break;
        }
        default: fail("unknown value type " + std::to_string((uint32_t) t));
    }
}

} // namespace

// The shard paths of a split GGUF: the caller's file name carries the
// "-NNNNN-of-MMMMM" suffix gguf-split writes (#573).
std::vector<std::string> File::split_paths(const std::string & path, const uint64_t count) {
    const size_t slash = path.find_last_of('/');
    const size_t name = slash == std::string::npos ? 0 : slash + 1;
    const size_t dash = path.find("-of-", name);
    if (dash == std::string::npos) {
        fail("split GGUF has no -of- suffix in its name: " + path);
    }
    // the number before "-of-" and its zero padding
    size_t first = dash;
    while (first > name && std::isdigit((unsigned char) path[first - 1])) {
        --first;
    }
    const size_t width = dash - first;
    if (width == 0) {
        fail("split GGUF has no shard number: " + path);
    }
    const size_t tail_begin = dash + 4;
    size_t tail_end = tail_begin;
    while (tail_end < path.size() && std::isdigit((unsigned char) path[tail_end])) {
        ++tail_end;
    }
    const std::string tail = path.substr(tail_end);
    std::vector<std::string> out;
    out.reserve((size_t) count);
    for (uint64_t i = 0; i < count; ++i) {
        char num[32];
        std::snprintf(num, sizeof num, "%0*llu", (int) width, (unsigned long long) (i + 1));
        out.push_back(path.substr(0, first) + num + "-of-" +
                      path.substr(tail_begin, tail_end - tail_begin) + tail);
    }
    return out;
}

void File::add_shard(const std::string & path, const bool primary) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fail("cannot open " + path);
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        fail("fstat failed for " + path);
    }
    const size_t size = (size_t) st.st_size;
    void * map = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        ::close(fd);
        fail("mmap failed for " + path);
    }
    const auto * base = static_cast<const uint8_t *>(map);
    Shard shard;
    shard.base = base;
    shard.size = size;
    shard.fd = fd;
    // `int_array` and the .omph checks below read through base_ and size_
    if (primary) {
        base_ = base;
        size_ = size;
        fd_ = fd;
    }
    // The destructor does not run when the constructor throws: unmap here.
    try {
        Cursor c{base, base + size};
        const uint32_t magic = c.u32();
        if (magic != kMagic && magic != kOmphMagic) {
            fail("bad magic (not a GGUF or .omph file)");
        }
        const bool omph = magic == kOmphMagic;
        const uint32_t version = c.u32();
        if (version != 3) {
            fail("unsupported GGUF version " + std::to_string(version));
        }
        if (primary) {
            omph_ = omph;
            version_ = version;
        } else if (omph) {
            fail("split .omph files are not supported");
        }
        const uint64_t tensor_count = c.u64();
        const uint64_t kv_count = c.u64();

        const uint64_t kv_begin = (uint64_t) (c.p - base);
        if (primary) {
            kv_begin_ = kv_begin;
            kv_.reserve(std::min<uint64_t>(kv_count, 4096));
        }
        for (uint64_t i = 0; i < kv_count; ++i) {
            std::string key = c.str();
            const ValueType t = (ValueType) c.u32();
            if (primary) {
                kv_index_.emplace(key, kv_.size());
                Value v = read_value(c, t);
                if (v.type == ValueType::ARRAY) {
                    v.array_offset -= (uint64_t) (uintptr_t) base;
                }
                kv_.emplace_back(std::move(key), std::move(v));
            } else {
                skip_value(c, t);
            }
        }
        if (primary) {
            kv_end_ = (uint64_t) (c.p - base);
        }

        tensors_.reserve(tensors_.size() + std::min<uint64_t>(tensor_count, 4096));
        for (uint64_t i = 0; i < tensor_count; ++i) {
            TensorInfo ti;
            ti.name = c.str();
            const uint32_t n_dims = c.u32();
            if (n_dims == 0 || n_dims > 4) {
                fail("bad dimension count for tensor " + ti.name);
            }
            ti.ne.resize(n_dims);
            for (uint32_t d = 0; d < n_dims; ++d) {
                ti.ne[d] = c.u64();
            }
            ti.type = c.u32();
            ti.offset = c.u64();
            ti.nbytes = type_nbytes(ti.type, ti.ne);
            ti.stored = ti.nbytes;
            ti.shard = (uint32_t) shards_.size();
            tensor_index_.emplace(ti.name, tensors_.size());
            tensors_.push_back(std::move(ti));
        }

        if (primary && omph_) {
            // every tensor's layout and stored size, in table order
            uint64_t fv = 0;
            const Value * ver = find("omph.format_version");
            if (ver == nullptr || !ver->as_u64(fv) || fv != kOmphFormatVersion) {
                fail("unsupported .omph format version (reconvert the model with omph-convert)");
            }
            const std::vector<int64_t> layouts = int_array("omph.tensor_layouts");
            const std::vector<int64_t> stored = int_array("omph.tensor_bytes");
            if (layouts.size() != tensors_.size() || stored.size() != tensors_.size()) {
                fail("omph.tensor_layouts / omph.tensor_bytes do not match the tensor table");
            }
            for (size_t i = 0; i < tensors_.size(); ++i) {
                tensors_[i].layout = (uint32_t) layouts[i];
                tensors_[i].stored = (uint64_t) stored[i];
                // A tensor the engine reads as raw GGUF bytes must occupy
                // exactly them: runner.cc copies nbytes of the token embedding
                // while the upload uses stored, so a smaller stored would read
                // past the tensor (#346).
                if (tensors_[i].layout == kLayoutGguf && tensors_[i].stored != tensors_[i].nbytes) {
                    fail("tensor " + tensors_[i].name + ": GGUF layout with a mismatched stored size");
                }
            }
        }
        uint64_t alignment = 32;  // ggml default
        if (const Value * a = find("general.alignment")) {
            uint64_t v = 0;
            if (a->as_u64(v) && v > 0) {
                alignment = v;
            }
        }
        const uint64_t offset = (uint64_t) (c.p - base);
        shard.data_offset = (offset + alignment - 1) / alignment * alignment;
        if (shard.data_offset > size) {
            fail("data section starts beyond the end of the file");
        }
        // Every tensor must have a known type and lie inside its shard: a
        // truncated file would otherwise fault at upload instead of failing here.
        const uint64_t data_bytes = size - shard.data_offset;
        for (size_t i = 0; i < tensors_.size(); ++i) {
            const TensorInfo & t = tensors_[i];
            if (t.shard != shards_.size()) {
                continue;  // an earlier shard's tensor
            }
            if (type_info(t.type) == nullptr) {
                fail("unknown type " + std::to_string(t.type) + " for tensor " + t.name);
            }
            if (t.nbytes == 0) {
                fail("row size is not a whole number of blocks for tensor " + t.name);
            }
            if (t.offset > data_bytes || t.stored > data_bytes - t.offset) {
                fail("data of tensor " + t.name + " extends beyond the end of the file");
            }
        }
        shards_.push_back(shard);
        if (primary) {
            data_offset_ = shard.data_offset;
        }
    } catch (...) {
        ::munmap(map, size);
        ::close(fd);
        if (primary) {
            base_ = nullptr;
            size_ = 0;
            fd_ = -1;
        }
        throw;
    }
}

File::File(const std::string & path) {
    add_shard(path, true);
    // A split GGUF names its own shard; open the rest (#573). The metadata of
    // shard 0 is the model's, the tensors are spread over all of them.
    if (!omph_) {
        uint64_t count = 1;
        uint64_t no = 0;
        if (const Value * v = find("split.count")) {
            (void) v->as_u64(count);
        }
        if (const Value * v = find("split.no")) {
            (void) v->as_u64(no);
        }
        if (count > 1) {
            if (no >= count) {
                fail("split.no is outside split.count");
            }
            const std::vector<std::string> paths = split_paths(path, count);
            for (uint64_t i = 0; i < count; ++i) {
                if (i != no) {
                    add_shard(paths[(size_t) i], false);
                }
            }
        }
    }
}

File::~File() {
    for (const Shard & s : shards_) {
        if (s.base != nullptr) {
            ::munmap(const_cast<uint8_t *>(s.base), s.size);
        }
        if (s.fd >= 0) {
            ::close(s.fd);
        }
    }
}

const uint8_t * File::tensor_data(const TensorInfo & t) const {
    if (t.shard >= shards_.size()) {
        fail("tensor " + t.name + " names an unknown shard");
    }
    const Shard & s = shards_[t.shard];
    return s.base + s.data_offset + t.offset;
}

void File::read_data(const TensorInfo & t, const uint64_t from, void * dst, size_t n,
                     const bool drop) const {
    if (t.shard >= shards_.size()) {
        fail("tensor " + t.name + " names an unknown shard");
    }
    const Shard & s = shards_[t.shard];
    auto * d = static_cast<uint8_t *>(dst);
    uint64_t at = s.data_offset + t.offset + from;
    if (at + n > s.size) {
        fail("read past the end of the file: " + t.name);
    }
    const uint64_t start = at;
    const size_t total = n;
    while (n > 0) {
        const ssize_t r = ::pread(s.fd, d, n, (off_t) at);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        if (r <= 0) {
            fail("cannot read " + t.name);
        }
        d += r;
        at += (uint64_t) r;
        n -= (size_t) r;
    }
    if (drop && s.fd >= 0) {
        (void) ::posix_fadvise(s.fd, (off_t) start, (off_t) total, POSIX_FADV_DONTNEED);
    }
}

const Value * File::find(std::string_view key) const {
    const auto it = kv_index_.find(std::string(key));
    return it == kv_index_.end() ? nullptr : &kv_[it->second].second;
}

const TensorInfo * File::tensor(std::string_view name) const {
    const auto it = tensor_index_.find(std::string(name));
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

namespace {

const Value & array_value(const File & f, const std::string_view key) {
    const Value * v = f.find(key);
    if (v == nullptr || v->type != ValueType::ARRAY) {
        fail("no array " + std::string(key));
    }
    return *v;
}

} // namespace

std::vector<std::string> File::string_array(const std::string_view key) const {
    const Value & v = array_value(*this, key);
    if (v.elem_type != ValueType::STRING) {
        fail(std::string(key) + " is not a string array");
    }
    Cursor c{base_ + v.array_offset, base_ + size_};
    std::vector<std::string> out;
    out.reserve((size_t) v.array_len);
    for (uint64_t k = 0; k < v.array_len; ++k) {
        out.push_back(c.str());
    }
    return out;
}

std::vector<int64_t> File::int_array(const std::string_view key) const {
    const Value & v = array_value(*this, key);
    Cursor c{base_ + v.array_offset, base_ + size_};
    std::vector<int64_t> out;
    out.reserve((size_t) v.array_len);
    for (uint64_t k = 0; k < v.array_len; ++k) {
        const Value e = read_value(c, v.elem_type);
        switch (v.elem_type) {
            case ValueType::UINT8:
            case ValueType::UINT16:
            case ValueType::UINT32:
            case ValueType::UINT64:
            case ValueType::BOOL: out.push_back((int64_t) e.u); break;
            case ValueType::INT8:
            case ValueType::INT16:
            case ValueType::INT32:
            case ValueType::INT64: out.push_back(e.i); break;
            default: fail(std::string(key) + " is not an integer array");
        }
    }
    return out;
}

} // namespace omph::gguf
