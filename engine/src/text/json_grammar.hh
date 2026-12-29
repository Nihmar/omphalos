// Constrained JSON output (`response_format`): a JSON Schema subset compiled
// to a byte-level pushdown automaton, and the token constraint the sampler and
// the generator consult. CPU-only and model-free: tested in
// engine/tests/test_json_grammar.cc.
//
// The subset: `object` (properties, required, additionalProperties: false),
// `array` (items, maxItems), `string` (enum), `integer`, `number`, `boolean`,
// `null`, an `enum` of strings without a type, and the empty schema (any
// value). Everything else is refused by name, never dropped. Object keys come
// out in the order of `properties`.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "text/json.hh"
#include "text/tokenizer.hh"

namespace omph::text {

// A schema the compiler does not support, or a malformed one: the message
// names the keyword and where it is.
struct SchemaError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class JsonSchema {
public:
    static JsonSchema any_object();              // response_format json_object
    static JsonSchema compile(const Json & schema);  // throws SchemaError

private:
    friend class JsonMatcher;
    enum class Kind { Any, AnyObject, Object, Array, String, Integer, Number, Literal };
    struct Node {
        Kind kind = Kind::Any;
        // Literal: the allowed values; Object: the keys. As JSON text, quotes
        // included, so none is a prefix of another.
        std::vector<std::string> literals;
        std::vector<int32_t> children;   // Object: a value per key; Array: the items
        std::vector<uint8_t> required;   // Object: per key
        int64_t max_items = -1;          // Array; -1: no limit
    };
    int32_t add(const Json & schema, const std::string & path);
    std::vector<Node> nodes_{Node{}};  // node 0 is Any: what untyped children point to
    int32_t root_ = 0;
};

// The automaton: which byte strings are prefixes of a conforming text. The
// schema must outlive it. Narrower than JSON where the full grammar would let
// a model loop or drift: whitespace is what a serializer writes (a line break
// and its indentation around members, one space after a colon, none before a
// comma or a colon), and whitespace runs, digits and the nesting of untyped
// values are bounded.
class JsonMatcher {
public:
    static constexpr int kMaxSpace = 64;     // a line break and its indentation
    static constexpr int kMaxDigits = 18;    // integer digits (an int64), and fraction digits
    static constexpr int kMaxExpDigits = 2;  // every number stays a finite double
    static constexpr size_t kMaxDepth = 128;  // where untyped values stop nesting

    explicit JsonMatcher(const JsonSchema & schema);
    // False when the byte does not continue a conforming text; the state is
    // then unspecified.
    bool step(uint8_t c);
    bool step(std::string_view bytes);
    // The value is closed: only whitespace may follow.
    bool complete() const { return stack_.empty(); }
    // The text so far is a whole value (a top-level number may also go on).
    bool can_end() const;
    // Inside a string value, between two characters: any text without quotes,
    // backslashes and control characters goes on.
    bool in_plain_string() const;

private:
    enum class Phase : uint8_t {
        Value,                                    // before a value's first byte
        ObjectFirst, ObjectKey, Colon, ObjectNext,  // after `{` / `,` / a key / a value
        ArrayFirst, ArrayNext,                    // after `[` / a value
        Literal, KeyLiteral,                      // inside one of the node's literals
        String, KeyString,                        // inside a free string
        Minus, Zero, Int, Dot, Frac, Exp, ExpSign, ExpDigits,
    };
    struct Frame {
        int32_t node;
        Phase phase;
        int32_t at;   // Literal / KeyLiteral: the literal matched so far
        int32_t len;  // ... and its matched bytes; numbers: digits in this run
        int64_t n;    // Object: the next key's lowest index; Array: values so far
    };
    enum class Str : uint8_t { Plain, Escape, Hex, LowEscape, LowU, Utf8 };

    bool may_space(uint8_t c) const;
    bool step_string(uint8_t c, bool & closed);
    bool step_literal(Frame & f, uint8_t c);
    bool start_value(uint8_t c);
    void push(int32_t node);
    bool more_keys(const Frame & f) const;
    bool may_close(const Frame & f) const;

    const JsonSchema * schema_;
    std::vector<Frame> stack_;
    int spaces_ = 0;
    // the free string being read
    Str str_ = Str::Plain;
    uint8_t left_ = 0;           // hex digits or continuation bytes still to come
    uint8_t lo_ = 0, hi_ = 0;    // the next continuation byte's range
    uint8_t first_hex_ = 0;
    bool low_ = false;           // the escape must be a low surrogate
    bool high_ = false;          // the escape is a high surrogate
};

// The vocabulary's bytes, once per process: what every token writes.
class TokenBytes {
public:
    TokenBytes(const Tokenizer & tokenizer, std::vector<int32_t> eog);
    // For the tests: the pieces given.
    TokenBytes(const std::vector<std::string> & pieces, std::vector<int32_t> eog);
    int32_t size() const { return (int32_t) flags_.size(); }
    std::string_view piece(int32_t id) const {
        return std::string_view(bytes_).substr(at_[(size_t) id], at_[(size_t) id + 1] - at_[(size_t) id]);
    }
    // Whole characters, none of which ends or escapes a JSON string.
    bool plain(int32_t id) const { return (flags_[(size_t) id] & 1) != 0; }
    bool has_gt(int32_t id) const { return (flags_[(size_t) id] & 2) != 0; }
    bool eog(int32_t id) const { return (flags_[(size_t) id] & 4) != 0; }

private:
    void add(std::string_view piece);
    void finish(const std::vector<int32_t> & eog);
    std::string bytes_;
    std::vector<uint32_t> at_{0};
    std::vector<uint8_t> flags_;
};

// The constraint on one generation, token by token. With `after_think` it
// starts after the first `</think>`; until then only ending the generation is
// illegal.
class JsonConstraint {
public:
    JsonConstraint(const JsonSchema & schema, const TokenBytes & vocab, bool after_think)
        : vocab_(&vocab), matcher_(schema), scratch_(matcher_), thinking_(after_think) {}

    bool allowed(int32_t id) const;
    bool accept(int32_t id);  // false (and no change) when it is not allowed
    // The JSON is whole and nothing can follow: the generation stops.
    bool complete() const { return ended_ || (!thinking_ && matcher_.complete()); }

private:
    // Whether `id` closes the reasoning: `rest` is what follows the tag.
    bool closes_think(int32_t id, std::string & rest) const;
    const TokenBytes * vocab_;
    JsonMatcher matcher_;
    mutable JsonMatcher scratch_;  // allowed()'s trial state: keeps its buffer
    bool thinking_;
    bool ended_ = false;
    std::string tail_;  // the reasoning's last bytes: the tag may span tokens
};

} // namespace omph::text
