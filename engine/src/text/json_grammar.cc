#include "text/json_grammar.hh"

#include <algorithm>
#include <utility>

namespace omph::text {
namespace {

constexpr std::string_view kThinkEnd = "</think>";

bool is_space(const uint8_t c) { return c == ' ' || c == '\t' || c == '\n'; }
bool is_digit(const uint8_t c) { return c >= '0' && c <= '9'; }

// The continuation bytes after lead byte `c` (0: not a multi-byte lead), and
// the range of the first: no overlong forms, no surrogates, nothing past
// U+10FFFF.
uint8_t utf8_tail(const uint8_t c, uint8_t & lo, uint8_t & hi) {
    lo = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80;
    hi = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
    return c >= 0xC2 && c <= 0xDF ? 1 : c >= 0xE0 && c <= 0xEF ? 2 : c >= 0xF0 && c <= 0xF4 ? 3 : 0;
}

[[noreturn]] void bad(const std::string & path, const std::string & what) {
    throw SchemaError(path + ": " + what);
}

} // namespace

// --- the schema ---

JsonSchema JsonSchema::any_object() {
    JsonSchema s;
    s.nodes_.push_back(Node{Kind::AnyObject, {}, {}, {}, -1});
    s.root_ = 1;
    return s;
}

JsonSchema JsonSchema::compile(const Json & schema) {
    JsonSchema s;
    s.root_ = s.add(schema, "schema");
    return s;
}

int32_t JsonSchema::add(const Json & schema, const std::string & path) {
    if (!schema.is_object()) bad(path, "must be an object");
    std::string type;
    if (const Json * t = schema.find("type")) {
        if (!t->is_string()) bad(path, "\"type\" must be a string (a list of types is not supported)");
        type = t->as_string();
    }
    const Json * values = schema.find("enum");
    // the keywords that mean something for this type; the annotations constrain nothing
    std::vector<std::string_view> known{"type", "title", "description", "default", "examples", "$schema", "$comment"};
    if (type == "object") {
        known.insert(known.end(), {"properties", "required", "additionalProperties"});
    } else if (type == "array") {
        known.insert(known.end(), {"items", "maxItems"});
    } else if (type == "string" || type.empty()) {
        known.emplace_back("enum");
    } else if (type != "integer" && type != "number" && type != "boolean" && type != "null") {
        bad(path, "unsupported type \"" + type + "\"");
    }
    for (const auto & [key, value] : schema.members()) {
        if (std::find(known.begin(), known.end(), key) == known.end()) {
            bad(path, "unsupported keyword \"" + key + "\"" +
                          (type.empty() ? " in a schema without a type" : " for type \"" + type + "\""));
        }
    }
    Node node;
    if (values != nullptr) {
        if (!values->is_array() || values->size() == 0) bad(path, "\"enum\" must be a non-empty array");
        node.kind = Kind::Literal;
        for (const Json & v : values->items()) {
            if (!v.is_string()) bad(path, "\"enum\" supports only strings");
            node.literals.push_back(v.dump());
        }
    } else if (type.empty()) {
        return 0;  // any value
    } else if (type == "string") {
        node.kind = Kind::String;
    } else if (type == "integer") {
        node.kind = Kind::Integer;
    } else if (type == "number") {
        node.kind = Kind::Number;
    } else if (type == "boolean") {
        node.kind = Kind::Literal;
        node.literals = {"true", "false"};
    } else if (type == "null") {
        node.kind = Kind::Literal;
        node.literals = {"null"};
    } else if (type == "array") {
        node.kind = Kind::Array;
        const Json * items = schema.find("items");
        node.children.push_back(items != nullptr ? add(*items, path + ".items") : 0);
        if (const Json * m = schema.find("maxItems")) {
            if (!m->is_number() || !m->number_is_integer() || m->as_number() < 0) {
                bad(path, "\"maxItems\" must be a non-negative integer");
            }
            node.max_items = m->as_int64();
        }
    } else {
        const Json * props = schema.find("properties");
        const Json * extra = schema.find("additionalProperties");
        const Json * required = schema.find("required");
        if (props != nullptr && !props->is_object()) bad(path, "\"properties\" must be an object");
        if (extra != nullptr && !extra->is_bool()) {
            bad(path, "\"additionalProperties\" must be a boolean (a schema is not supported)");
        }
        if (required != nullptr && !required->is_array()) bad(path, "\"required\" must be an array");
        if (props == nullptr && required == nullptr && (extra == nullptr || extra->as_bool())) {
            node.kind = Kind::AnyObject;
        } else {
            // With `properties` and no `additionalProperties`, only the listed
            // keys are written: that conforms too.
            if (extra != nullptr && extra->as_bool()) {
                bad(path, "\"additionalProperties\": true is not supported next to \"properties\" or \"required\"");
            }
            node.kind = Kind::Object;
            if (props != nullptr) {
                for (const auto & [key, value] : props->members()) {
                    node.literals.push_back(Json::string(key).dump());
                    node.children.push_back(add(value, path + ".properties." + key));
                    node.required.push_back(0);
                }
            }
            if (required != nullptr) {
                for (const Json & r : required->items()) {
                    if (!r.is_string()) bad(path, "\"required\" must list strings");
                    const auto it = std::find(node.literals.begin(), node.literals.end(), r.dump());
                    if (it == node.literals.end()) {
                        bad(path, "\"required\" names \"" + r.as_string() + "\", which is not in \"properties\"");
                    }
                    node.required[(size_t) (it - node.literals.begin())] = 1;
                }
            }
        }
    }
    nodes_.push_back(std::move(node));
    return (int32_t) nodes_.size() - 1;
}

// --- the automaton ---

JsonMatcher::JsonMatcher(const JsonSchema & schema) : schema_(&schema) { push(schema.root_); }

void JsonMatcher::push(const int32_t node) { stack_.push_back(Frame{node, Phase::Value, 0, 0, 0}); }

bool JsonMatcher::in_plain_string() const {
    return !stack_.empty() && str_ == Str::Plain &&
           (stack_.back().phase == Phase::String || stack_.back().phase == Phase::KeyString);
}

bool JsonMatcher::can_end() const {
    if (stack_.empty()) return true;
    if (stack_.size() > 1) return false;
    const Phase p = stack_.back().phase;
    return p == Phase::Zero || p == Phase::Int || p == Phase::Frac || p == Phase::ExpDigits;
}

// A key may follow: always in a free object, while keys are left in a typed one.
bool JsonMatcher::more_keys(const Frame & f) const {
    const JsonSchema::Node & node = schema_->nodes_[(size_t) f.node];
    return node.kind != JsonSchema::Kind::Object || f.n < (int64_t) node.literals.size();
}

// `}` may follow: no required key is left.
bool JsonMatcher::may_close(const Frame & f) const {
    const JsonSchema::Node & node = schema_->nodes_[(size_t) f.node];
    return node.kind != JsonSchema::Kind::Object ||
           std::find(node.required.begin() + (std::ptrdiff_t) f.n, node.required.end(), 1) == node.required.end();
}

// Whitespace byte `c` between two symbols, after `spaces_` others.
bool JsonMatcher::may_space(const uint8_t c) const {
    if (spaces_ >= kMaxSpace) return false;
    // around the whole value (a model writes "\n\n" after its reasoning)
    if (stack_.empty() || (stack_.size() == 1 && stack_[0].phase == Phase::Value)) return true;
    const Frame & f = stack_.back();
    if (f.phase == Phase::Colon) return false;
    if (f.phase == Phase::Value && stack_[stack_.size() - 2].phase == Phase::ObjectNext) {
        return c == ' ' && spaces_ == 0;  // after a colon
    }
    if (f.phase == Phase::ObjectNext || f.phase == Phase::ArrayNext) {
        // after a member: only the line break before the closing bracket
        if (spaces_ == 0 && (c != '\n' || !may_close(f))) return false;
    }
    return c != '\n' || spaces_ == 0;
}

bool JsonMatcher::step_string(const uint8_t c, bool & closed) {
    switch (str_) {
        case Str::Plain:
            if (c == '"') {
                closed = true;
            } else if (c == '\\') {
                str_ = Str::Escape;
            } else if (c >= 0x80) {
                left_ = utf8_tail(c, lo_, hi_);
                str_ = Str::Utf8;
                return left_ > 0;
            } else {
                return c >= 0x20;
            }
            return true;
        case Str::Utf8:
            if (c < lo_ || c > hi_) return false;
            lo_ = 0x80;
            hi_ = 0xBF;
            if (--left_ == 0) str_ = Str::Plain;
            return true;
        case Str::Escape:
            if (c == 'u') {
                str_ = Str::Hex;
                left_ = 4;
                low_ = high_ = false;
                return true;
            }
            str_ = Str::Plain;
            return std::string_view("\"\\/bfnrt").find((char) c) != std::string_view::npos;
        case Str::Hex: {
            const int v = is_digit(c) ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (v < 0) return false;
            // Surrogates only as a pair, \uD800-\uDBFF then \uDC00-\uDFFF: strict
            // JSON parsers refuse a lone one.
            if (left_ == 4) {
                first_hex_ = (uint8_t) v;
                if (low_ && v != 0xD) return false;
            } else if (left_ == 3 && first_hex_ == 0xD) {
                if (low_ != (v >= 0xC)) return false;
                high_ = !low_ && v >= 0x8;
            }
            if (--left_ == 0) str_ = high_ ? Str::LowEscape : Str::Plain;
            return true;
        }
        case Str::LowEscape:
            str_ = Str::LowU;
            return c == '\\';
        case Str::LowU:
            str_ = Str::Hex;
            left_ = 4;
            low_ = true;
            high_ = false;
            return c == 'u';
    }
    return false;
}

// One more byte of a literal: any allowed one that shares the matched prefix
// may take over. A key's candidates start at the next key and stop after the
// first required one, which cannot be skipped.
bool JsonMatcher::step_literal(Frame & f, const uint8_t c) {
    const JsonSchema::Node & node = schema_->nodes_[(size_t) f.node];
    const bool key = f.phase == Phase::KeyLiteral;
    const std::string_view matched = std::string_view(node.literals[(size_t) f.at]).substr(0, (size_t) f.len);
    for (size_t i = key ? (size_t) f.n : 0; i < node.literals.size(); ++i) {
        const std::string & lit = node.literals[i];
        if (lit.size() > matched.size() && (uint8_t) lit[matched.size()] == c &&
            lit.compare(0, matched.size(), matched) == 0) {
            f.at = (int32_t) i;
            ++f.len;
            return true;
        }
        if (key && node.required[i] != 0) break;
    }
    return false;
}

// The first byte of the top frame's value.
bool JsonMatcher::start_value(const uint8_t c) {
    using Kind = JsonSchema::Kind;
    Frame & f = stack_.back();
    const Kind kind = schema_->nodes_[(size_t) f.node].kind;
    const bool any = kind == Kind::Any;
    if (kind == Kind::Literal) {
        f.phase = Phase::Literal;
        f.at = f.len = 0;
        return step_literal(f, c);
    }
    if (c == '{' && (any || kind == Kind::AnyObject || kind == Kind::Object)) {
        f.phase = Phase::ObjectFirst;
        return !any || stack_.size() < kMaxDepth;
    }
    if (c == '[' && (any || kind == Kind::Array)) {
        f.phase = Phase::ArrayFirst;
        return !any || stack_.size() < kMaxDepth;
    }
    if (c == '"' && (any || kind == Kind::String)) {
        f.phase = Phase::String;
        str_ = Str::Plain;
        return true;
    }
    if (any || kind == Kind::Integer || kind == Kind::Number) {
        if (c == '-' || is_digit(c)) {
            f.phase = c == '-' ? Phase::Minus : c == '0' ? Phase::Zero : Phase::Int;
            f.len = 1;
            return true;
        }
    }
    if (any) {
        static constexpr std::string_view kWords[] = {"true", "false", "null"};
        for (int32_t i = 0; i < 3; ++i) {
            if ((uint8_t) kWords[i][0] == c) {
                f.phase = Phase::Literal;
                f.at = i;
                f.len = 1;
                return true;
            }
        }
    }
    return false;
}

bool JsonMatcher::step(const uint8_t c) {
    using Kind = JsonSchema::Kind;
    // whitespace between two symbols
    const Phase p = stack_.empty() ? Phase::Value : stack_.back().phase;
    const bool between = p == Phase::Value || p == Phase::ObjectFirst || p == Phase::ObjectKey || p == Phase::Colon ||
                         p == Phase::ObjectNext || p == Phase::ArrayFirst || p == Phase::ArrayNext;
    if (between) {
        if (is_space(c)) {
            const bool ok = may_space(c);
            ++spaces_;
            return ok;
        }
        if (stack_.empty()) return false;
        if (spaces_ > 0 && c == ',') return false;
    }
    spaces_ = 0;
    Frame & f = stack_.back();
    const JsonSchema::Node & node = schema_->nodes_[(size_t) f.node];
    // a number ends at the first byte that is not its own, which its parent reads
    const auto end_number = [&] {
        stack_.pop_back();
        return step(c);
    };
    const auto digit = [&](const Phase next, const int max) {
        f.len = f.phase == next ? f.len + 1 : 1;
        f.phase = next;
        return f.len <= max;
    };
    const auto fraction_or_exponent = [&] {
        if (node.kind == Kind::Integer || (c != '.' && c != 'e' && c != 'E')) return end_number();
        if (c == '.' && f.phase == Phase::Frac) return false;
        f.phase = c == '.' ? Phase::Dot : Phase::Exp;
        return true;
    };
    bool closed = false;
    switch (f.phase) {
        case Phase::Value: return start_value(c);
        case Phase::ObjectFirst:
        case Phase::ObjectKey:
            if (c == '}' && f.phase == Phase::ObjectFirst && may_close(f)) {
                stack_.pop_back();
                return true;
            }
            if (c != '"' || !more_keys(f)) return false;
            if (node.kind == Kind::Object) {
                f.phase = Phase::KeyLiteral;
                f.at = (int32_t) f.n;
                f.len = 1;  // the opening quote
            } else {
                f.phase = Phase::KeyString;
                str_ = Str::Plain;
            }
            return true;
        case Phase::KeyLiteral:
            if (!step_literal(f, c)) return false;
            if ((size_t) f.len == node.literals[(size_t) f.at].size()) f.phase = Phase::Colon;
            return true;
        case Phase::KeyString:
            if (!step_string(c, closed)) return false;
            if (closed) f.phase = Phase::Colon;
            return true;
        case Phase::Colon: {
            if (c != ':') return false;
            const bool typed = node.kind == Kind::Object;
            const int32_t child = typed ? node.children[(size_t) f.at] : 0;
            if (typed) f.n = f.at + 1;
            f.phase = Phase::ObjectNext;
            push(child);
            return true;
        }
        case Phase::ObjectNext:
            if (c == '}' && may_close(f)) {
                stack_.pop_back();
                return true;
            }
            f.phase = Phase::ObjectKey;
            return c == ',' && more_keys(f);
        case Phase::ArrayFirst:
        case Phase::ArrayNext: {
            if (c == ']') {
                stack_.pop_back();
                return true;
            }
            const bool first = f.phase == Phase::ArrayFirst;
            if ((!first && c != ',') || (node.max_items >= 0 && f.n >= node.max_items)) return false;
            ++f.n;
            f.phase = Phase::ArrayNext;
            push(node.kind == Kind::Array ? node.children[0] : 0);
            return !first || start_value(c);
        }
        case Phase::Literal: {
            static constexpr std::string_view kWords[] = {"true", "false", "null"};
            std::string_view word;
            if (node.kind == Kind::Any) {
                word = kWords[f.at];
                if ((uint8_t) word[(size_t) f.len] != c) return false;
                ++f.len;
            } else {
                if (!step_literal(f, c)) return false;
                word = node.literals[(size_t) f.at];
            }
            if ((size_t) f.len == word.size()) stack_.pop_back();
            return true;
        }
        case Phase::String:
            if (!step_string(c, closed)) return false;
            if (closed) stack_.pop_back();
            return true;
        case Phase::Minus:
            f.phase = c == '0' ? Phase::Zero : Phase::Int;
            f.len = 1;
            return is_digit(c);
        case Phase::Zero: return !is_digit(c) && fraction_or_exponent();
        case Phase::Int: return is_digit(c) ? digit(Phase::Int, kMaxDigits) : fraction_or_exponent();
        case Phase::Dot: return is_digit(c) && digit(Phase::Frac, kMaxDigits);
        case Phase::Frac: return is_digit(c) ? digit(Phase::Frac, kMaxDigits) : fraction_or_exponent();
        case Phase::Exp:
            if (c == '+' || c == '-') {
                f.phase = Phase::ExpSign;
                return true;
            }
            [[fallthrough]];
        case Phase::ExpSign: return is_digit(c) && digit(Phase::ExpDigits, kMaxExpDigits);
        case Phase::ExpDigits: return is_digit(c) ? digit(Phase::ExpDigits, kMaxExpDigits) : end_number();
    }
    return false;
}

bool JsonMatcher::step(const std::string_view bytes) {
    for (const char c : bytes) {
        if (!step((uint8_t) c)) return false;
    }
    return true;
}

// --- the tokens ---

TokenBytes::TokenBytes(const Tokenizer & tokenizer, std::vector<int32_t> eog) {
    // special = false: a control token writes nothing, as in the answer's text
    for (int32_t i = 0; i < tokenizer.size(); ++i) add(tokenizer.piece(i, false));
    finish(eog);
}

TokenBytes::TokenBytes(const std::vector<std::string> & pieces, std::vector<int32_t> eog) {
    for (const std::string & p : pieces) add(p);
    finish(eog);
}

void TokenBytes::add(const std::string_view piece) {
    bool plain = !piece.empty();
    uint8_t left = 0, lo = 0, hi = 0;
    for (const char ch : piece) {
        const auto c = (uint8_t) ch;
        if (left > 0) {
            plain = plain && c >= lo && c <= hi;
            lo = 0x80;
            hi = 0xBF;
            --left;
        } else if (c >= 0x80) {
            left = utf8_tail(c, lo, hi);
            plain = plain && left > 0;
        } else {
            plain = plain && c >= 0x20 && c != '"' && c != '\\';
        }
    }
    flags_.push_back((uint8_t) ((plain && left == 0 ? 1 : 0) | (piece.find('>') != std::string_view::npos ? 2 : 0)));
    bytes_ += piece;
    at_.push_back((uint32_t) bytes_.size());
}

void TokenBytes::finish(const std::vector<int32_t> & eog) {
    for (const int32_t id : eog) {
        if (id >= 0 && id < size()) flags_[(size_t) id] |= 4;
    }
}

bool JsonConstraint::closes_think(const int32_t id, std::string & rest) const {
    if (!vocab_->has_gt(id)) return false;  // the tag ends with it: most tokens stop here
    const std::string text = tail_ + std::string(vocab_->piece(id));
    const size_t at = text.find(kThinkEnd);
    if (at == std::string::npos) return false;
    rest = text.substr(at + kThinkEnd.size());
    return true;
}

bool JsonConstraint::allowed(const int32_t id) const {
    if (id < 0 || id >= vocab_->size() || ended_) return false;
    if (thinking_) {
        std::string rest;
        if (vocab_->eog(id)) return false;
        if (!closes_think(id, rest)) return true;
        scratch_ = matcher_;
        return scratch_.step(rest);
    }
    if (vocab_->eog(id)) return matcher_.can_end();
    if (vocab_->plain(id) && matcher_.in_plain_string()) return true;
    const std::string_view piece = vocab_->piece(id);
    if (piece.empty()) return false;  // a control token writes nothing: it could go on forever
    scratch_ = matcher_;
    return scratch_.step(piece);
}

bool JsonConstraint::accept(const int32_t id) {
    if (!allowed(id)) return false;
    if (vocab_->eog(id)) {
        ended_ = true;
        return true;
    }
    if (thinking_) {
        std::string rest;
        if (closes_think(id, rest)) {
            thinking_ = false;
            return matcher_.step(rest);
        }
        tail_ += vocab_->piece(id);
        if (tail_.size() >= kThinkEnd.size()) tail_.erase(0, tail_.size() - (kThinkEnd.size() - 1));
        return true;
    }
    return matcher_.step(vocab_->piece(id));
}

} // namespace omph::text
