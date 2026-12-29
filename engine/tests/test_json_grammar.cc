// Constrained JSON (response_format) without a model: which texts are
// prefixes of a conforming answer, what the schema compiler refuses, and the
// token constraint over a small vocabulary -- tokens that cut a character or
// span several symbols, and the reasoning before the answer.
#include "check.hh"
#include "model/sampler.hh"
#include "text/json_grammar.hh"

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

using omph::text::Json;
using omph::text::JsonConstraint;
using omph::text::JsonMatcher;
using omph::text::JsonSchema;
using omph::text::TokenBytes;

namespace {

JsonSchema schema(const std::string & text) { return JsonSchema::compile(Json::parse(text)); }

// "whole", "prefix" (may go on), or "bad"
std::string judge(const JsonSchema & s, const std::string & text) {
    JsonMatcher m(s);
    if (!m.step(text)) return "bad";
    return m.can_end() ? "whole" : "prefix";
}

// Every prefix of a whole text is a prefix, and what Json::parse says of it agrees.
bool whole(const JsonSchema & s, const std::string & text) {
    for (size_t n = 0; n < text.size(); ++n) {
        if (judge(s, text.substr(0, n)) == "bad") {
            std::printf("refused after %zu bytes of %s\n", n, text.c_str());
            return false;
        }
    }
    try {
        (void) Json::parse(text);
    } catch (const std::exception & e) {
        std::printf("not JSON: %s\n", e.what());
        return false;
    }
    return judge(s, text) == "whole";
}

bool bad(const JsonSchema & s, const std::string & text) { return judge(s, text) == "bad"; }

// The compiler's message for a schema it refuses, "" when it takes it.
std::string refusal(const std::string & text) {
    try {
        (void) schema(text);
    } catch (const omph::text::SchemaError & e) {
        return e.what();
    }
    return "";
}

bool refuses(const std::string & text, const std::string & named) {
    const std::string why = refusal(text);
    if (why.find(named) == std::string::npos) {
        std::printf("%s -> \"%s\"\n", text.c_str(), why.c_str());
        return false;
    }
    return true;
}

} // namespace

int main() {
    // --- a translation: one key per paragraph ---
    const JsonSchema tr = schema(R"({"type":"object","properties":{"1":{"type":"string"},"2":{"type":"string"}},)"
                                 R"("required":["1","2"],"additionalProperties":false})");
    CHECK(whole(tr, R"({"1":"a","2":"b"})"), "compact");
    CHECK(whole(tr, "\n\n{\n  \"1\": \"a\",\n  \"2\": \"\"\n}\n") && whole(tr, "{\n\t\"1\": \"a\", \"2\": \"b\"}"),
          "pretty-printed");
    CHECK(whole(tr, "{\"1\":\"perché è così\",\"2\":\"안녕하세요 “ciao” « — » 😀\"}"), "UTF-8 text");
    CHECK(whole(tr, R"({"1":"a\nb\t\"c\" \\ \/ \b\f\r","2":"\u00e8\uD83D\ude00"})"), "escapes");
    CHECK(judge(tr, R"({"1":"a")") == "prefix", "cut after a value");
    CHECK(bad(tr, R"({"2")"), "keys out of order");
    CHECK(bad(tr, R"({"1":"a"})"), "a required key is missing");
    CHECK(bad(tr, R"({"1":"a","2":"b",)"), "a comma after the last key");
    CHECK(bad(tr, R"({"1":"a","1")"), "a key twice");
    CHECK(bad(tr, R"({"3")"), "an unknown key");
    CHECK(bad(tr, R"({"1":1)"), "a number for a string");
    CHECK(bad(tr, "x") && bad(tr, "[") && bad(tr, "```"), "not an object");
    CHECK(bad(tr, R"({"1":"a","2":"b"}x)") && bad(tr, R"({"1":"a","2":"b"}{)"), "text after the end");
    CHECK(bad(tr, "{\"1\":\"a\nb"), "a raw newline in a string");
    CHECK(bad(tr, R"({"1":"\x)") && bad(tr, R"({"1":"\u12g)"), "bad escapes");
    CHECK(bad(tr, R"({"1":"\ude00)") && bad(tr, R"({"1":"\ud83d")") && bad(tr, R"({"1":"\ud83d\n)") &&
              bad(tr, R"({"1":"\ud83d\u0041)"),
          "lone surrogates");
    CHECK(bad(tr, "{\"1\":\"\xC3\"") && bad(tr, "{\"1\":\"\x80") && bad(tr, "{\"1\":\"\xC0\xAF") &&
              bad(tr, "{\"1\":\"\xED\xA0\x80") && bad(tr, "{\"1\":\"\xF5"),
          "invalid UTF-8");
    // whitespace no serializer writes is where a model that wanted something
    // illegal would go on filling
    CHECK(bad(tr, "{\r") && bad(tr, "{\n\n") && bad(tr, "{\"1\" ") && bad(tr, "{\"1\":  ") && bad(tr, "{\"1\":\n") &&
              bad(tr, "{\"1\":\"a\" ") && bad(tr, "{\"1\":\"a\"\n") && bad(tr, "{\"1\":\"a\",\"2\":\"b\" "),
          "stray whitespace");
    CHECK(judge(tr, "{" + std::string(JsonMatcher::kMaxSpace, ' ')) == "prefix" &&
              bad(tr, "{" + std::string(JsonMatcher::kMaxSpace + 1, ' ')),
          "endless whitespace");

    // --- revisions: an array of objects, a bare enum ---
    const std::string item = R"({"n":1,"tipo":"errore","prima":"a","dopo":"b"})";
    const JsonSchema rev = schema(
        R"({"type":"object","properties":{"correzioni":{"type":"array","maxItems":3,"items":{"type":"object",)"
        R"("properties":{"n":{"type":"integer"},"tipo":{"enum":["errore","errata","è"]},"prima":{"type":"string"},)"
        R"("dopo":{"type":"string"}},"required":["n","tipo","prima","dopo"],"additionalProperties":false}}},)"
        R"("required":["correzioni"],"additionalProperties":false})");
    const auto list = [&](int n) {
        std::string s = R"({"correzioni":[)";
        for (int i = 0; i < n; ++i) s += (i > 0 ? "," : "") + item;
        return s;
    };
    CHECK(whole(rev, "{\n  \"correzioni\": [\n    " + item + ",\n    " + item + "\n  ]\n}") && bad(rev, list(1) + "\n,"),
          "a pretty-printed array");
    CHECK(whole(rev, list(0) + "]}") && whole(rev, list(1) + "]}") && whole(rev, list(3) + "]}"), "0..maxItems items");
    CHECK(bad(rev, list(3) + ",") && bad(rev, list(1) + ",]"), "past maxItems, or a trailing comma");
    const std::string head = R"({"correzioni":[{"n":-12,"tipo":)";
    CHECK(judge(rev, head + "\"errata\"") == "prefix" && judge(rev, head + "\"è\"") == "prefix", "enum values");
    CHECK(bad(rev, head + "\"err\"") && bad(rev, head + "\"errore2") && bad(rev, head + "1"), "not enum values");
    CHECK(bad(rev, R"({"correzioni":[{"n":1.)") && bad(rev, R"({"correzioni":[{"n":1e)") &&
              bad(rev, R"({"correzioni":[{"n":01)") && bad(rev, R"({"correzioni":[{"n":,)") &&
              bad(rev, R"({"correzioni":[{"n":-,)"),
          "not integers");

    // --- optional keys, scalars, nesting ---
    const JsonSchema opt = schema(R"({"type":"object","properties":{"a":{"type":"boolean"},"ab":{"type":"null"},)"
                                  R"("b":{"type":"number"},"c":{"type":"array","items":{"type":"array"}}},)"
                                  R"("required":["b"],"title":"T","description":"D"})");
    CHECK(whole(opt, R"({"b":0})") && whole(opt, R"({"a":true,"b":-1.5e+10})") &&
              whole(opt, R"({"ab":null,"b":12.25,"c":[[],[1,"x",{"k":[null]}]]})") && whole(opt, R"({"a":false,"b":1E5})"),
          "optional keys left out");
    CHECK(bad(opt, "{}") && bad(opt, R"({"c")") && bad(opt, R"({"a":true,"c")") && bad(opt, R"({"b":1,"a")"),
          "a required key skipped, or an earlier one after it");
    CHECK(bad(opt, R"({"b":.5)") && bad(opt, R"({"b":1.}")") && bad(opt, R"({"b":1.2.3)") && bad(opt, R"({"b":1e5.)") &&
              bad(opt, R"({"b":1e})") && bad(opt, R"({"a":tru})") && bad(opt, R"({"b":+1)"),
          "malformed scalars");
    CHECK(whole(schema(R"({"type":"object","properties":{},"additionalProperties":false})"), "{}") &&
              bad(schema(R"({"type":"object","additionalProperties":false})"), "{\""),
          "an object without keys");
    CHECK(whole(schema(R"({"type":"array","maxItems":0})"), "[]") && bad(schema(R"({"type":"array","maxItems":0})"), "[1"),
          "maxItems 0");
    CHECK(judge(schema(R"({"type":"integer"})"), "12") == "whole" && judge(schema(R"({"type":"integer"})"), "-") == "prefix",
          "a top-level number may end or go on");
    CHECK(whole(schema(R"({"type":"string","enum":["a\"b","è"]})"), R"("a\"b")"), "an enum value with a quote");
    CHECK(bad(schema(R"({"type":"integer"})"), std::string(JsonMatcher::kMaxDigits + 1, '1')), "endless digits");

    // --- json_object ---
    const JsonSchema obj = JsonSchema::any_object();
    CHECK(whole(obj, R"({"a": [1, -2.5, true, false, null, "x"], "b": {"c": {}}, "a": []})") && whole(obj, "{}"), "any object");
    CHECK(bad(obj, "[") && bad(obj, "1") && bad(obj, "{a") && bad(obj, R"({"a"})") && bad(obj, R"({"a":1,})") &&
              bad(obj, R"({"a":nul})"),
          "not an object");
    CHECK(judge(obj, "{\"a\":" + std::string(100, '[')) == "prefix" && bad(obj, "{\"a\":" + std::string(200, '[')),
          "endless nesting");

    // --- the schemas refused, by name ---
    CHECK(refuses(R"({"type":"string","pattern":"a+"})", "pattern") &&
              refuses(R"({"type":"object","properties":{"x":{"type":"array","minItems":1}}})", "schema.properties.x: ") &&
              refuses(R"({"type":"array","minItems":1})", "minItems") && refuses(R"({"$ref":"#/x"})", "$ref") &&
              refuses(R"({"anyOf":[]})", "anyOf") && refuses(R"({"type":["string","null"]})", "type") &&
              refuses(R"({"type":"date"})", "date") && refuses(R"({"properties":{}})", "properties") &&
              refuses(R"({"type":"integer","enum":["1"]})", "enum"),
          "unsupported keywords");
    CHECK(refuses("true", "object") && refuses(R"({"enum":[]})", "enum") && refuses(R"({"enum":[1]})", "enum") &&
              refuses(R"({"type":"object","required":["x"]})", "x") &&
              refuses(R"({"type":"object","properties":{},"required":"x"})", "required") &&
              refuses(R"({"type":"object","properties":[]})", "properties") &&
              refuses(R"({"type":"object","properties":{},"additionalProperties":true})", "additionalProperties") &&
              refuses(R"({"type":"object","additionalProperties":{}})", "additionalProperties") &&
              refuses(R"({"type":"array","maxItems":-1})", "maxItems") && refuses(R"({"type":"array","items":[]})", "items"),
          "malformed schemas");

    // --- tokens ---
    const std::vector<std::string> pieces{
        "",        "",           "{\"",     "1",     "\":\"",         "ciao ", "\xC3",     "\xA8",
        "\",\"",   "2",          "\"}",     "\"}\n", "</think>",      "</th",  "ink>\n\n", "ink>ok",
        "\"} poi", "a\xED\x95\x9C", "\\",   "n",     "a > b"};
    enum { EOG, CTRL, OPEN, ONE, COLON, CIAO, C3, A8, NEXT, TWO, CLOSE, CLOSE_NL, THINK, TH, INK, INK_OK, POI, HAN, BS, N, GT };
    const TokenBytes vocab(pieces, {EOG});
    CHECK(vocab.plain(CIAO) && vocab.plain(HAN) && vocab.plain(GT) && !vocab.plain(C3) && !vocab.plain(A8) &&
              !vocab.plain(BS) && !vocab.plain(COLON) && !vocab.plain(CTRL),
          "plain tokens");
    const auto feed = [](JsonConstraint & c, const std::vector<int32_t> & ids) {
        return std::all_of(ids.begin(), ids.end(), [&](int32_t t) { return c.accept(t); });
    };
    {
        JsonConstraint c(tr, vocab, false);
        CHECK(!c.allowed(EOG) && !c.allowed(CTRL) && !c.allowed(-1) && !c.allowed(99) && !c.allowed(CIAO), "before the object");
        CHECK(feed(c, {OPEN, ONE, COLON, CIAO, C3}), "up to half a character");
        CHECK(!c.allowed(CIAO) && !c.allowed(NEXT) && !c.allowed(EOG) && !c.accept(CLOSE) && c.allowed(A8),
              "only its other half");
        CHECK(feed(c, {A8, HAN, GT, BS, N}) && !c.allowed(CLOSE) && !c.allowed(CTRL), "a required key is left");
        CHECK(feed(c, {NEXT, TWO, COLON}) && !c.allowed(POI) && c.allowed(CLOSE_NL) && !c.complete(), "the last value");
        CHECK(c.accept(CLOSE) && c.complete(), "complete");
    }
    {
        const JsonSchema num = schema(R"({"type":"integer"})");
        JsonConstraint c(num, vocab, false);
        CHECK(!c.allowed(EOG) && feed(c, {ONE, TWO}) && !c.complete() && c.allowed(EOG) && c.accept(EOG) && c.complete() &&
                  !c.allowed(ONE),
              "a top-level number ends with the end of generation");
    }
    {  // the reasoning is free, does not end the generation, and the tag may span tokens
        JsonConstraint c(tr, vocab, true);
        CHECK(!c.allowed(EOG) && c.allowed(CTRL) && feed(c, {CIAO, CLOSE, GT, TH}), "reasoning");
        CHECK(!c.allowed(INK_OK) && c.allowed(INK) && c.allowed(CIAO) && !c.complete(), "what may follow the tag");
        CHECK(feed(c, {INK, OPEN, ONE}) && !c.allowed(CIAO), "the answer is constrained");
        JsonConstraint whole_tag(tr, vocab, true);
        CHECK(feed(whole_tag, {CIAO, THINK}) && !whole_tag.allowed(CIAO) && whole_tag.allowed(OPEN), "the tag as a token");
    }

    // --- the sampler ---
    {
        JsonConstraint c(tr, vocab, false);
        std::vector<float> row(pieces.size(), 0.0f);
        row[CIAO] = 9.0f;
        row[OPEN] = 5.0f;
        row[EOG] = 8.0f;
        CHECK(omph::model::argmax_allowed(row.data(), (int64_t) row.size(), c) == OPEN, "the best legal token");
        omph::model::Sampling s;
        s.temperature = 1.0f;
        s.top_k = 1;
        omph::model::Dist d;
        std::vector<float> r = row;
        omph::model::distribution(r.data(), (int64_t) r.size(), s, {}, d, &c);
        CHECK(d.ids.size() == 1 && d.ids[0] == OPEN, "top-k counts the legal tokens only");
        CHECK(feed(c, {OPEN, ONE, COLON}), "into the string");
        s.top_k = 0;
        r = row;
        omph::model::distribution(r.data(), (int64_t) r.size(), s, {}, d, &c);
        CHECK(!d.ids.empty() && std::all_of(d.ids.begin(), d.ids.end(), [&](int32_t t) { return c.allowed(t); }) &&
                  omph::model::prob_of(d, EOG) == 0.0 && omph::model::prob_of(d, CIAO) > 0.9,
              "only legal tokens, renormalized");
        std::fill(r.begin(), r.end(), std::nanf(""));
        CHECK(omph::model::argmax_allowed(r.data(), (int64_t) r.size(), c) == -1, "no legal finite value");
    }

    // --- any walk of single bytes that the automaton allows ends in JSON that parses ---
    std::mt19937 rng(7);
    const std::string alphabet = "{}[]:,\"\\ntfu0123.-eE+ aD8c\n\xC3\xA8\xE2\x80\x9C";
    for (const JsonSchema * s : {&tr, &rev, &opt, &obj}) {
        int done = 0;
        for (int run = 0; run < 300; ++run) {
            JsonMatcher m(*s);
            std::string text;
            for (int i = 0; i < 4000 && !m.complete(); ++i) {
                // all 256 bytes, so that no state is a dead end; mostly the useful ones
                std::vector<uint8_t> legal;
                for (int b = 0; b < 256; ++b) {
                    JsonMatcher t = m;
                    if (t.step((uint8_t) b)) {
                        const int weight = alphabet.find((char) b) != std::string::npos ? (b == '"' || b == '}' || b == ']' ? 40 : 4) : 0;
                        legal.insert(legal.end(), (size_t) weight, (uint8_t) b);
                        if (weight == 0 && legal.empty()) legal.push_back((uint8_t) b);
                    }
                }
                CHECK(!legal.empty(), "a dead end after %s", text.c_str());
                if (legal.empty()) break;
                const uint8_t b = legal[rng() % legal.size()];
                (void) m.step(b);
                text += (char) b;
            }
            if (!m.complete()) continue;
            ++done;
            try {
                (void) Json::parse(text);
            } catch (const std::exception & e) {
                CHECK(false, "%s: %s", e.what(), text.c_str());
            }
        }
        CHECK(done > 250, "%d of 300 random walks completed", done);
    }

    std::printf("test_json_grammar: %d failure(s)\n", omph_test::failures);
    return omph_test::failures != 0;
}
