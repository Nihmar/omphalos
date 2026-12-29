// The Qwen4 chat template (#573) as code: the GGUF's own Jinja template
// (tokenizer.chat_template), rewritten byte for byte as jinja2 renders it
// (tools/check_chat_template.py) with the same structure/request-text split as
// the other built-ins (#292, #344): the template's own literals are `special`,
// the request's strings are not.
//
// The Qwen4 template differs from Qwen3.8's in more than the effort names: it
// always emits its own `Reasoning effort is set to ...` system turn, uses
// `high` (not `xhigh`) as the default, accepts `off`, renders the assistant
// reasoning as `<think>...</think>` without newlines, puts tools and tool calls
// in its own format, and reorders text-only tool results by tool_call_id.
#include "text/chat.hh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace omph::text {
namespace {

[[noreturn]] void raise(const std::string & msg) { throw std::runtime_error("chat template: " + msg); }

// Python's str.isspace() code points (what jinja2's |trim strips)
bool py_space(const uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

uint32_t cp_at(const std::string & s, const size_t i, size_t & len) {
    const auto b0 = (uint8_t) s[i];
    const auto cont = [&](size_t k) { return k < s.size() && ((uint8_t) s[k] & 0xC0) == 0x80; };
    if (b0 >= 0xC0 && b0 < 0xE0 && cont(i + 1)) {
        len = 2;
        return ((b0 & 0x1Fu) << 6) | ((uint8_t) s[i + 1] & 0x3Fu);
    }
    if (b0 >= 0xE0 && b0 < 0xF0 && cont(i + 1) && cont(i + 2)) {
        len = 3;
        return ((b0 & 0x0Fu) << 12) | (((uint8_t) s[i + 1] & 0x3Fu) << 6) | ((uint8_t) s[i + 2] & 0x3Fu);
    }
    if (b0 >= 0xF0 && b0 < 0xF8 && cont(i + 1) && cont(i + 2) && cont(i + 3)) {
        len = 4;
        return ((b0 & 0x07u) << 18) | (((uint8_t) s[i + 1] & 0x3Fu) << 12) |
               (((uint8_t) s[i + 2] & 0x3Fu) << 6) | ((uint8_t) s[i + 3] & 0x3Fu);
    }
    len = 1;
    return b0 < 0x80 ? b0 : 0xFFFD;
}

std::string trim(const std::string & s) {
    size_t b = 0;
    while (b < s.size()) {
        size_t len = 0;
        if (!py_space(cp_at(s, b, len))) break;
        b += len;
    }
    size_t e = b;  // end of the last non-space code point
    for (size_t i = b; i < s.size();) {
        size_t len = 0;
        const uint32_t cp = cp_at(s, i, len);
        i += len;
        if (!py_space(cp)) e = i;
    }
    return s.substr(b, e - b);
}

std::string join(const std::vector<Segment> & segments) {
    std::string out;
    for (const Segment & s : segments) out += s.text;
    return out;
}

// jinja truthiness of a JSON value (a missing key is null here: falsy)
bool truthy(const Json & j) {
    switch (j.type()) {
        case Json::Type::Null: return false;
        case Json::Type::Bool: return j.as_bool();
        case Json::Type::Number: return j.as_number() != 0.0;
        case Json::Type::String: return !j.as_string().empty();
        case Json::Type::Array:
        case Json::Type::Object: return j.size() != 0;
    }
    return false;
}

// how jinja prints a value with {{ }} (strings as is, None as "None")
std::string print(const Json & j) {
    if (j.is_string()) return j.as_string();
    if (j.is_null()) return "None";
    if (j.is_bool()) return j.as_bool() ? "True" : "False";
    return j.dump();
}

// The template's `default('', true)`: a falsey value prints as the default.
std::string text_or_empty(const Json & j) {
    if (j.is_null() || !truthy(j)) return "";
    return print(j);
}

// `value | tojson` (json.dumps with ensure_ascii=False)
std::string tojson(const Json & j) { return j.dump(); }

struct Qwen4Renderer {
    const Json & req;
    std::vector<Segment> segs;

    explicit Qwen4Renderer(const Json & request) : req(request) {}

    void add(std::string text, const bool special = true) {
        if (text.empty()) return;
        if (!segs.empty() && segs.back().special == special) {
            segs.back().text += text;
            return;
        }
        segs.push_back({std::move(text), special});
    }

    // The template's `render_content`: strings and text parts are the
    // request's text; image / video / audio placeholders are structure.
    std::vector<Segment> render_content(const Json * content) {
        std::vector<Segment> out;
        if (content == nullptr || content->is_null()) return out;
        if (content->is_string()) {
            out.push_back({content->as_string(), false});
            return out;
        }
        if (content->is_array()) {
            for (const Json & item : content->items()) {
                if (item.is_string()) {
                    out.push_back({item.as_string(), false});
                    continue;
                }
                if (!item.is_object()) {
                    raise("Unexpected content part type " + print(item) + ".");
                }
                const std::string type = item.get("type").is_string() ? item.get("type").as_string() : "";
                if (type == "text") {
                    out.push_back({text_or_empty(item.get("text")), false});
                } else if (type == "image" || type == "image_url") {
                    out.push_back({"<|vision_start|><|image_pad|><|vision_end|>", true});
                } else if (type == "video" || type == "video_url") {
                    out.push_back({"<|vision_start|><|video_pad|><|vision_end|>", true});
                } else if (type == "audio" || type == "audio_url") {
                    out.push_back({"<|audio_start|><|audio_pad|><|audio_end|>", true});
                } else {
                    raise("Unexpected content part type " + print(item.get("type")) + ".");
                }
            }
            return out;
        }
        // a mapping, number, bool: `content | tojson`
        out.push_back({tojson(*content), false});
        return out;
    }

    // Append the trimmed form of the segments, keeping each piece's flag.
    void add_trimmed(const std::vector<Segment> & segments) {
        const std::string all = join(segments);
        const std::string trimmed = trim(all);
        if (trimmed.empty()) return;
        const size_t start = all.find(trimmed);
        const size_t end = start + trimmed.size();
        size_t at = 0;
        for (const Segment & seg : segments) {
            const size_t b = at;
            const size_t e = at + seg.text.size();
            at = e;
            if (e <= start || b >= end) continue;
            const size_t from = b >= start ? 0 : start - b;
            const size_t to = e <= end ? seg.text.size() : end - b;
            add(seg.text.substr(from, to - from), seg.special);
        }
    }

    // The template's `render_reasoning`
    std::string render_reasoning(const Json * reasoning) {
        std::string out;
        if (reasoning == nullptr || reasoning->is_null()) return out;
        if (reasoning->is_string()) return reasoning->as_string();
        if (reasoning->is_array()) {
            for (const Json & item : reasoning->items()) {
                if (item.is_string()) {
                    out += item.as_string();
                } else if (item.is_object()) {
                    const Json & type = item.get("type");
                    if (type.is_null() || (type.is_string() && type.as_string() == "text")) {
                        out += text_or_empty(item.get("text"));
                    } else {
                        out += tojson(item);
                    }
                } else {
                    out += tojson(item);
                }
            }
            return out;
        }
        return tojson(*reasoning);
    }

    std::string render_tools(const Json & tools) {
        std::string out =
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const Json & tool : tools.items()) {
            if (!tool.is_object()) {
                raise("Unexpected tool spec " + print(tool) + ". Expected a function schema dict.");
            }
            const Json & fn = tool.get("function");
            if (tool.get("type").is_string() && tool.get("type").as_string() == "function" &&
                tool.has("function")) {
                out += tool.dump();
            } else if (tool.has("function")) {
                Json wrapped = Json::object_of({{"type", Json::string("function")}, {"function", fn}});
                out += wrapped.dump();
            } else {
                Json wrapped = Json::object_of({{"type", Json::string("function")}, {"function", tool}});
                out += wrapped.dump();
            }
            out += "\n";
        }
        out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
               "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
               "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
        return out;
    }

    void render_tool_calls(const Json & calls) {
        for (const Json & call : calls.items()) {
            std::string name;
            const Json * args = nullptr;
            if (call.get("function").is_object()) {
                const Json & fn = call.get("function");
                name = fn.has("name") ? print(fn.get("name")) : "";
                args = fn.find("arguments");
            } else {
                name = call.has("name") ? print(call.get("name")) : "";
                args = call.find("arguments");
            }
            // an OpenAI-style string of JSON arguments is parsed first (the
            // template itself takes a mapping only, #578)
            Json parsed;
            if (args != nullptr && args->is_string() && !trim(args->as_string()).empty()) {
                parsed = Json::parse(args->as_string());
                args = &parsed;
            }
            add("<tool_call>\n<function=");
            add(name, false);
            add(">\n");
            if (args != nullptr && args->is_object()) {
                for (const auto & [key, value] : args->members()) {
                    add("<parameter=");
                    add(key, false);
                    add(">\n");
                    add(value.is_string() ? value.as_string() : value.dump(), false);
                    add("\n</parameter>\n");
                }
            } else if (args != nullptr && !args->is_null() &&
                       (!args->is_string() || !trim(args->as_string()).empty())) {
                raise("Unexpected argument types. Expected dict.");
            }
            add("</function>\n</tool_call>");
        }
    }

    // The template's text-only tool-result ordering: consecutive tool messages
    // follow the assistant's tool_calls by tool_call_id when every id resolves
    // and every result is text.
    const std::vector<const Json *> ordered_messages(const std::vector<Json> & msgs) {
        std::vector<const Json *> ordered;
        std::vector<std::pair<const Json *, long>> pending;
        std::vector<std::string> call_ids;
        bool unresolved = false;
        const auto flush = [&] {
            if (!unresolved) {
                std::stable_sort(pending.begin(), pending.end(),
                                 [](const auto & a, const auto & b) { return a.second < b.second; });
            }
            for (const auto & [m, pos] : pending) {
                (void) pos;
                ordered.push_back(m);
            }
            pending.clear();
            unresolved = false;
        };
        for (const Json & m : msgs) {
            const std::string role = m.get("role").is_string() ? m.get("role").as_string() : "";
            if (role != "tool") {
                flush();
                if (role == "assistant") {
                    call_ids.clear();
                    const Json & calls = m.get("tool_calls");
                    if (calls.is_array()) {
                        for (const Json & c : calls.items()) {
                            if (c.is_object() && c.has("id") && !c.get("id").is_null()) {
                                call_ids.push_back(print(c.get("id")));
                            }
                        }
                    }
                }
                ordered.push_back(&m);
                continue;
            }
            const Json * content = m.find("content");
            if (content != nullptr && content->is_array()) {
                for (const Json & part : content->items()) {
                    if (!part.is_string() &&
                        (!part.is_object() || !part.get("type").is_string() ||
                         part.get("type").as_string() != "text")) {
                        unresolved = true;
                    }
                }
            } else if (content != nullptr && !content->is_null() && !content->is_string()) {
                unresolved = true;
            }
            long position = -1;
            if (const Json * cid = m.find("tool_call_id"); cid != nullptr && !cid->is_null()) {
                const std::string id = print(*cid);
                for (size_t i = 0; i < call_ids.size(); ++i) {
                    if (call_ids[i] == id) {
                        position = (long) i;
                        break;
                    }
                }
            }
            if (position < 0) unresolved = true;
            pending.emplace_back(&m, position);
        }
        flush();
        return ordered;
    }

    std::vector<Segment> run() {
        const Json & messages = req.get("messages");
        if (!messages.is_array()) {
            // the template iterates `messages`; a non-array is not iterable
            raise("messages is not an array.");
        }
        const std::vector<Json> & msgs = messages.items();

        // enable_thinking / reasoning_effort validation and the effort
        const Json * et = req.find("enable_thinking");
        if (et != nullptr && !et->is_null() && !et->is_bool()) {
            raise("Unexpected enable_thinking " + print(*et) + ". Expected true, false or none.");
        }
        const Json * re = req.find("reasoning_effort");
        const auto effort_value = [&](const Json * v) -> std::string {
            return v == nullptr || v->is_null() ? "" : v->as_string();
        };
        const std::string requested_effort = effort_value(re);
        if (re != nullptr && !re->is_null() &&
            (requested_effort != "xhigh" && requested_effort != "high" && requested_effort != "low" &&
             requested_effort != "off")) {
            raise("Unexpected reasoning effort " + print(*re) +
                  ". Supported efforts are xhigh, high, low and off.");
        }
        std::string effort;
        if (et == nullptr || et->is_null()) {
            effort = requested_effort.empty() ? "high" : requested_effort;
        } else if (et->as_bool()) {
            if (requested_effort == "off") {
                raise("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
            }
            effort = requested_effort.empty() ? "high" : requested_effort;
        } else {
            if (!requested_effort.empty() && requested_effort != "off") {
                raise("Conflicting thinking settings: enable_thinking=false with reasoning_effort=" +
                      requested_effort + ".");
            }
            effort = "off";
        }

        // preserve_thinking (default true)
        const Json * preserve = req.find("preserve_thinking");
        if (preserve != nullptr && !preserve->is_null() && !preserve->is_bool()) {
            raise("Unexpected preserve_thinking " + print(*preserve) + ". Expected true, false or none.");
        }
        const bool keep_thinking = preserve == nullptr || preserve->is_null() || preserve->as_bool();

        // the always-present reasoning-effort system turn
        add("<|im_start|>system\nReasoning effort is set to " + effort + ".");
        const Json & tools = req.get("tools");
        if (truthy(tools)) {
            add("\n\n");
            add(render_tools(tools));
        }
        add("<|im_end|>\n");

        const std::vector<const Json *> ordered = ordered_messages(msgs);
        long last_user = -1;
        if (!keep_thinking) {
            for (size_t i = 0; i < ordered.size(); ++i) {
                const Json & m = *ordered[i];
                if (m.get("role").is_string() && m.get("role").as_string() == "user") {
                    last_user = (long) i;
                }
            }
        }

        for (size_t k = 0; k < ordered.size(); ++k) {
            const Json & m = *ordered[k];
            std::string role = m.get("role").is_string() ? m.get("role").as_string() : "";
            if (role == "developer") role = "system";
            if (role == "system" || role == "user") {
                add("<|im_start|>" + role + "\n");
                const std::vector<Segment> content = render_content(m.find("content"));
                for (const Segment & s : content) add(s.text, s.special);
                add("<|im_end|>\n");
            } else if (role == "assistant") {
                std::string reasoning;
                if (keep_thinking || (long) k >= last_user) {
                    if (const Json * rc = m.find("reasoning_content"); rc != nullptr) {
                        reasoning = render_reasoning(rc);
                    } else if (const Json * r = m.find("reasoning"); r != nullptr) {
                        reasoning = render_reasoning(r);
                    }
                }
                reasoning = trim(reasoning);
                const std::vector<Segment> content = render_content(m.find("content"));
                add("<|im_start|>assistant\n<think>");
                add(reasoning, false);
                add("</think>");
                add_trimmed(content);
                const Json & calls = m.get("tool_calls");
                if (truthy(calls)) render_tool_calls(calls);
                add("<|im_end|>\n");
            } else if (role == "tool") {
                add("<|im_start|>tool\n");
                const std::vector<Segment> content = render_content(m.find("content"));
                for (const Segment & s : content) add(s.text, s.special);
                add("\n<|im_end|>\n");
            } else {
                raise("Unexpected message role " + print(m.get("role")) +
                      ". Supported roles are system, developer, user, assistant and tool.");
            }
        }

        if (truthy(req.get("add_generation_prompt"))) {
            add("<|im_start|>assistant\n<think>");
            if (effort == "off") add("</think>");
        }
        return segs;
    }
};

} // namespace

std::vector<Segment> render_chat_segments_qwen4(const Json & request) {
    Qwen4Renderer r{request};
    return r.run();
}

} // namespace omph::text
