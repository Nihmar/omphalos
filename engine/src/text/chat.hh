// The model's chat template as code (#150): the GGUF's Jinja template (Qwen
// ChatML with <think> blocks, tools and tool calls, vision placeholders),
// rendered byte for byte as jinja2 renders it in HF transformers. The second
// built-in template is Qwen Sharp (#392), the vendored
// engine/templates/qwen-sharp-v22.5.0.jinja reimplemented the same way
// (engine/src/text/chat_sharp.cc).
#pragma once

#include <string>
#include <vector>

#include "text/json.hh"

namespace omph::text {

class Tokenizer;

// The built-in chat templates: the GGUF's own, or the vendored Qwen Sharp.
// Original is Qwen3.8's template; a file whose template is the Qwen3.5 / 3.6
// one (Ornith, #497: no reasoning effort) renders as Qwen35 -
// resolve_chat_template picks it from the file's tokenizer.chat_template.
enum class ChatTemplate { Original, Sharp, Qwen35, Qwen4 };

// The requested template for this file (its tokenizer.chat_template): Original
// becomes Qwen35 when the file's template has no reasoning_effort (the Qwen3.8
// template's marker) and Qwen4 when it accepts the `off` effort (#573); Sharp,
// written for Qwen3.8's format, throws there.
ChatTemplate resolve_chat_template(ChatTemplate tpl, const std::string & file_template);

// A --chat-template value: "original" or "sharp" (anything else throws).
ChatTemplate chat_template_from_string(const std::string & name);
const char * chat_template_name(ChatTemplate tpl);

// A piece of a rendered prompt: the template's own text and special tokens
// (`special`), or a string the request supplied -- a message's text, its
// reasoning, a tool's definition or arguments (`special = false`). The
// distinction exists because a special token written literally inside a
// user's (or a tool result's, or a file's) text must stay text: tokenizing a
// whole prompt with special-token parsing turns `a <|im_end|> b` into a turn
// boundary, which is prompt injection through anything the engine does not
// control (#292). tokenize_chat joins the segments for one tokenizer call
// (#344), so the pre-tokenizer still sees a text ending in "." and the
// template's "\n" as one word, while the text stays text: the distinction
// covers the user-defined added tokens (<think>, <tool_call>, ...) too.
struct Segment {
    std::string text;
    bool special = true;  // the template's own structure: parse its special tokens
};

// request: an object with
//   messages               array of {role, content, reasoning_content?, tool_calls?}
//                          (content: a string, null, or an array of parts
//                          {type: text|image|video, text?, image?, image_url?, video?})
//   tools                  array of tool definitions (written with tojson)
//   add_generation_prompt  bool
//   enable_thinking        bool (missing: thinking on, the template's default)
//   reasoning_effort       "xhigh" (default) | "medium" | "low"
//   preserve_thinking      bool (missing: true)
//   add_vision_id          bool ("Picture N: " before each image)
// `tpl` selects the built-in template (Sharp takes the extra kwargs of
// engine/templates/README.md; unknown ones are ignored).
// Throws std::runtime_error with the template's own message where it raises.
std::string render_chat(const Json & request, ChatTemplate tpl = ChatTemplate::Original);

// The same rendering, split into structure and content (#292): the callers
// that tokenize a prompt tokenize each segment with its own flag (see
// tokenize_chat), so that the text of a message cannot inject a special token.
std::vector<Segment> render_chat_segments(const Json & request, ChatTemplate tpl = ChatTemplate::Original);

// The Sharp renderer (#392), behind render_chat_segments.
std::vector<Segment> render_chat_segments_sharp(const Json & request);

// The Qwen4 renderer (#573), behind render_chat_segments.
std::vector<Segment> render_chat_segments_qwen4(const Json & request);

// The segments' text, joined (what render_chat returns).
std::string join_segments(const std::vector<Segment> & segments);

// A chat prompt's token ids: the structure's segments with special-token
// parsing, the request-supplied ones without (#292).
std::vector<int32_t> tokenize_chat(const std::vector<Segment> & segments, const Tokenizer & tokenizer);

} // namespace omph::text
