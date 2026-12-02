//! The checkpoint's chat template, rendered directly (Phase 10.2).
//!
//! `tokenizer.chat_template` is a Qwen3-family ChatML template written in jinja. The llama.cpp
//! reference evaluates it with a several-thousand-line jinja engine; SuperNova serves one template,
//! so it renders these rules instead. That is safe only because the gate is differential: every rule
//! below names a case in `Docs/golden/chat/` whose bytes — produced by `Tools/chat-ref.cpp` running
//! the GGUF's own jinja — it reproduces, and `Tools/chat-check.py` compares the two.
//!
//! Names used below: `START` / `STOP` frame a turn, `THINK` / `END_THINK` the reasoning block,
//! `CALL` / `END_CALL` a tool call, `ANSWER` / `END_ANSWER` a tool result. All six are the
//! checkpoint's own special pieces (`sn tokens` lists them), which is what lets a rendered prompt
//! tokenise back to one id per marker.
//!
//! The rules, as the oracle states them:
//!
//! | rule | established by |
//! |---|---|
//! | a turn is `START {role}\n{content}STOP` followed by a newline | `01-user`, `16-no-generation-prompt` |
//! | `system` is legal only as `messages[0]`; a role outside system/user/assistant/tool raises | `17-system-not-first`, `r7-unknown-role` |
//! | tools present ⇒ the template's own `# Tools` system block, with the caller's system text appended inside it after two newlines | `04-tools`, `05-tools-and-system` |
//! | the generation prompt is `START assistant\n` + an open THINK; `enable_thinking:false` emits an empty pair instead | `01-user`, `08-thinking-off`, `09-thinking-kwargs` |
//! | an assistant turn renders a THINK pair if it has tool calls **or** it is the last turn of the loop; otherwise its reasoning is dropped | `10-reasoning-history`, `11-inline-think-history`, `06`, `r1-no-continue`, `p4-assist-empty` |
//! | the reasoning there is `reasoning_content`, else an inline THINK block split out of `content` | `p2`, `q1-inline-think-and-call` |
//! | a call is a CALL element holding one function element per name and one parameter element per argument, in the argument object's own key order | `06`, `q1` |
//! | consecutive `tool` turns merge into one `user` turn of ANSWER blocks | `06`, `07-parallel-tool-calls` |
//! | `continue_final_message` renders the last turn as an open assistant continuation (empty THINK pair, then content, then calls) and adds no generation prompt; without it a last user turn raises | `15`, `r2`, `r8`, `s2`, `r3` |
//! | no messages raises | `r6-empty-messages` |
//! | a tool schema is normalised to type/function/name/description/parameters, description defaulting to empty, dumped with `", "` / `": "` separators | `04`, `r5`, `q2` |
//! | an argument value renders as: string → itself, number → JSON, bool → `True`/`False`, null → `None`, object/array → spaced JSON | `q1` |
//!
//! The markers are built by [`marker`] / [`tag`] instead of being written out: they are the model's
//! control pieces, and text containing them reads as the end of a conversation to anything that
//! consumes this file as text — which is what ended a session during Phase 10.2.

use crate::json::Json;
use crate::{Error, Result};

/// The `START` / `STOP` family: a pipe-delimited marker, built rather than written.
pub fn marker(name: &str) -> String {
    let mut s = String::with_capacity(name.len() + 4);
    s.push('<');
    s.push('|');
    s.push_str(name);
    s.push('|');
    s.push('>');
    s
}

/// The `THINK` / `CALL` / `ANSWER` family: an XML-ish tag, built rather than written.
fn tag(name: &str) -> String {
    format!("<{name}>")
}

fn tag_end(name: &str) -> String {
    format!("</{name}>")
}

/// `<name=attr>`: how this template names the function and each parameter of a call.
fn tag_attr(name: &str, attr: &str) -> String {
    format!("<{name}={attr}>")
}

pub fn turn_start() -> String {
    marker("im_start")
}
pub fn turn_end() -> String {
    marker("im_end")
}

fn think() -> String {
    tag("think")
}
fn end_think() -> String {
    tag_end("think")
}
fn call() -> String {
    tag("tool_call")
}
fn end_call() -> String {
    tag_end("tool_call")
}
fn answer() -> String {
    tag("tool_response")
}
fn end_answer() -> String {
    tag_end("tool_response")
}

/// One conversation turn, as the OpenAI request carries it.
#[derive(Clone, Debug, Default)]
pub struct Msg {
    pub role: String,
    pub content: String,
    /// Kept separate because a client may send it that way; the template also finds it inline in
    /// `content` and splits it out (the `q1` case). Serving needs it back for `reasoning_content`.
    pub reasoning: Option<String>,
    pub calls: Vec<ToolCall>,
}

#[derive(Clone, Debug, Default)]
pub struct ToolCall {
    pub name: String,
    /// The `arguments` field as the client sent it: a JSON document in a string.
    pub arguments: String,
}

#[derive(Clone, Debug)]
pub enum Template {
    /// The checkpoint's template: the rules above.
    Native,
    /// The fallback used for a GGUF with no template: turns only, no thinking block, no tools block.
    Chatml,
}

#[derive(Clone, Debug)]
pub struct RenderOpts {
    pub template: Template,
    /// True by default, exactly as the checkpoint's template defaults it.
    pub enable_thinking: bool,
    pub add_generation_prompt: bool,
    pub continue_final: bool,
}

impl Default for RenderOpts {
    fn default() -> Self {
        RenderOpts {
            template: Template::Native,
            enable_thinking: true,
            add_generation_prompt: true,
            continue_final: false,
        }
    }
}

/// Why the template refused to render. Every one of these is an HTTP 400 in the server, with the
/// message as the `error.message` — the same shape llama.cpp returns for the same request.
/// The reference's own message for a message that has neither content nor tool_calls.
pub const MSG_WITHOUT_CONTENT: &str =
    "Failed to parse messages: Expected 'content' or 'tool_calls' \
 (ref: https://github.com/ggml-org/llama.cpp/issues/8367 & \
 https://github.com/ggml-org/llama.cpp/issues/12279)";

#[derive(Clone, Debug)]
pub enum ChatError {
    NoMessages,
    UnexpectedRole(String),
    SystemNotFirst,
    ContinueFinalWithoutAssistant,
    /// The `tools` array is not one the template can read. llama.cpp raises the same two cases with
    /// the same words, which is why the message text includes the offending entry.
    MissingToolType(String),
    UnsupportedToolType(String),
    ContinueFinalWithGeneration,
    ContinueFinalWithToolCalls,
    TwoFinalAssistants,
}

impl ChatError {
    pub fn message(&self) -> String {
        match self {
            ChatError::NoMessages => "No messages provided.".into(),
            ChatError::UnexpectedRole(r) => format!("Unexpected message role: {r}"),
            ChatError::SystemNotFirst => "system message must be the first message".into(),
            ChatError::ContinueFinalWithoutAssistant => {
                "continue_final_message requires a final assistant message".into()
            }
            ChatError::MissingToolType(t) => {
                format!("Failed to parse tools: Missing tool type: {t}")
            }
            ChatError::UnsupportedToolType(t) => {
                format!("Failed to parse tools: Unsupported tool type: {t}")
            }
            ChatError::ContinueFinalWithGeneration => {
                "Cannot set both add_generation_prompt and continue_final_message to true.".into()
            }
            ChatError::ContinueFinalWithToolCalls => {
                "Cannot continue an assistant message that contains tool calls.".into()
            }
            ChatError::TwoFinalAssistants => {
                "Cannot have 2 or more assistant messages at the end of the list.".into()
            }
        }
    }
}

fn text_of(m: &Json) -> String {
    match m.get("content") {
        Some(Json::Str(s)) => s.clone(),
        Some(Json::Null) | None => String::new(),
        // A content part list: the text of each part, concatenated (`12-typed-content`). Parts that
        // are not text are skipped here — image inputs are refused by the serve path, which has no
        // vision encoder.
        Some(Json::Arr(parts)) => parts
            .iter()
            .filter_map(|p| {
                if p.get("type").and_then(|t| t.as_str()) == Some("text") {
                    p.get("text").and_then(|t| t.as_str())
                } else {
                    None
                }
            })
            .collect::<String>(),
        Some(other) => other.dump(),
    }
}

/// Read `messages` (and `tools`) out of a request body. Kept separate from rendering so the serve
/// path, `sn chat`, and the tests all parse the same way.
pub fn messages_from_json(body: &Json) -> Result<Vec<Msg>> {
    let arr = body
        .get("messages")
        .and_then(|m| m.as_arr())
        .ok_or_else(|| Error::msg("chat: request has no messages array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for m in arr {
        let role = m
            .get("role")
            .and_then(|r| r.as_str())
            .unwrap_or_default()
            .to_string();
        let has_content = matches!(m.get("content"), Some(Json::Str(_)) | Some(Json::Arr(_)));
        let has_calls = m.get("tool_calls").and_then(|c| c.as_arr()).is_some();
        if role == "assistant" && !has_content && !has_calls {
            // The reference refuses it in the same words, with the same links (case 18).
            return Err(Error::msg(format!("chat: {}", MSG_WITHOUT_CONTENT)));
        }
        let mut msg = Msg {
            role,
            content: text_of(m),
            reasoning: m
                .get("reasoning_content")
                .and_then(|r| r.as_str())
                .map(|s| s.to_string()),
            ..Default::default()
        };
        if let Some(calls) = m.get("tool_calls").and_then(|c| c.as_arr()) {
            for c in calls {
                let f = c.get("function");
                msg.calls.push(ToolCall {
                    name: f
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                        .unwrap_or_default()
                        .to_string(),
                    arguments: match f.and_then(|f| f.get("arguments")) {
                        Some(Json::Str(s)) => s.clone(),
                        Some(Json::Obj(_)) | Some(Json::Null) | None => "{}".into(),
                        Some(other) => other.dump(),
                    },
                });
            }
        }
        out.push(msg);
    }
    Ok(out)
}

pub fn tools_from_json(body: &Json) -> Vec<Json> {
    match body.get("tools").and_then(|t| t.as_arr()) {
        Some(tools) => tools.to_vec(),
        None => Vec::new(),
    }
}

/// Request-level rendering options, read the way llama.cpp reads them — `enable_thinking` as a
/// top-level parameter or inside `chat_template_kwargs`, `continue_final_message` defaulting to the
/// state of `add_generation_prompt`.
pub fn opts_from_json(body: &Json) -> RenderOpts {
    let mut o = RenderOpts::default();
    let kwargs = body.get("chat_template_kwargs");
    for src in [Some(body), kwargs] {
        if let Some(v) = src
            .and_then(|s| s.get("enable_thinking"))
            .and_then(|v| v.as_bool())
        {
            o.enable_thinking = v;
        }
    }
    if let Some(v) = body.get("add_generation_prompt").and_then(|v| v.as_bool()) {
        o.add_generation_prompt = v;
    }
    // `continue_final_message` defaults to off, not to `!add_generation_prompt`: the reference server
    // reads it as null/false → off, true → on, and only the server's own `--prefill-assistant`
    // option turns it on implicitly (server-common.cpp:1594). The string form
    // ("reasoning_content", …) is a different continuation mode this build does not render yet.
    o.continue_final = match body.get("continue_final_message") {
        Some(Json::Bool(b)) => *b,
        _ => false,
    };
    o
}

/// The request-level checks the reference server makes before it renders anything. These are not
/// template rules — `render` accepts everything the template accepts — but they are what a client
/// sees back as a 400, in these exact words (server-common.cpp:1594-1616).
pub fn check_request(msgs: &[Msg], opts: &RenderOpts) -> std::result::Result<(), ChatError> {
    if opts.continue_final && opts.add_generation_prompt {
        return Err(ChatError::ContinueFinalWithGeneration);
    }
    if opts.continue_final
        && msgs
            .last()
            .map(|m| m.role == "assistant" && !m.calls.is_empty())
            == Some(true)
    {
        return Err(ChatError::ContinueFinalWithToolCalls);
    }
    if opts.continue_final
        && msgs.len() >= 2
        && msgs.last().map(|m| m.role.as_str()) == Some("assistant")
        && msgs[msgs.len() - 2].role == "assistant"
    {
        return Err(ChatError::TwoFinalAssistants);
    }
    Ok(())
}

/// Split an inline THINK block out of a message body, as the template does (`q1`).
fn split_think(content: &str) -> (String, String) {
    let open = think();
    let close = end_think();
    match content.find(&open).and_then(|s| {
        content[s + open.len()..]
            .find(&close)
            .map(|e| (s, s + open.len(), s + open.len() + e))
    }) {
        Some((a, b, c)) => (
            content[b..c].trim_matches('\n').to_string(),
            format!("{}{}", &content[..a], &content[c + close.len()..])
                .trim_start_matches('\n')
                .to_string(),
        ),
        None => (String::new(), content.to_string()),
    }
}

/// The tools schema block the template puts in place of a system turn. This text is the template's,
/// reproduced byte for byte from the `04-tools` oracle output; `esc.py` prints it inert.
fn tools_block(tools: &[Json], system_text: &str) -> String {
    let mut s = String::new();
    s.push_str("# Tools\n\nYou have access to the following functions:\n\n");
    s.push_str(&tag("tools"));
    s.push('\n');
    for t in tools {
        let f = t.get("function").cloned().unwrap_or(Json::Null);
        let empty = Json::Str(String::new());
        let norm = Json::Obj(vec![
            ("type".to_string(), Json::Str("function".into())),
            (
                "function".to_string(),
                Json::Obj(vec![
                    (
                        "name".to_string(),
                        f.get("name").cloned().unwrap_or(empty.clone()),
                    ),
                    (
                        "description".to_string(),
                        f.get("description").cloned().unwrap_or(empty),
                    ),
                    (
                        "parameters".to_string(),
                        f.get("parameters")
                            .cloned()
                            .unwrap_or(Json::Obj(Vec::new())),
                    ),
                ]),
            ),
        ]);
        s.push_str(&norm.dump_spaced());
        s.push('\n');
    }
    s.push_str(&tag_end("tools"));
    s.push_str("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n");
    s.push_str(&call());
    s.push('\n');
    s.push_str(&tag_attr("function", "example_function_name"));
    s.push('\n');
    s.push_str(&tag_attr("parameter", "example_parameter_1"));
    s.push_str("\nvalue_1\n");
    s.push_str(&tag_end("parameter"));
    s.push('\n');
    s.push_str(&tag_attr("parameter", "example_parameter_2"));
    s.push_str("\nThis is the value for the second parameter\nthat can span\nmultiple lines\n");
    s.push_str(&tag_end("parameter"));
    s.push('\n');
    s.push_str(&tag_end("function"));
    s.push('\n');
    s.push_str(&end_call());
    s.push_str("\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within ");
    s.push_str(&call());
    s.push_str(&end_call());
    s.push_str(
        " XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>",
    );
    if !system_text.is_empty() {
        s.push_str("\n\n");
        s.push_str(system_text);
    }
    s
}

/// A tool call, as the template writes one (`06`, `q1`).
fn render_call(tc: &ToolCall) -> String {
    let mut s = String::new();
    s.push_str(&call());
    s.push('\n');
    s.push_str(&tag_attr("function", &tc.name));
    s.push('\n');
    if let Ok(Json::Obj(args)) = Json::parse(&tc.arguments) {
        for (k, v) in args.iter() {
            s.push_str(&tag_attr("parameter", k));
            s.push('\n');
            s.push_str(&render_value(v));
            s.push('\n');
            s.push_str(&tag_end("parameter"));
            s.push('\n');
        }
    }
    s.push_str(&tag_end("function"));
    s.push('\n');
    s.push_str(&end_call());
    s
}

/// Values inside a tool call, as the template writes them (the `q1` case): booleans come out
/// Python-style, collections as spaced JSON, strings verbatim.
fn render_value(v: &Json) -> String {
    match v {
        Json::Str(s) => s.clone(),
        Json::Bool(true) => "True".into(),
        Json::Bool(false) => "False".into(),
        Json::Null => "None".into(),
        Json::Num(_) => v.dump(),
        Json::Arr(_) | Json::Obj(_) => v.dump_spaced(),
    }
}

fn frame(out: &mut String, role: &str, body: &str) {
    out.push_str(&turn_start());
    out.push_str(role);
    out.push('\n');
    out.push_str(body);
    out.push_str(&turn_end());
    out.push('\n');
}

/// An assistant turn that gets a THINK pair: one with calls, or the last turn of the loop
/// (`24-last-assistant-no-continue`). The body after the pair is the same in every case: the
/// content, and then the calls and `STOP` only if the turn is complete (`28-continue-with-calls`
/// stops at the content — the model writes the reasoning and the calls themselves).
fn thinking_frame(out: &mut String, m: &Msg, closed: bool) {
    let (inline, content) = split_think(&m.content);
    let reasoning = m.reasoning.clone().unwrap_or(inline);
    out.push_str(&turn_start());
    out.push_str("assistant\n");
    out.push_str(&think());
    out.push('\n');
    out.push_str(&reasoning);
    out.push('\n');
    out.push_str(&end_think());
    out.push_str("\n\n");
    out.push_str(&content);
    if !closed {
        return;
    }
    // The blank line between content and calls exists only when there are calls to separate; with
    // none, the turn closes straight after the content (`24-last-assistant-no-continue`).
    if !m.calls.is_empty() {
        if !content.is_empty() {
            out.push_str("\n\n");
        }
        for (n, tc) in m.calls.iter().enumerate() {
            if n > 0 {
                // Parallel calls are separated by a newline; the last one runs into `STOP` (`07`).
                out.push('\n');
            }
            out.push_str(&render_call(tc));
        }
    }
    out.push_str(&turn_end());
    out.push('\n');
}

/// A history turn with no reasoning block (the `10-reasoning-history` case): its content, with an
/// inline THINK block stripped out of it, and nothing else.
fn plain_assistant_frame(out: &mut String, m: &Msg) {
    let (_, content) = split_think(&m.content);
    frame(out, "assistant", &content);
}

pub fn render(
    msgs: &[Msg],
    tools: &[Json],
    opts: &RenderOpts,
) -> std::result::Result<String, ChatError> {
    if msgs.is_empty() {
        return Err(ChatError::NoMessages);
    }
    for m in msgs {
        match m.role.as_str() {
            "system" | "user" | "assistant" | "tool" => {}
            other => return Err(ChatError::UnexpectedRole(other.to_string())),
        }
    }
    if msgs.iter().skip(1).any(|m| m.role == "system") {
        return Err(ChatError::SystemNotFirst);
    }
    // Only the OpenAI function shape is accepted (the `29-tools-unnormalised` case): a tool without
    // a `type`, or with a type other than "function", is a request error rather than something to
    // guess at.
    for t in tools {
        match t.get("type").and_then(|v| v.as_str()) {
            None => return Err(ChatError::MissingToolType(t.dump())),
            Some("function") => {}
            Some(_) => return Err(ChatError::UnsupportedToolType(t.dump())),
        }
    }
    // With continue_final the last turn is rendered apart from the loop, so the template's own
    // "last turn" test — the one that decides whether a THINK pair is emitted — stops one earlier.
    // Excluding it can leave nothing to loop over, which is the r3 case's "No messages provided."
    if opts.continue_final && msgs.len() < 2 {
        return Err(ChatError::NoMessages);
    }
    let last_loop = if opts.continue_final {
        msgs.len() - 2
    } else {
        msgs.len() - 1
    };

    let mut out = String::new();
    let mut i = 0;
    let chatml = matches!(opts.template, Template::Chatml);
    if chatml {
        // The fallback for a GGUF with no template of its own: turns, and nothing that belongs to
        // this checkpoint's vocabulary — no thinking block, no tools block.
        for m in msgs {
            frame(&mut out, &m.role, &m.content);
        }
        if opts.add_generation_prompt && !opts.continue_final {
            out.push_str(&turn_start());
            out.push_str("assistant\n");
        }
        return Ok(out);
    }
    if !tools.is_empty() {
        let system = if msgs[0].role == "system" {
            i = 1;
            &msgs[0].content
        } else {
            ""
        };
        frame(&mut out, "system", &tools_block(tools, system));
    } else if msgs[0].role == "system" {
        frame(&mut out, "system", &msgs[0].content);
        i = 1;
    }

    while i < msgs.len() {
        let m = &msgs[i];
        let continued = opts.continue_final && i == msgs.len() - 1;
        match m.role.as_str() {
            "user" if continued => thinking_frame(&mut out, m, false),
            "user" => frame(&mut out, "user", &m.content),
            "tool" => {
                let start = i;
                let mut body = String::new();
                while i < msgs.len() && msgs[i].role == "tool" {
                    if i > start {
                        // More than one result: one block per call, separated by a newline (`07`).
                        body.push('\n');
                    }
                    body.push_str(&answer());
                    body.push('\n');
                    body.push_str(&msgs[i].content);
                    body.push('\n');
                    body.push_str(&end_answer());
                    i += 1;
                }
                frame(&mut out, "user", &body);
                continue;
            }
            "assistant" => {
                if continued || i == last_loop || !m.calls.is_empty() {
                    thinking_frame(&mut out, m, !continued);
                } else {
                    plain_assistant_frame(&mut out, m);
                }
            }
            _ => {}
        }
        i += 1;
    }

    // The generation prompt: the turn opened as an assistant frame, then either an open THINK block
    // for the model to fill in, or the empty pair when thinking is off. Nothing closes it, and no
    // call or content follows — the model writes all of that.
    if opts.add_generation_prompt && !opts.continue_final {
        out.push_str(&turn_start());
        out.push_str("assistant\n");
        out.push_str(&think());
        out.push('\n');
        if !opts.enable_thinking {
            out.push('\n');
            out.push_str(&end_think());
            out.push_str("\n\n");
        }
    }
    Ok(out)
}

/// Render a whole request body (what `POST /apply-template` and `sn chat --render` do).
pub fn render_request(body: &Json) -> Result<String> {
    let msgs = messages_from_json(body)?;
    let tools = tools_from_json(body);
    let opts = opts_from_json(body);
    check_request(&msgs, &opts).map_err(|e| Error::msg(format!("chat: {}", e.message())))?;
    render(&msgs, &tools, &opts).map_err(|e| Error::msg(format!("chat: {}", e.message())))
}

/// [`render_request`] with the generation opener suppressed: the conversation as it stands, without
/// the token(s) that invite the model to answer. Returns `None` when suppressing changes nothing
/// (`add_generation_prompt` was already off, or `continue_final_message` makes the prompt the
/// conversation).
///
/// The point is a *cache boundary*. A conversation with the opener is what this turn is prompted with;
/// the same conversation without it is what every longer conversation in this session begins with. So
/// its token count is the only length in the middle of a turn that the next turn is guaranteed to
/// share — and for a hybrid cache, a length that the next request can be relied on to agree with is
/// exactly what a state snapshot has to be taken at.
pub fn render_conversation(body: &Json) -> Result<Option<String>> {
    let msgs = messages_from_json(body)?;
    let tools = tools_from_json(body);
    let mut opts = opts_from_json(body);
    if !opts.add_generation_prompt || opts.continue_final {
        return Ok(None);
    }
    opts.add_generation_prompt = false;
    render(&msgs, &tools, &opts)
        .map(Some)
        .map_err(|e| Error::msg(format!("chat: {}", e.message())))
}

/// An optional `stop` list, checked against the detokenised output by the serve path.
pub fn stop_sequences(body: &Json) -> Vec<String> {
    match body.get("stop") {
        Some(Json::Str(s)) => vec![s.clone()],
        Some(Json::Arr(items)) => items
            .iter()
            .filter_map(|s| s.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}

/// The turn-closing markers every completion stops at, whether or not the caller asked (Phase 10.4):
/// `STOP` first, then any special piece the caller lists in `stop`.
pub fn stop_ids(vocab_specials: &[String], extra: &[String]) -> Vec<String> {
    let mut out = vec![turn_end()];
    for s in extra {
        if vocab_specials.iter().any(|p| p == s) && !out.contains(s) {
            out.push(s.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> Msg {
        Msg {
            role: role.into(),
            content: content.into(),
            ..Default::default()
        }
    }

    #[test]
    fn one_turn_then_the_generation_prompt() {
        let p = render(&[msg("user", "Hi")], &[], &RenderOpts::default()).unwrap();
        assert_eq!(
            p,
            format!(
                "{}user\nHi{}\n{}assistant\n{}\n",
                turn_start(),
                turn_end(),
                turn_start(),
                think()
            )
        );
    }

    #[test]
    fn thinking_off_emits_the_empty_pair() {
        let o = RenderOpts {
            enable_thinking: false,
            ..Default::default()
        };
        let p = render(&[msg("user", "Hi")], &[], &o).unwrap();
        assert!(p.ends_with(&format!(
            "{}assistant\n{}\n\n{}\n\n",
            turn_start(),
            think(),
            end_think()
        )));
    }

    #[test]
    fn the_request_flags_are_read_the_way_llama_cpp_reads_them() {
        let b = Json::parse(r#"{"messages":[],"chat_template_kwargs":{"enable_thinking":false}}"#)
            .unwrap();
        assert!(!opts_from_json(&b).enable_thinking);
        let b = Json::parse(r#"{"messages":[],"add_generation_prompt":false}"#).unwrap();
        let o = opts_from_json(&b);
        assert!(!o.add_generation_prompt && !o.continue_final);
        // A continuation has to be asked for, as the reference server reads it.
        let b = Json::parse(r#"{"messages":[],"continue_final_message":true}"#).unwrap();
        assert!(opts_from_json(&b).continue_final);
    }

    #[test]
    fn roles_are_checked() {
        let e = render(
            &[msg("user", "a"), msg("system", "b")],
            &[],
            &Default::default(),
        )
        .unwrap_err();
        assert!(matches!(e, ChatError::SystemNotFirst));
        let e = render(&[msg("function", "x")], &[], &Default::default()).unwrap_err();
        assert!(matches!(e, ChatError::UnexpectedRole(r) if r == "function"));
        let e = render(&[], &[], &Default::default()).unwrap_err();
        assert!(matches!(e, ChatError::NoMessages));
    }

    #[test]
    fn an_inline_think_block_is_split_out_of_content() {
        let t = format!("{}why{}answer", think(), end_think());
        assert_eq!(split_think(&t), ("why".into(), "answer".into()));
        assert_eq!(split_think("answer"), ("".into(), "answer".into()));
        let open = format!("a {}x", think());
        assert_eq!(split_think(&open), ("".into(), open.clone()));
    }

    #[test]
    fn argument_values_render_as_the_template_renders_them() {
        let v = Json::parse(r#"{"s":"multi\nline","n":5,"b":true,"o":{"k":"v"},"a":[1,2],"e":""}"#)
            .unwrap();
        let got: Vec<(String, String)> = v
            .as_obj()
            .unwrap()
            .iter()
            .map(|(k, val)| (k.clone(), render_value(val)))
            .collect();
        assert_eq!(
            got,
            vec![
                ("s".into(), "multi\nline".into()),
                ("n".into(), "5".into()),
                ("b".into(), "True".into()),
                ("o".into(), r#"{"k": "v"}"#.into()),
                ("a".into(), "[1, 2]".into()),
                ("e".into(), String::new()),
            ]
        );
    }

    #[test]
    fn a_tool_turn_becomes_one_user_frame_of_answers() {
        // The same shape the `06-tool-call-round-trip` oracle case renders: an assistant turn with a
        // call keeps its THINK pair because it has calls (it is not the last turn), and the two
        // tool results belong to one user turn.
        let msgs = vec![
            msg("user", "weather?"),
            Msg {
                role: "assistant".into(),
                calls: vec![ToolCall {
                    name: "get_weather".into(),
                    arguments: r#"{"location":"Paris"}"#.into(),
                }],
                ..Default::default()
            },
            Msg {
                role: "tool".into(),
                content: "18".into(),
                ..Default::default()
            },
            Msg {
                role: "tool".into(),
                content: "21".into(),
                ..Default::default()
            },
        ];
        let p = render(&msgs, &[], &RenderOpts::default()).unwrap();
        let expect = format!(
            concat!(
                "{s}user\nweather?{e}\n",
                "{s}assistant\n{t}\n\n{et}\n\n",
                "{c}\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n",
                "</function>\n{ec}{e}\n",
                "{s}user\n{a}\n18\n{ea}\n{a}\n21\n{ea}{e}\n",
                "{s}assistant\n{t}\n"
            ),
            s = turn_start(),
            e = turn_end(),
            t = think(),
            et = end_think(),
            c = call(),
            ec = end_call(),
            a = answer(),
            ea = end_answer(),
        );
        assert_eq!(p, expect);
    }
}

// ---------------------------------------------------------------------------
// Reading a reply back (Phase 10.5)
//
// `render` turns messages into the prompt. This is the other half: the model's completion, in the
// same framing, back into the fields the OpenAI response object has — `content`, `reasoning_content`
// and `tool_calls`. It is written as the exact inverse of `render_call`/`thinking_frame` above, so
// "what we render is what we parse" holds by construction rather than by agreement between two
// files. The tags are built by `think()`/`call()`/... for the same reason they are built on the way
// out: they are control tokens, and writing them out in source has already ended one session.
//
// The Python-literal reader (`py_to_json`) exists because `render_value` writes Python: `True`,
// `None`, `{'k': 'v'}`, `[1, 2]`. A tool call whose `arguments` is not valid JSON is worse than a
// missing call — every client parses that field — so the conversion is part of the contract, not a
// nicety.
// ---------------------------------------------------------------------------

/// One assistant completion, split the way the response object wants it.
#[derive(Clone, Debug, Default)]
pub struct Reply {
    /// What to show the user: everything outside the thinking block and the call blocks.
    pub content: String,
    /// `reasoning_content` — present (`Some`) only when the completion actually opened a think block.
    pub reasoning: Option<String>,
    /// The calls, in the order the model made them, with `arguments` as JSON text.
    pub calls: Vec<ToolCall>,
}

impl Reply {
    /// Whether the turn ended in calls, which is what `finish_reason: "tool_calls"` is decided on.
    pub fn has_calls(&self) -> bool {
        !self.calls.is_empty()
    }
}

/// Every marker the completion can be interrupted by. The streaming splitter holds back a tail that
/// is a prefix of one of these, so a half-seen tag never reaches the client as content.
fn reply_markers() -> Vec<String> {
    let mut v = vec![
        think(),
        end_think(),
        call(),
        end_call(),
        tag("function"),
        tag_end("function"),
        tag("parameter"),
        tag_end("parameter"),
    ];
    // The `<function=NAME>` and `<parameter=k>` forms: the fixed part is what a partial tag can be.
    v.push("<function=".to_string());
    v.push("<parameter=".to_string());
    v.sort();
    v
}

/// Split a completion into its thinking block, its calls, and its prose.
///
/// Rules, each matching what `render` writes:
///
/// * a think block is reasoning whether or not it is closed — a completion truncated mid-thought has
///   reasoning and no content, which is the honest reading and never shows the client its reasoning as
///   an answer;
/// * a call block, open or closed, is a call: a name is enough to report one, and a client that gets
///   `finish_reason: "tool_calls"` must find the call there;
/// * an **orphan closing** think tag opens a block too. This checkpoint carries `<think>` and its close
///   as control tokens (248068 / 248069 — `sn tokens`), and a model that opens its thinking with the
///   *token* leaves nothing behind for a detokeniser that drops specials: the body arrives with no
///   opener and a bare close at the end of it. The close means what the opener would have.
/// * everything else is content, with the block spans and any leftover framing tag cut out of it.
pub fn parse_reply(text: &str) -> Reply {
    let mut r = Reply::default();
    let open = think();
    let close = end_think();
    let mut rest = text.to_string();
    if let Some(a) = rest.find(&open) {
        let after = &rest[a + open.len()..];
        match after.find(&close) {
            Some(e) => {
                r.reasoning = Some(after[..e].trim_matches('\n').to_string());
                rest = format!("{}{}", &rest[..a], &after[e + close.len()..]);
            }
            None => {
                r.reasoning = Some(after.trim_matches('\n').to_string());
                rest = rest[..a].to_string();
            }
        }
    }
    // The orphan close, measured only when no opener answered.
    if r.reasoning.is_none() {
        if let Some(e) = rest.find(&close) {
            r.reasoning = Some(rest[..e].trim_matches('\n').to_string());
            rest = rest[e + close.len()..].to_string();
        }
    }
    // The calls, in order. Each block is `<call-tag>\n<function=NAME>\n(<parameter=k>\nv\n</parameter>\n)*\n</function>\n<end-call-tag>`,
    // and the parser accepts it truncated anywhere after the name.
    let mut prose = String::new();
    let blocks = call_blocks(&rest);
    let mut at = 0usize;
    for b in &blocks {
        prose.push_str(&rest[at..b.start]);
        r.calls.push(parse_call(&rest[b.body_start..b.end]));
        at = b.end;
    }
    prose.push_str(&rest[at..]);
    strip_framing(&mut prose);
    r.content = prose.trim_matches('\n').to_string();
    r
}

/// One call block inside a completion, as byte ranges of the text it was found in.
struct CallBlock {
    /// Where the `<call>` marker starts.
    start: usize,
    /// Where the block's body starts (after the marker) and where it ends (after the closing marker,
    /// or at the end of the text when the completion has not written one yet).
    body_start: usize,
    end: usize,
    /// Whether the completion closed this block. A streamed call whose block is still open cannot be
    /// projected to a finished JSON object — see `arguments_prefix`.
    closed: bool,
}

/// Every call block in `text`, in order. One scanner for both readers: `parse_reply` (the
/// authoritative parse) and `ReplyStream` (which needs the raw block to project it).
fn call_blocks(text: &str) -> Vec<CallBlock> {
    let (c, ec) = (call(), end_call());
    let mut out = Vec::new();
    let mut at = 0usize;
    while let Some(rel) = text[at..].find(&c) {
        let start = at + rel;
        let body_start = start + c.len();
        let (end, closed) = match text[body_start..].find(&ec) {
            Some(e) => (body_start + e + ec.len(), true),
            None => (text.len(), false),
        };
        out.push(CallBlock { start, body_start, end, closed });
        at = end;
    }
    out
}

/// Remove framing tags that survived the split. A model that writes half a block (`</function>` with
/// no call, a stray close) otherwise puts a control token into the answer a user reads, and a client
/// that renders `content` verbatim has to show it.
fn strip_framing(text: &mut String) {
    for t in [
        think(),
        end_think(),
        call(),
        end_call(),
        tag("function"),
        tag_end("function"),
        tag("parameter"),
        tag_end("parameter"),
    ] {
        while let Some(p) = text.find(&t) {
            text.replace_range(p..p + t.len(), "");
        }
    }
}

/// One call block read far enough to be rendered two ways: the name, the arguments the completion has
/// finished writing, and the parameter it is still in the middle of.
type CallParts = (String, Vec<(String, Json)>, Option<(String, String)>);

/// A call block, truncated or not, as the one `ToolCall` it describes: the authoritative reading,
/// which folds an unfinished parameter into the values rather than holding it back.
fn parse_call(block: &str) -> ToolCall {
    let (name, mut args, tail) = call_parts(block);
    if let Some((k, v)) = tail {
        // A parameter the completion never closed: take what is there rather than dropping it.
        args.push((k, py_to_json(&v)));
    }
    ToolCall { name, arguments: Json::Obj(args).dump() }
}

/// The name of a call, but only once its tag has been terminated (`>` or a newline). `call_parts`
/// answers with the longest name visible so far, which is what a final parse needs and what an
/// incremental announcement must not send.
fn complete_name(block: &str) -> Option<String> {
    let f = "<function=";
    let a = block.find(f)? + f.len();
    let rest = &block[a..];
    let end = rest.find(['>', '\n'])?;
    Some(rest[..end].trim().to_string())
}

/// The pieces of a call block, truncated or not: the name, the arguments the completion has finished
/// writing, and the parameter it is still in the middle of (its key and raw text).
///
/// The unfinished parameter is kept separate on purpose. Folding it into the values — which is what
/// `parse_call` does, because a truncated call still has to be reported — produces a JSON object that
/// is *not* a prefix of the object the finished call will have, and a stream cannot take a byte back.
/// `arguments_prefix` is the other reading of the same parts.
fn call_parts(block: &str) -> CallParts {
    let f_open = "<function=".to_string();
    let name = match block.find(&f_open) {
        Some(a) => {
            let after = &block[a + f_open.len()..];
            after.split(['>', '\n']).next().unwrap_or("").trim().to_string()
        }
        None => String::new(),
    };
    // The renderer writes the attribute form (`<parameter=key>`), so that is what is searched for.
    let (p_open, p_close) = ("<parameter=".to_string(), tag_end("parameter"));
    let mut at = 0usize;
    let mut args: Vec<(String, Json)> = Vec::new();
    let mut tail = None;
    while let Some(rel) = block[at..].find(&p_open) {
        let start = at + rel;
        let head = &block[start + p_open.len()..];
        let Some(gt) = head.find('>') else { break };
        let key = head[..gt].trim().to_string();
        let body = &head[gt + 1..];
        let Some(rel_end) = body.find(&p_close) else {
            if !body.trim().is_empty() {
                tail = Some((key, body.trim().to_string()));
            }
            break;
        };
        args.push((key, py_to_json(body[..rel_end].trim())));
        at = start + p_open.len() + gt + 1 + rel_end + p_close.len();
    }
    (name, args, tail)
}

/// The arguments of a possibly-unfinished call, spelled as a **prefix** of the JSON the finished call
/// will have. Not the same as `parse_call`'s answer, and the difference is the whole point:
///
/// * `{"a":"1"}` is not a prefix of `{"a":"1","b":"2"}` — the closing brace moves. So the brace is
///   only written once the block is closed, and everything before it streams.
/// * a value that has begun with a quote is committed to being a string, so its text written so far —
///   with the closing quote left off — *is* a prefix: `"Osl` is a prefix of `"Oslo"`. This is what
///   makes a long argument (a query, a patch, a URL) arrive while it is written instead of in one
///   block at the end.
/// * a value that has not begun with a quote is not committed to anything — `4` may still become `42`,
///   `4.5` or the string `"4 files"` — so it is held until its tag closes.
fn arguments_prefix(parts: &[(String, Json)], tail: Option<(&str, &str)>, closed: bool) -> String {
    let mut out = String::from("{");
    let mut first = true;
    let comma = |out: &mut String, first: &mut bool| {
        if !*first {
            out.push(',');
        }
        *first = false;
    };
    for (k, v) in parts {
        comma(&mut out, &mut first);
        out.push_str(&Json::Str(k.clone()).dump());
        out.push(':');
        out.push_str(&v.dump());
    }
    if let Some((k, raw)) = tail {
        // A key whose value has not committed to a form is not a prefix either: the pair may yet
        // disappear entirely (an empty value is dropped by the parse).
        if let Some(text) = projected_value(raw) {
            comma(&mut out, &mut first);
            out.push_str(&Json::Str(k.to_string()).dump());
            out.push(':');
            out.push_str(&text);
        }
    } else if closed {
        out.push('}');
    }
    out
}

/// The prefix of the JSON a value that is still being written will have, or `None` while it has not
/// committed to a form. A value commits as soon as it cannot become anything but a string:
///
/// * it opened with a quote — then the text written so far, with the closing quote left off, is the
///   prefix (`"Osl` of `"Oslo"`);
/// * or it spells something no literal can start with (`Osl`, `4 files`, `/tmp/x`) — then the parse
///   will produce that text as a string, so `"Osl` is the prefix and it streams;
/// * otherwise it is held: `4` may become `42`, `Tru` may become `True`, `{'a': 1}` may become a
///   container, and all three are spelled differently from a string.
fn projected_value(raw: &str) -> Option<String> {
    let t = raw.trim();
    let q = t.chars().next()?;
    if q == '\'' || q == '"' {
        let esc = Json::Str(unescape_py(&t[q.len_utf8()..])).dump();
        // `"…"` minus the closing quote: the longest prefix that is still valid by construction.
        return Some(esc[..esc.len() - 1].to_string());
    }
    if still_ambiguous_literal(t) {
        return None;
    }
    // Exactly what the parse will do to this text — `Json::Str(text)` — minus the closing quote.
    let esc = Json::Str(t.to_string()).dump();
    Some(esc[..esc.len() - 1].to_string())
}

/// Whether text written so far could still turn into something other than a string. Every answer here
/// only decides how much is *held*, never what is claimed, so erring towards `true` is safe.
fn still_ambiguous_literal(t: &str) -> bool {
    if t.is_empty() {
        return true;
    }
    let b0 = t.chars().next().expect("non-empty");
    if b0 == '{' || b0 == '[' {
        // A container, or a string that happens to start with a brace.
        return true;
    }
    // The keywords `py_to_json` swaps and the ones its JSON fallback parses.
    if ["True", "False", "None", "null", "true", "false", "null"]
        .iter()
        .any(|k| k.starts_with(t))
    {
        return true;
    }
    // A number, or the beginning of one.
    t.chars().all(|c| c.is_ascii_digit() || matches!(c, '+' | '-' | '.' | 'e' | 'E'))
}

/// The inverse of `render_value`'s string escaping: the few escapes Python and JSON agree on.
pub(crate) fn unescape_py(inner: &str) -> String {
    let mut out = String::new();
    let mut it = inner.chars();
    while let Some(ch) = it.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('\'') => out.push('\''),
            Some('"') => out.push('"'),
            Some('\\') => out.push('\\'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

/// The inverse of `render_value`: Python-style literal text to a JSON value. Anything unrecognised
/// stays a string, because dropping an argument is worse than over-quoting it.
pub fn py_to_json(s: &str) -> Json {
    let t = s.trim();
    if t.is_empty() {
        return Json::Str(String::new());
    }
    match t {
        "True" => return Json::Bool(true),
        "False" => return Json::Bool(false),
        "None" | "null" => return Json::Null,
        _ => {}
    }
    let b = t.as_bytes();
    match (b[0], b[b.len() - 1]) {
        (b'\'' | b'"', q) if q == b[0] && t.len() >= 2 => {
            // A quoted string: unescape the few escapes Python and JSON agree on.
            return Json::Str(unescape_py(&t[1..t.len() - 1]));
        }
        (b'{', b'}') | (b'[', b']') => {
            // A dict or list. The JSON parser handles a Python-literal body *except* for the
            // keywords and single quotes, so try JSON first, then a light normalisation.
            if let Ok(j) = Json::parse(t) {
                return j;
            }
            return py_container(t);
        }
        _ => {}
    }
    if t.parse::<i64>().is_ok() {
        return Json::Num(t.parse::<i64>().unwrap() as f64);
    }
    if let Ok(f) = t.parse::<f64>() {
        return Json::Num(f);
    }
    Json::Str(t.to_string())
}

/// A `{...}` / `[...]` body the JSON parser refused — i.e. it spells its literals in Python.
/// Outside quotes: single-quoted strings are re-quoted for JSON, and `True` / `False` / `None`
/// become their JSON spellings at a word boundary. Inside quotes nothing changes, so a string value
/// that happens to contain the word `True` survives.
fn py_container(t: &str) -> Json {
    let cs: Vec<char> = t.chars().collect();
    let wordish = |c: char| c.is_alphanumeric() || c == '_';
    let mut out = String::with_capacity(t.len());
    let mut quote: Option<char> = None;
    let mut i = 0usize;
    while i < cs.len() {
        let ch = cs[i];
        if let Some(q) = quote {
            if ch == '\\' {
                let n = cs.get(i + 1).copied().unwrap_or('\\');
                if q == '\'' && n == '\'' {
                    // Python's `\'` inside a single-quoted string is just a quote; JSON needs none of it.
                    out.push('\'');
                } else {
                    out.push('\\');
                    out.push(n);
                }
                i += 2;
                continue;
            }
            if ch == q {
                quote = None;
                out.push('"');
            } else if ch == '"' {
                out.push_str("\\\"");
            } else {
                out.push(ch);
            }
            i += 1;
            continue;
        }
        if ch == '\'' || ch == '"' {
            quote = Some(ch);
            out.push('"');
            i += 1;
            continue;
        }
        if i == 0 || !wordish(cs[i - 1]) {
            let hit = [("True", "true", 4usize), ("False", "false", 5), ("None", "null", 4)]
                .into_iter()
                .find(|(w, _, n)| {
                    i + *n <= cs.len()
                        && cs[i..i + *n].iter().copied().eq(w.chars())
                        && !cs.get(i + *n).is_some_and(|c| wordish(*c))
                });
            if let Some((_, j, n)) = hit {
                out.push_str(j);
                i += n;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }
    match Json::parse(&out) {
        Ok(j) => j,
        // Something we cannot read stays a string: an over-quoted argument beats a missing one.
        Err(_) => Json::Str(t.to_string()),
    }
}

/// The streaming half: the same split, applied to a completion as it grows.
///
/// It re-reads the text it has seen on every push and emits only what it has not emitted before — the
/// same "diff against what has already been decoded" rule `drive()` uses for stop sequences, and for
/// the same reason: an incremental tag matcher is where a half-seen tag leaks into the answer. The tail
/// that could still turn into a marker is held back, so a client never sees `<thi`.
///
/// It has three channels, because a streamed turn has three things in it: reasoning, content, and
/// calls. Calls matter most and were the last ones left: a call used to exist only in `finish`, so a
/// client saw *nothing* for as long as the model wrote one and then the whole thing at once — which is
/// what an agent's every turn looked like: one block. `CallDelta` is the shape a streaming client
/// concatenates: the chunk that first names a call carries its `id` and `name`, the ones after it carry
/// more `arguments` bytes and nothing else.
///
/// **Where it differs from `parse_reply`, and why that is not an accident:** text is attributed *once*,
/// in the order it arrives, to whichever channel is current when it arrives. `parse_reply` may look back
/// and re-read a span once the whole completion is known; a stream cannot take bytes back. So a thinking
/// block whose opening tag never arrived (this checkpoint writes the body of its thinking and closes it:
/// the opener is the `<think>` *control token*, which the detokeniser drops) is streamed as content,
/// while the same text parsed at the end is reasoning. That is the honest answer — nothing was known
/// when it was sent — and the alternative is the one this file exists to prevent: holding the whole turn
/// back until its shape is provable, which is exactly "text arrives in blocks".
#[derive(Clone, Debug, Default)]
pub struct ReplyStream {
    seen: String,
    markers: Vec<String>,
    /// Which channel text after `pos` belongs to. A think tag opens it; only its close ends it.
    mode: Mode,
    /// How many bytes of `seen` have been attributed. This is the whole difference from `parse_reply`.
    pos: usize,
    /// Inside a call block: its text is arguments, never prose.
    inside_call: bool,
    /// A region that has not emitted anything yet starts after a tag or at the start of the turn, and
    /// the newlines framing it are not part of it (`parse_reply` trims the same ones).
    fresh_region: bool,
    /// Per call index: the name already announced (empty = none) and the argument bytes already sent.
    sent_calls: Vec<SentCall>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Mode {
    #[default]
    Content,
    Reasoning,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tag {
    ThinkOpen,
    ThinkClose,
    CallOpen,
    CallClose,
}

#[derive(Clone, Debug, Default)]
struct SentCall {
    name: String,
    args: String,
}

/// What one push made attributable.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReplyDelta {
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<CallDelta>,
}

impl ReplyDelta {
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty() && self.calls.is_empty()
    }
}

/// One increment of one call. `id`/`name` are set on the header chunk only; `arguments` is the new
/// tail of the JSON text, empty when there is nothing new to say.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CallDelta {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl ReplyStream {
    pub fn new() -> ReplyStream {
        ReplyStream {
            markers: reply_markers(),
            fresh_region: true,
            ..Default::default()
        }
    }

    /// The longest suffix of `s` that is a proper prefix of one of the markers.
    fn held(&self, s: &str) -> usize {
        let mut best = 0usize;
        for m in &self.markers {
            let max = m.len() - 1;
            for k in (1..=max).rev() {
                if s.len() >= k && s.is_char_boundary(s.len() - k) && s.ends_with(&m[..k]) {
                    if k > best {
                        best = k;
                    }
                    break;
                }
            }
        }
        best
    }

    /// Feed the whole completion decoded so far; get whatever part of it is now attributable.
    pub fn push(&mut self, text: &str) -> ReplyDelta {
        self.seen = text.to_string();
        let cut = self.seen.len() - self.held(&self.seen);
        self.attribute(cut, false)
    }

    /// Flush the held-back tail: what `finish` returns is the difference between the final text and
    /// what has been sent, and it is always safe to attribute it once the text will not grow again.
    pub fn finish(&mut self, text: &str) -> ReplyDelta {
        self.seen = text.to_string();
        self.attribute(self.seen.len(), true)
    }

    /// Attribute `seen[..upto]`. Tags are seen whole or not at all — `held` keeps a marker-prefix tail
    /// back — so the region between two tags is decided once and never revisited.
    fn attribute(&mut self, upto: usize, final_: bool) -> ReplyDelta {
        // Everything below reads the *attributable* prefix, never `seen`: the raw span can end in a
        // half-written tag (`</` + `parameter` + `>` is three tokens for this checkpoint), and a call
        // projected from that would put `</parameter` inside an argument value.
        let head = self.seen[..upto].to_string();
        let (open, close) = (think(), end_think());
        // (position, tag, bytes the tag itself occupies) — a region *between* two tags is the text
        // after the first one's bytes and before the next position, so the lengths are part of it.
        let mut ev: Vec<(usize, Tag, usize)> = Vec::new();
        for b in call_blocks(&head) {
            ev.push((b.start, Tag::CallOpen, call().len()));
            ev.push((b.end, Tag::CallClose, 0));
        }
        let mut at = 0usize;
        while let Some(r) = head[at..].find(&open) {
            ev.push((at + r, Tag::ThinkOpen, open.len()));
            at += r + open.len();
        }
        let mut at = 0usize;
        while let Some(r) = head[at..].find(&close) {
            ev.push((at + r, Tag::ThinkClose, close.len()));
            at += r + close.len();
        }
        ev.sort_by_key(|(p, _, _)| *p);
        let mut out = ReplyDelta::default();
        let mut cur = self.pos;
        for (p, t, len) in ev {
            if p < cur {
                continue;
            }
            if p > cur {
                self.flush(&head[cur..p], &mut out);
            }
            match t {
                Tag::ThinkOpen => {
                    self.mode = Mode::Reasoning;
                    self.fresh_region = true;
                }
                Tag::ThinkClose => {
                    self.mode = Mode::Content;
                    self.fresh_region = true;
                }
                Tag::CallOpen => self.inside_call = true,
                Tag::CallClose => self.inside_call = false,
            }
            cur = p + len;
        }
        if upto > cur {
            self.flush(&head[cur..upto], &mut out);
        }
        self.pos = upto;
        // The same prefix, for the same reason.
        out.calls = self.call_deltas(&head, final_);
        out
    }

    fn flush(&mut self, s: &str, out: &mut ReplyDelta) {
        if self.inside_call || s.is_empty() {
            return;
        }
        let mut s = s;
        if self.fresh_region {
            s = s.trim_start_matches('\n');
            self.fresh_region = false;
        }
        if s.is_empty() {
            return;
        }
        match self.mode {
            Mode::Reasoning => out.reasoning.push_str(s),
            Mode::Content => out.content.push_str(s),
        }
    }

    /// The calls, as fragments. Each one is announced the moment it has a name, and then its arguments
    /// are streamed as the *projection* of the unfinished block (`arguments_prefix`) — the only text
    /// that is certain to be a prefix of the JSON the finished call will have.
    fn call_deltas(&mut self, text: &str, final_: bool) -> Vec<CallDelta> {
        let blocks = call_blocks(text);
        let mut out = Vec::new();
        self.sent_calls.resize_with(blocks.len(), SentCall::default);
        for (i, b) in blocks.iter().enumerate() {
            let s = &mut self.sent_calls[i];
            let block = &text[b.body_start..b.end];
            let (mut name, args, tail) = call_parts(block);
            // A name is announced once, so it is announced *complete*. While the tag is still being
            // written, `call_parts` reports the longest name it can see (`get` on the way to
            // `get_weather`), and a client that was told "get" cannot be told again: the reference
            // re-sends growing names, which is a thing a client has to special-case. Waiting for the
            // tag's terminator costs one token and removes the case.
            if !final_ && complete_name(block).is_none() {
                name.clear();
            }
            if final_ && name.is_empty() {
                name = complete_name(block).unwrap_or_default();
            }
            let target = if final_ {
                let mut full = args.clone();
                if let Some((k, v)) = &tail {
                    full.push((k.clone(), py_to_json(v)));
                }
                Json::Obj(full).dump()
            } else {
                arguments_prefix(&args, tail.as_ref().map(|(k, v)| (k.as_str(), v.as_str())), b.closed)
            };
            let target = target.as_str();
            let mut d = CallDelta { index: i, ..Default::default() };
            // Announce a call the first time there is a name to announce. A client renders `[tool]
            // get_weather` from this chunk and starts its own spinner; waiting for the arguments to
            // close would hide that for the whole call.
            let announcing = s.name.is_empty() && !name.is_empty();
            if announcing {
                s.name = name.clone();
                d.id = format!("call_{i}");
                d.name = name.clone();
            }
            // Nothing else about a call is worth sending before it has a name: an argument fragment for
            // an unnamed index is a chunk a client cannot show anyone.
            if s.name.is_empty() {
                continue;
            }
            // Two things must not be sent, and both are tempting:
            //
            // * a lone `{` … no: the projection is always a prefix. What must not be sent is anything
            //   after a *rewrite*, because a stream cannot take bytes back. The projection exists so
            //   that no real completion takes this branch; if one does, the most that can still be
            //   said is everything after the point where the two texts agree, and
            //   `a_rewritten_argument_value_is_reported_once` measures what a client ends up holding.
            if target.starts_with(&s.args) {
                d.arguments = target[s.args.len()..].to_string();
            } else if final_ {
                let common = common_prefix(&s.args, target);
                let mut cut = common;
                while cut > 0 && !target.is_char_boundary(cut) {
                    cut -= 1;
                }
                d.arguments = target[cut..].to_string();
            }
            s.args = target.to_string();
            if d.id.is_empty() && d.name.is_empty() && d.arguments.is_empty() {
                continue;
            }
            out.push(d);
        }
        out
    }
}

/// The longest common prefix of two byte strings, in bytes.
fn common_prefix(a: &str, b: &str) -> usize {
    a.bytes()
        .zip(b.bytes())
        .take_while(|(x, y)| x == y)
        .count()
}

#[cfg(test)]
mod reply_tests {
    use super::*;

    /// The rendering helpers, so a test can state the round trip rather than re-type a call block:
    /// `render_call` writes what `parse_call` reads, and a test that hard-codes the text would only
    /// prove it matched itself.
    fn rendered(name: &str, args_json: &str) -> String {
        render_call(&ToolCall { name: name.into(), arguments: args_json.into() })
    }

    #[test]
    fn a_think_block_is_reasoning_and_never_content() {
        let text = format!("{}\nbecause 2+2=4\n{}\n\nThe answer is 4.\n", think(), end_think());
        let r = parse_reply(&text);
        assert_eq!(r.reasoning.as_deref(), Some("because 2+2=4"));
        assert_eq!(r.content, "The answer is 4.");
    }

    #[test]
    fn a_completion_still_inside_the_think_block_has_reasoning_and_no_answer() {
        // Truncated mid-thought: showing the half-thought as the answer is the wrong reading, and it
        // is also what makes a streamed reply look like it changed its mind.
        let text = format!("{}\nworking out the al", think());
        let r = parse_reply(&text);
        assert_eq!(r.reasoning.as_deref(), Some("working out the al"));
        assert_eq!(r.content, "");
    }

    #[test]
    fn a_call_survives_the_render_parse_round_trip() {
        let args = r#"{"city":"Paris","days":3,"metric":true,"units":null}"#;
        let text = format!("Let me check.\n{}\n", rendered("weather", args));
        let r = parse_reply(&text);
        assert_eq!(r.content, "Let me check.");
        assert!(r.has_calls());
        assert_eq!(r.calls.len(), 1);
        assert_eq!(r.calls[0].name, "weather");
        let back = Json::parse(&r.calls[0].arguments).unwrap();
        assert_eq!(back.get("city").and_then(|v| v.as_str()), Some("Paris"));
        assert_eq!(back.get("days").and_then(|v| v.as_i64()), Some(3));
        assert_eq!(back.get("metric"), Some(&Json::Bool(true)));
        assert!(back.get("units").map(|v| v.is_null()).unwrap_or(false));
    }

    #[test]
    fn python_literals_become_json_of_the_right_shape() {
        assert_eq!(py_to_json("True"), Json::Bool(true));
        assert_eq!(py_to_json("None"), Json::Null);
        assert_eq!(py_to_json("3.5"), Json::Num(3.5));
        assert_eq!(py_to_json("'hello'"), Json::Str("hello".into()));
        let j = py_to_json("{'city': 'Paris', 'n': 2, 'ok': True, 'tags': ['a', 'b'], 'none': None}");
        let o = j.as_obj().expect("an object");
        assert!(o.iter().any(|(k, v)| k == "city" && v.as_str() == Some("Paris")));
        assert!(o.iter().any(|(k, v)| k == "n" && v.as_i64() == Some(2)));
        assert!(o.iter().any(|(k, v)| k == "ok" && *v == Json::Bool(true)));
        assert!(o.iter().any(|(k, v)| k == "none" && v.is_null()));
        let arr = o.iter().find(|(k, _)| k == "tags").unwrap().1.as_arr().expect("an array");
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0].as_str(), Some("a"));
    }

    #[test]
    fn a_string_value_that_spells_a_python_keyword_is_left_alone() {
        // The keyword swap happens outside quotes only: this argument's text must come back intact.
        assert_eq!(
            py_to_json("{'note': 'True story'}"),
            Json::Obj(vec![("note".to_string(), Json::Str("True story".into()))])
        );
    }

    #[test]
    fn a_truncated_call_is_still_reported_as_a_call() {
        // `finish_reason: "tool_calls"` with no call object is the shape of a broken client, so a
        // call the completion never finished closing is a call with what it has.
        let block = format!(
            "{}\n{}{}\n{}Berlin\n",
            call(),
            tag_attr("function", "weather"),
            ">",
            tag_attr("parameter", "city")
        );
        let r = parse_reply(&block);
        assert_eq!(r.calls.len(), 1);
        assert_eq!(r.calls[0].name, "weather");
        assert!(r.calls[0].arguments.contains("Berlin"));
    }

    /// A delta with no calls, spelled shortly, so each assertion stays about the channel it names.
    fn d(reasoning: &str, content: &str) -> ReplyDelta {
        ReplyDelta {
            reasoning: reasoning.to_string(),
            content: content.to_string(),
            calls: Vec::new(),
        }
    }

    #[test]
    fn the_stream_holds_back_a_half_seen_marker() {
        let mut s = ReplyStream::new();
        // `\n<thi` could still become the think tag, so it is not content yet: holding it back is
        // what stops a client from rendering "<thi" as the start of an answer.
        assert_eq!(s.push("Hello <thi"), d("", "Hello "));
        // Once the tag is real the text belongs to the reasoning channel, and the content already
        // sent is not sent twice.
        assert_eq!(s.push("Hello <think>\nbecause"), d("because", ""));
        // And the answer arrives only after the block closes.
        let full = "Hello <think>\nbecause</think>\n\nIt is 4.";
        // The prose after the block is the answer. The newlines that frame a block body are framing,
        // not content: dropping them here is what makes the concatenation of a stream equal the
        // non-streaming answer for the same text (`parse_reply` trims the same ones).
        assert_eq!(s.push(full), d("", "It is 4."));
        assert_eq!(s.finish(full), d("", ""));
    }

    #[test]
    fn a_thinking_block_opened_by_a_control_token_is_still_reasoning() {
        // The measured shape of this checkpoint: the first generated token of a thinking turn is
        // `" user"`, not the `<think>` special (probed through `/v1/chat/completions` with
        // `top_logprobs`), and the block ends with the closing tag written out as text. Without this
        // rule the whole of the model's reasoning is served as the answer, tag included.
        let text = format!("The user is asking for the weather.{}\n\nThe answer is 4.", end_think());
        let r = parse_reply(&text);
        assert_eq!(r.reasoning.as_deref(), Some("The user is asking for the weather."));
        assert_eq!(r.content, "The answer is 4.");
    }

    #[test]
    fn content_never_carries_a_raw_framing_tag() {
        // A half-written block is the model's business; `</function>` reaching a user is ours.
        let text = "Sure.</function> Here you go.";
        let r = parse_reply(text);
        assert_eq!(r.content, "Sure. Here you go.");
        assert!(!r.content.contains(tag_end("function").as_str()));
    }

    #[test]
    fn a_streamed_call_is_announced_and_then_carries_only_its_arguments() {
        // What a client does with a streamed call: it concatenates. So the test does the same, and the
        // assertion that matters is at the end — the concatenation equals the non-streaming answer byte
        // for byte, while every token in between got a chunk.
        let open = format!("{}\n{}", call(), tag_attr("function", "get_weather"));
        let mut s = ReplyStream::new();
        // The name and the opening brace are certain the moment the call starts, and saying them then
        // is what lets a client (and the server's own terminal) show the call while the model is still
        // writing it.
        let first = s.push(&open);
        assert_eq!(first.content, "", "a call is never content");
        assert_eq!(
            first.calls,
            vec![CallDelta {
                index: 0,
                id: "call_0".into(),
                name: "get_weather".into(),
                arguments: "{".into(),
            }],
            "announced once, with the only argument bytes that are certain yet"
        );
        let mut client = "{".to_string();
        let mut feed = |s: &mut ReplyStream, text: &str| -> Vec<CallDelta> {
            let got = s.push(text);
            for c in &got.calls {
                assert!(c.id.is_empty() && c.name.is_empty(), "a call is announced once: {c:?}");
                client.push_str(&c.arguments);
            }
            got.calls
        };
        let with_name = format!("{open}>");
        assert!(feed(&mut s, &with_name).is_empty(), "closing the name tag adds nothing");
        let args = format!("{with_name}\n{}\nOs", tag_attr("parameter", "city"));
        assert_eq!(
            feed(&mut s, &args).iter().map(|c| c.arguments.clone()).collect::<String>(),
            "\"city\":\"Os",
            "a value that cannot be anything but a string streams as it is written"
        );
        let closed = format!("{args}lo\n{}", tag_end("parameter"));
        assert_eq!(
            feed(&mut s, &closed).iter().map(|c| c.arguments.clone()).collect::<String>(),
            "lo\"",
            "the fragment after a value closes is only more argument bytes"
        );
        // The block was never closed by the model, so the object's own `}` is not certain until the
        // text is final — and `finish` is exactly where it is owed.
        let tail: String = s.finish(&closed).calls.iter().map(|c| c.arguments.clone()).collect();
        assert_eq!(tail, "}", "the last byte comes from the authoritative parse");
        client.push_str(&tail);
        assert_eq!(client, parse_reply(&closed).calls[0].arguments);
    }

    #[test]
    fn a_rewritten_argument_value_is_reported_once() {
        // A value that only becomes a number when its closing tag arrives rewrites text the client
        // already has. A stream cannot take it back; what it can do is say the rest once, and never
        // twice.
        let head = format!("{}\n{}\n{}4", call(), tag_attr("function", "add"), tag_attr("parameter", "n"));
        let mut s = ReplyStream::new();
        let first = s.push(&head).calls;
        assert_eq!(first.len(), 1);
        let sent = first[0].arguments.clone();
        let closed = format!("{head}\n{}", tag_end("parameter"));
        let rest: String = s
            .finish(&closed)
            .calls
            .into_iter()
            .map(|c| c.arguments)
            .collect();
        assert_eq!(sent.len() + rest.len(), parse_reply(&closed).calls[0].arguments.len(), "no bytes twice: {sent:?} + {rest:?}");
        assert_eq!(s.finish(&closed).calls, Vec::new(), "and nothing after the text is final");
    }
}
