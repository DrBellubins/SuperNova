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
pub const MSG_WITHOUT_CONTENT: &str = "Failed to parse messages: Expected 'content' or 'tool_calls' \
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
            ChatError::MissingToolType(t) => format!("Failed to parse tools: Missing tool type: {t}"),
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
        if let Some(v) = src.and_then(|s| s.get("enable_thinking")).and_then(|v| v.as_bool()) {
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
        && msgs.last().map(|m| m.role == "assistant" && !m.calls.is_empty()) == Some(true)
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
                    ("name".to_string(), f.get("name").cloned().unwrap_or(empty.clone())),
                    (
                        "description".to_string(),
                        f.get("description").cloned().unwrap_or(empty),
                    ),
                    (
                        "parameters".to_string(),
                        f.get("parameters").cloned().unwrap_or(Json::Obj(Vec::new())),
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

pub fn render(msgs: &[Msg], tools: &[Json], opts: &RenderOpts) -> std::result::Result<String, ChatError> {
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
        let e = render(&[msg("user", "a"), msg("system", "b")], &[], &Default::default()).unwrap_err();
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
        let v =
            Json::parse(r#"{"s":"multi\nline","n":5,"b":true,"o":{"k":"v"},"a":[1,2],"e":""}"#)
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
    }}
