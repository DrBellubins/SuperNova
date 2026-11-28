#!/usr/bin/env python3
"""Generate the Phase 10.2 chat corpus (Docs/golden/chat/).

Each file is the part of a `/v1/chat/completions` body that the checkpoint's chat template reads.
`Tools/chat-ref.cpp` renders them with the GGUF's own jinja (the oracle), and the gate is that
`sn chat --render` produces the same bytes. The cases are chosen to cover every rule the renderer
has to implement — roles, tools in a system block, tool calls and results, the thinking block,
continuations, typed content parts, non-ASCII text, and the one case the template rejects.

  python3 Tools/gen-chat-corpus.py            # rewrite the corpus
  python3 Tools/chat-ref.py                   # (Tools/text-check.py style gate) see below
"""
import json
import os

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "Docs", "golden", "chat")

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a given location.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name, e.g. Paris"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["location"],
        },
    },
}]
WEATHER_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"location":"Paris","unit":"celsius"}'},
}
WEATHER_CALL_2 = {
    "id": "call_2",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"location":"Lyon"}'},
}

def user(text):
    return {"role": "user", "content": text}


def call(cid, name, arguments):
    """An assistant tool call as an OpenAI client sends it: `arguments` is an object here and gets
    serialised into a JSON string, because that is what the wire format does."""
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}


def tool(name, description=None, parameters=None):
    fn = {"name": name}
    if description is not None:
        fn["description"] = description
    if parameters is not None:
        fn["parameters"] = parameters
    return {"type": "function", "function": fn}


CASES = {
    # the framing of a single turn: what every later case is built on
    "01-user": {"messages": [{"role": "user", "content": "Hi"}]},
    "02-system-user": {"messages": [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "What is 2+2?"}]},
    "03-multi-turn": {"messages": [
        {"role": "user", "content": "One"},
        {"role": "assistant", "content": "Two"},
        {"role": "user", "content": "Three"}]},
    # tools: the system block is built by the template, not sent by the caller
    "04-tools": {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": TOOLS},
    "05-tools-and-system": {"messages": [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "Weather in Paris?"}], "tools": TOOLS},
    "06-tool-call-round-trip": {"messages": [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "tool_calls": [WEATHER_CALL]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"t":18,"c":"clear"}'},
    ], "tools": TOOLS},
    "07-parallel-tool-calls": {"messages": [
        {"role": "user", "content": "Paris and Lyon?"},
        {"role": "assistant", "tool_calls": [WEATHER_CALL, WEATHER_CALL_2]},
        {"role": "tool", "tool_call_id": "call_1", "content": "18"},
        {"role": "tool", "tool_call_id": "call_2", "content": "21"},
    ], "tools": TOOLS, "parallel_tool_calls": True},
    # the thinking block: on by default, off by the template's only knob
    "08-thinking-off": {"messages": [{"role": "user", "content": "Hi"}], "enable_thinking": False},
    "09-thinking-off-kwargs": {"messages": [{"role": "user", "content": "Hi"}],
                               "chat_template_kwargs": {"enable_thinking": False}},
    "10-reasoning-history": {"messages": [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4", "reasoning_content": "Two and two make four."},
        {"role": "user", "content": "and 5+5?"}]},
    "11-inline-think-history": {"messages": [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "<think>Two and two make four.</think>4"},
        {"role": "user", "content": "and 5+5?"}]},
    # content in the other shapes a client may send
    "12-typed-content": {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "First line"},
                                     {"type": "text", "text": "Second line"}]}]},
    "13-empty-content": {"messages": [{"role": "user", "content": ""}]},
    "14-nonascii": {"messages": [
        {"role": "system", "content": "你是一个有帮助的助手。"},
        {"role": "user", "content": "こんにちは — café ☕ 😊 é\n\ttabs too"}]},
    # request-level switches that change what the prompt ends with
    "15-continue-final": {"messages": [
        {"role": "user", "content": "The first prime is"},
        {"role": "assistant", "content": "2"}], "continue_final_message": True},
    "16-no-generation-prompt": {"messages": [{"role": "user", "content": "Hi"}],
                                "add_generation_prompt": False},
    # the template's own rejection: system is only legal as messages[0]
    "17-system-not-first": {"messages": [
        {"role": "user", "content": "Hi"},
        {"role": "system", "content": "too late"},
        {"role": "user", "content": "again"}]},
}

# The rules the first 17 cases do not reach. Each of these exists because the oracle was asked what
# it does with it and the answer is a rule the renderer has to encode; without them the gate would
# only check a fraction of the template. Named after the probe that discovered the behaviour.
EXTRA = {
    # an assistant turn with reasoning and nothing else: the template drops the reasoning (10/11 are
    # the mid-conversation version of this)
    "18-assistant-reasoning-only": {"messages": [user("u"),
                                                 {"role": "assistant", "reasoning_content": "WHY"}]},
    "19-assistant-empty": {"messages": [user("u"), {"role": "assistant", "content": ""}]},
    # reasoning carried inline in `content`, next to a call: split out and re-rendered as a block
    "20-assistant-inline-think-and-call": {
        "messages": [user("u"),
                     {"role": "assistant", "content": "<think>WHY</think>TEXT",
                      "tool_calls": [call("c1", "f", {"n": 5, "obj": {"k": "v"}, "arr": [1, 2],
                                                      "b": True, "s": "multi\nline", "e": ""})]}],
        "tools": [tool("g", None, {"additionalProperties": False,
                                   "properties": {"z": {"type": "string"},
                                                 "a": {"type": "integer", "minimum": 0}},
                                   "required": ["z"], "title": "G"})]},
    "21-tool-call-empty-args": {
        "messages": [user("u"), {"role": "assistant", "tool_calls": [call("c", "g", {})]}],
        "tools": [tool("g", None, {"type": "object", "properties": {"z": {"type": "string"}},
                                   "required": ["z"]})]},
    # a tool result whose id matches nothing, and one with no id at all: the template does not care
    "22-tool-result-unknown-id": {
        "messages": [user("u"), {"role": "tool", "tool_call_id": "nope", "content": "resp"}]},
    "23-tool-result-no-id": {"messages": [user("u"), {"role": "tool", "content": "r2"}]},
    # the last assistant turn of a prompt is framed as an open reasoning block, whatever the flags
    "24-last-assistant-no-continue": {
        "messages": [user("u"), {"role": "assistant", "content": "2"}]},
    "25-last-assistant-add-gen-false": {
        "messages": [user("u"), {"role": "assistant", "content": "2"}],
        "add_generation_prompt": False},
    "26-continue-reasoning": {
        "messages": [user("u"),
                     {"role": "assistant", "content": "2", "reasoning_content": "WHY"}],
        "continue_final_message": True},
    # continue_final with a user turn last: that turn becomes the assistant continuation
    "27-continue-last-is-user": {
        "messages": [user("u"), {"role": "assistant", "content": "2"}, user("v")],
        "continue_final_message": True},
    "28-continue-with-calls": {
        "messages": [user("u"),
                     {"role": "assistant", "content": "T",
                      "tool_calls": [call("c", "g", {"z": "1"})]}],
        "continue_final_message": True,
        "tools": [tool("g", None, {"type": "object", "properties": {"z": {"type": "string"}},
                                   "required": ["z"]})]},
    # a tool array that is not in the documented shape: the template normalises it
    "29-tools-unnormalised": {
        "messages": [user("u")],
        "tools": [{"function": {"name": "h", "parameters": {"type": "object"}}},
                  {"type": "function", "function": {"name": "i", "description": "D"}}]},
    "30-empty-messages": {"messages": []},
    "31-unknown-role": {"messages": [user("u"), {"role": "function", "content": "x"}]},
    "32-continue-single-user": {"messages": [user("u")], "continue_final_message": True},
    "33-thinking-off-with-calls": {
        "messages": [user("u"), {"role": "assistant", "tool_calls": [call("c", "g", {"z": "1"})]}],
        "tools": [tool("g", None, {"type": "object", "properties": {"z": {"type": "string"}},
                                   "required": ["z"]})],
        "enable_thinking": False},
}
CASES.update(EXTRA)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, body in CASES.items():
        with open(os.path.join(OUT, name + ".json"), "w") as f:
            json.dump(body, f, indent=1, ensure_ascii=False)
            f.write("\n")
    print("%d cases in %s" % (len(CASES), OUT))


main()
