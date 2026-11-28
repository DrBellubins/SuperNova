/* Tools/chat-ref.cpp — render a chat request into a prompt with the checkpoint's own template.
 *
 * The Phase 10.2 gate is that `sn chat --render` produces these bytes exactly. SuperNova renders the
 * template by hand (no jinja engine, design-plan §7 Phase 10.2), so the oracle has to be the real
 * thing: this tool links the fork, reads the GGUF's `tokenizer.chat_template`, runs it through the
 * fork's jinja implementation (this llama.cpp keeps jinja in common/jinja, not in libllama — hence
 * a .cpp and a link against libllama-common), and prints the prompt. No inference, no GPU, no
 * network: one model load with n_gpu_layers=0 and a template call.
 *
 *   g++ -std=c++17 -O1 -I <fork>/include -I <fork>/ggml/include -I <fork>/common \
 *       -I <fork>/vendor/nlohmann/include Tools/chat-ref.cpp \
 *       -L <fork>/build/bin -lllama -lllama-common -Wl,-rpath,<fork>/build/bin -o Tools/chat-ref
 *
 * usage: Tools/chat-ref <model.gguf> <request.json> [more.json…]
 *        stdout: the rendered prompt bytes, one per input file
 *        stderr: "<file>: N bytes" per file, plus --meta facts
 *
 * The request file is the part of a /v1/chat/completions body the template reads:
 *   {"messages":[…], "tools":[…], "add_generation_prompt":true,
 *    "chat_template_kwargs":{"enable_thinking":false}, "parallel_tool_calls":false,
 *    "continue_final_message":false, "add_bos":false}
 */
#include "chat.h"
#include "json.h"

#include <llama.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void quiet_log(ggml_log_level, const char *, void *) {}

static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "chat-ref: cannot open %s\n", path); exit(2); }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static bool get_bool(const common_json &j, const char *key, bool dflt) {
    if (!j.contains(key)) return dflt;
    return j.at(key).is_boolean() ? j.at(key).get<bool>() : dflt;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: chat-ref <model.gguf> <request.json> [more.json…]\n");
        return 2;
    }
    const char *model_path = argv[1];
    bool meta = false;
    std::vector<std::string> files;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--meta")) meta = true;
        else files.push_back(argv[i]);
    }

    llama_log_set(quiet_log, nullptr);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0; /* the template only */
    llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "chat-ref: failed to load %s\n", model_path); return 1; }

    common_chat_templates_ptr tmpls = common_chat_templates_init(model, "");
    if (!tmpls) { fprintf(stderr, "chat-ref: no chat template in %s\n", model_path); return 1; }
    if (meta) {
        /* what the fork itself believes the template can do, for /props chat_template_caps */
        fprintf(stderr, "caps: %s\n", common_chat_templates_get_caps(tmpls.get()).dump().c_str());
        fprintf(stderr, "source: %zu bytes of jinja\n", common_chat_templates_source(tmpls.get()).size());
    }

    for (auto &path : files) {
        common_json j;
        try {
            j = common_json::parse(read_file(path));
        } catch (const std::exception &e) {
            fprintf(stderr, "chat-ref: %s: %s\n", path.c_str(), e.what());
            return 1;
        }
        if (!j.contains("messages")) {
            fprintf(stderr, "chat-ref: %s: no messages\n", path.c_str());
            return 1;
        }

        common_chat_templates_inputs in;
        in.messages = common_chat_msgs_parse_oaicompat(j.at("messages"));
        if (j.contains("tools")) {
            in.tools = common_chat_tools_parse_oaicompat(j.at("tools"));
        }
        if (j.contains("chat_template_kwargs")) {
            for (auto kv : j.at("chat_template_kwargs").items()) {
                in.chat_template_kwargs[kv.key()] = kv.value().dump();
            }
        }
        in.add_generation_prompt = get_bool(j, "add_generation_prompt", true);
        in.continue_final_message =
            get_bool(j, "continue_final_message", false) ? COMMON_CHAT_CONTINUATION_AUTO
                                                         : COMMON_CHAT_CONTINUATION_NONE;
        in.enable_thinking   = get_bool(j, "enable_thinking", true);
        in.parallel_tool_calls = get_bool(j, "parallel_tool_calls", false);
        in.add_bos = get_bool(j, "add_bos", false);
        in.use_jinja = true;

        common_chat_params params;
        try {
            params = common_chat_templates_apply(tmpls.get(), in);
        } catch (const std::exception &e) {
            /* the template itself rejecting the request is an answer too: /chat answers 400 */
            fprintf(stderr, "chat-ref: %s: template rejected the request: %s\n", path.c_str(), e.what());
            return 3;
        }
        std::string prompt = params.prompt.str();
        fwrite(prompt.data(), 1, prompt.size(), stdout);
        if (meta) {
            fprintf(stderr, "meta: format=%s thinking_start=%s thinking_end=%zu stops=%zu\n",
                    common_chat_format_name(params.format), params.thinking_start_tag.c_str(),
                    params.thinking_end_tags.size(), params.additional_stops.size());
        }
        fprintf(stderr, "%s: %zu bytes\n", path.c_str(), prompt.size());
    }

    llama_model_free(model);
    return 0;
}
