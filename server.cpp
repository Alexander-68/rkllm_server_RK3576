#include "httplib.h"
#include "json.hpp"
#include "../rkllm_api_src/rkllm.h"

#include <algorithm>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using json = nlohmann::json;

namespace {

LLMHandle g_llm = nullptr;
std::mutex g_infer_mutex;

const char *kDefaultModelDir = "..";
const int kDefaultMaxNewTokens = 4096;
const int kDefaultMaxContextLen = 16384;
const int kContextAlign = 32;
std::string g_model_dir = kDefaultModelDir;
std::string g_model_path;
int g_max_new_tokens = kDefaultMaxNewTokens;
int g_max_context_len = kDefaultMaxContextLen;

bool ends_with(const std::string &value, const std::string &suffix) {
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::vector<std::string> list_models(const std::string &model_dir) {
    std::vector<std::string> models;
    DIR *dir = opendir(model_dir.c_str());
    if (!dir) {
        return models;
    }

    while (dirent *entry = readdir(dir)) {
        std::string name(entry->d_name);
        if (ends_with(name, ".rkllm")) {
            models.push_back(name);
        }
    }
    closedir(dir);

    std::sort(models.begin(), models.end());
    return models;
}

std::string model_path_from_name(const std::string &name) {
    if (name.empty() || name[0] == '/' || name.find('/') != std::string::npos) {
        return name;
    }
    return std::string(kDefaultModelDir) + "/" + name;
}

std::string model_path_from_ref(const std::string &name) {
    if (name.empty() || name[0] == '/' || name.find('/') != std::string::npos) {
        return name;
    }
    return g_model_dir + "/" + name;
}

std::string model_dir_from_path(const std::string &model_path) {
    std::string::size_type slash = model_path.find_last_of('/');
    if (slash == std::string::npos) {
        return kDefaultModelDir;
    }
    if (slash == 0) {
        return "/";
    }
    return model_path.substr(0, slash);
}

std::string filename_from_path(const std::string &path) {
    std::string::size_type slash = path.find_last_of('/');
    if (slash == std::string::npos) {
        return path;
    }
    return path.substr(slash + 1);
}

bool file_exists(const std::string &path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

void add_cors_headers(httplib::Response &res) {
    res.headers.erase("Access-Control-Allow-Origin");
    res.headers.erase("Access-Control-Allow-Headers");
    res.headers.erase("Access-Control-Allow-Methods");
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
}

std::string json_error(const std::string &message, const std::string &type = "invalid_request_error") {
    json body;
    body["error"] = {
        {"message", message},
        {"type", type}
    };
    return body.dump();
}

std::string content_to_text(const json &content) {
    if (content.is_string()) {
        return content.get<std::string>();
    }

    if (!content.is_array()) {
        return "";
    }

    std::string result;
    for (const auto &part : content) {
        if (part.is_object() && part.value("type", "") == "text" && part.count("text")) {
            if (!result.empty()) {
                result += "\n";
            }
            result += part["text"].get<std::string>();
        }
    }
    return result;
}

std::string prompt_from_messages(const json &body) {
    if (!body.count("messages") || !body["messages"].is_array() || body["messages"].empty()) {
        throw std::runtime_error("request must include a non-empty messages array");
    }

    const auto &messages = body["messages"];
    if (messages.size() == 1) {
        const json &content = messages[0].count("content") ? messages[0]["content"] : json("");
        std::string prompt = content_to_text(content);
        if (prompt.empty()) {
            throw std::runtime_error("messages did not contain any text content");
        }
        return prompt;
    }

    std::ostringstream prompt;
    for (const auto &message : messages) {
        if (!message.is_object()) {
            continue;
        }

        std::string role = message.value("role", "user");
        const json &content_json = message.count("content") ? message["content"] : json("");
        std::string content = content_to_text(content_json);
        if (content.empty()) {
            continue;
        }

        prompt << role << ": " << content << "\n";
    }
    prompt << "assistant:";

    std::string rendered = prompt.str();
    if (rendered == "assistant:") {
        throw std::runtime_error("messages did not contain any text content");
    }
    return rendered;
}

bool write_sse(httplib::DataSink &sink, const std::string &payload) {
    return sink.write(payload.data(), payload.size());
}

bool write_sse_json(httplib::DataSink &sink, const std::string &content) {
    json chunk;
    chunk["choices"] = json::array({
        {
            {"delta", {{"content", content}}},
            {"index", 0}
        }
    });

    std::string line = "data: " + chunk.dump() + "\n\n";
    return write_sse(sink, line);
}

struct StreamContext {
    httplib::DataSink *sink;
    bool ok;
    bool had_error;
};

int rkllm_callback(RKLLMResult *result, void *userdata, LLMCallState state) {
    StreamContext *ctx = static_cast<StreamContext *>(userdata);
    if (!ctx || !ctx->sink) {
        return 0;
    }

    if (state == RKLLM_RUN_NORMAL) {
        if (result && result->text && result->text[0] != '\0') {
            ctx->ok = write_sse_json(*ctx->sink, result->text);
            if (!ctx->ok) {
                return 1;
            }
        }
    } else if (state == RKLLM_RUN_ERROR) {
        ctx->had_error = true;
        json chunk;
        chunk["choices"] = json::array({
            {
                {"delta", {{"content", "\n[RKLLM run error]"}}},
                {"index", 0}
            }
        });
        std::string line = "data: " + chunk.dump() + "\n\n";
        ctx->ok = write_sse(*ctx->sink, line);
        if (!ctx->ok) {
            return 1;
        }
    }

    return 0;
}

void cleanup(int signal_number) {
    if (g_llm) {
        LLMHandle handle = g_llm;
        g_llm = nullptr;
        rkllm_destroy(handle);
    }
    if (signal_number != 0) {
        std::exit(signal_number);
    }
}

int parse_model_context_limit(const std::string &log) {
    const std::string key = "max_context_limit[";
    std::string::size_type pos = log.find(key);
    if (pos == std::string::npos) {
        return -1;
    }

    pos += key.size();
    int value = 0;
    bool found_digit = false;
    while (pos < log.size() && std::isdigit(static_cast<unsigned char>(log[pos]))) {
        value = value * 10 + (log[pos] - '0');
        found_digit = true;
        ++pos;
    }

    return found_digit ? value : -1;
}

int rkllm_init_capture_stderr(LLMHandle *handle, RKLLMParam *param, LLMResultCallback callback,
                              std::string &captured) {
    captured.clear();
    std::fflush(stderr);

    int saved_stderr = dup(STDERR_FILENO);
    int pipefd[2];
    if (saved_stderr < 0 || pipe(pipefd) != 0) {
        if (saved_stderr >= 0) {
            close(saved_stderr);
        }
        return rkllm_init(handle, param, callback);
    }

    dup2(pipefd[1], STDERR_FILENO);
    close(pipefd[1]);

    int ret = rkllm_init(handle, param, callback);

    std::fflush(stderr);
    dup2(saved_stderr, STDERR_FILENO);
    close(saved_stderr);

    int flags = fcntl(pipefd[0], F_GETFL, 0);
    if (flags >= 0) {
        fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);
    }

    char buffer[4096];
    ssize_t bytes_read = 0;
    while ((bytes_read = read(pipefd[0], buffer, sizeof(buffer))) > 0) {
        captured.append(buffer, static_cast<size_t>(bytes_read));
    }
    close(pipefd[0]);

    if (!captured.empty()) {
        fwrite(captured.data(), 1, captured.size(), stderr);
        std::fflush(stderr);
    }

    return ret;
}

int init_rkllm_handle(LLMHandle *handle, const std::string &model_path, int max_new_tokens,
                      int max_context_len) {
    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path = model_path.c_str();
    param.top_k = 1;
    param.top_p = 0.95f;
    param.temperature = 0.8f;
    param.repeat_penalty = 1.1f;
    param.frequency_penalty = 0.0f;
    param.presence_penalty = 0.0f;
    param.max_new_tokens = max_new_tokens;
    param.max_context_len = max_context_len;
    param.skip_special_token = true;
    param.extend_param.base_domain_id = 0;
    param.extend_param.embed_flash = 1;

    std::string init_log;
    int ret = rkllm_init_capture_stderr(handle, &param, rkllm_callback, init_log);
    if (ret != 0) {
        int model_limit = parse_model_context_limit(init_log);
        if (model_limit > 0 && model_limit < param.max_context_len) {
            int aligned = (model_limit / kContextAlign) * kContextAlign;
            if (aligned <= 0) {
                aligned = model_limit;
            }
            std::cerr << "Retrying RKLLM init with model max_context_len " << aligned << "\n";
            param.max_context_len = aligned;
            ret = rkllm_init(handle, &param, rkllm_callback);
        }
    }

    return ret;
}

json current_model_json() {
    json body;
    body["id"] = filename_from_path(g_model_path);
    body["object"] = "model";
    body["path"] = g_model_path;
    body["model_dir"] = g_model_dir;
    body["loaded"] = (g_llm != nullptr);
    return body;
}

int switch_model(const std::string &model_ref, std::string &resolved_path, std::string &error) {
    if (model_ref.empty()) {
        error = "model must be a non-empty string";
        return -1;
    }

    resolved_path = model_path_from_ref(model_ref);
    if (!ends_with(resolved_path, ".rkllm")) {
        error = "model must reference a .rkllm file";
        return -1;
    }
    if (!file_exists(resolved_path)) {
        error = "model file not found: " + resolved_path;
        return -1;
    }
    if (resolved_path == g_model_path) {
        return 0;
    }

    std::string old_model_path = g_model_path;
    std::string old_model_dir = g_model_dir;
    LLMHandle old_handle = g_llm;
    g_llm = nullptr;

    if (old_handle) {
        std::cerr << "Unloading current RKLLM model: " << old_model_path << "\n";
        rkllm_destroy(old_handle);
    }

    std::cerr << "Switching RKLLM model to: " << resolved_path << "\n";
    LLMHandle new_handle = nullptr;
    int ret = init_rkllm_handle(&new_handle, resolved_path, g_max_new_tokens, g_max_context_len);
    if (ret != 0) {
        if (new_handle) {
            rkllm_destroy(new_handle);
        }

        std::cerr << "RKLLM model switch failed; attempting to restore: " << old_model_path << "\n";
        LLMHandle restored_handle = nullptr;
        int restore_ret = init_rkllm_handle(&restored_handle, old_model_path, g_max_new_tokens,
                                            g_max_context_len);
        if (restore_ret == 0) {
            g_llm = restored_handle;
            g_model_path = old_model_path;
            g_model_dir = old_model_dir;
        }

        std::ostringstream msg;
        msg << "rkllm_init failed for " << resolved_path << " with code " << ret;
        if (restore_ret == 0) {
            msg << "; previous model restored";
        } else {
            msg << "; previous model restore failed with code " << restore_ret;
        }
        error = msg.str();
        return ret;
    }

    g_llm = new_handle;
    g_model_path = resolved_path;
    g_model_dir = model_dir_from_path(resolved_path);

    return 0;
}

struct Options {
    std::string host = "0.0.0.0";
    int port = 8080;
    std::string model_path;
    int max_new_tokens = kDefaultMaxNewTokens;
    int max_context_len = kDefaultMaxContextLen;
};

void print_usage(const char *program) {
    std::cerr
        << "Usage: " << program << " [--model PATH_OR_FILENAME] [--host HOST] [--port PORT]\n"
        << "       [--max-new-tokens N] [--max-context-len N]\n";
}

bool parse_args(int argc, char **argv, Options &options) {
    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--model" && i + 1 < argc) {
            options.model_path = model_path_from_name(argv[++i]);
        } else if (arg == "--host" && i + 1 < argc) {
            options.host = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            options.port = std::atoi(argv[++i]);
        } else if (arg == "--max-new-tokens" && i + 1 < argc) {
            options.max_new_tokens = std::atoi(argv[++i]);
        } else if (arg == "--max-context-len" && i + 1 < argc) {
            options.max_context_len = std::atoi(argv[++i]);
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return false;
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            print_usage(argv[0]);
            return false;
        }
    }

    return true;
}

} // namespace

int main(int argc, char **argv) {
    Options options;
    if (!parse_args(argc, argv, options)) {
        return 1;
    }

    if (options.model_path.empty()) {
        std::vector<std::string> models = list_models(g_model_dir);
        if (models.empty()) {
            std::cerr << "No .rkllm model files found in ../\n";
            return 1;
        }
        options.model_path = model_path_from_name(models.front());
    } else {
        g_model_dir = model_dir_from_path(options.model_path);
    }

    g_model_path = options.model_path;
    g_max_new_tokens = options.max_new_tokens;
    g_max_context_len = options.max_context_len;

    std::signal(SIGINT, cleanup);
    std::signal(SIGTERM, cleanup);

    std::cerr << "Initializing RKLLM with model: " << options.model_path << "\n";
    LLMHandle initial_handle = nullptr;
    int ret = init_rkllm_handle(&initial_handle, options.model_path, options.max_new_tokens,
                                options.max_context_len);
    if (ret != 0) {
        std::cerr << "rkllm_init failed with code " << ret << "\n";
        cleanup(0);
        return 1;
    }
    g_llm = initial_handle;

    httplib::Server server;
    server.new_task_queue = [] {
        return new httplib::ThreadPool(8);
    };

    server.set_post_routing_handler([](const httplib::Request &, httplib::Response &res) {
        add_cors_headers(res);
    });

    server.Options("/.*", [](const httplib::Request &, httplib::Response &res) {
        add_cors_headers(res);
        res.status = 204;
    });

    server.Get("/v1/models", [](const httplib::Request &, httplib::Response &res) {
        std::string model_dir;
        {
            std::lock_guard<std::mutex> lock(g_infer_mutex);
            model_dir = g_model_dir;
        }

        json body;
        body["object"] = "list";
        body["data"] = json::array();

        for (const auto &model : list_models(model_dir)) {
            body["data"].push_back({
                {"id", model},
                {"object", "model"}
            });
        }

        res.set_content(body.dump(), "application/json");
    });

    server.Get("/v1/current_model", [](const httplib::Request &, httplib::Response &res) {
        json body;
        {
            std::lock_guard<std::mutex> lock(g_infer_mutex);
            body = current_model_json();
        }
        res.set_content(body.dump(), "application/json");
    });

    server.Post("/v1/current_model", [](const httplib::Request &req, httplib::Response &res) {
        json body;
        std::string model_ref;

        try {
            body = json::parse(req.body);
            if (!body.count("model") || !body["model"].is_string()) {
                throw std::runtime_error("request must include a string model field");
            }
            model_ref = body["model"].get<std::string>();
        } catch (const std::exception &e) {
            res.status = 400;
            res.set_content(json_error(e.what()), "application/json");
            return;
        }

        std::string resolved_path;
        std::string error;
        int ret = 0;
        json response;
        {
            std::lock_guard<std::mutex> lock(g_infer_mutex);
            ret = switch_model(model_ref, resolved_path, error);
            if (ret == 0) {
                response = current_model_json();
            }
        }

        if (ret != 0) {
            res.status = (ret == -1) ? 400 : 503;
            res.set_content(json_error(error), "application/json");
            return;
        }

        res.set_content(response.dump(), "application/json");
    });

    server.Post("/v1/chat/completions", [](const httplib::Request &req, httplib::Response &res) {
        json body;
        std::string prompt;

        try {
            body = json::parse(req.body);
            prompt = prompt_from_messages(body);
        } catch (const std::exception &e) {
            res.status = 400;
            res.set_content(json_error(e.what()), "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream; charset=utf-8",
            [prompt](size_t offset, httplib::DataSink &sink) {
                if (offset != 0) {
                    sink.done();
                    return true;
                }

                StreamContext ctx;
                ctx.sink = &sink;
                ctx.ok = true;
                ctx.had_error = false;

                RKLLMInput input;
                std::memset(&input, 0, sizeof(input));
                input.input_type = RKLLM_INPUT_PROMPT;
                input.role = "user";
                input.prompt_input = prompt.c_str();

                RKLLMInferParam infer;
                std::memset(&infer, 0, sizeof(infer));
                infer.mode = RKLLM_INFER_GENERATE;
                infer.keep_history = 0;

                int run_ret = 0;
                {
                    std::lock_guard<std::mutex> lock(g_infer_mutex);
                    if (g_llm) {
                        run_ret = rkllm_run(g_llm, &input, &infer, &ctx);
                    } else {
                        run_ret = -1;
                    }
                }

                if (run_ret != 0 && ctx.ok) {
                    std::ostringstream msg;
                    if (g_llm) {
                        msg << "\n[RKLLM run failed: " << run_ret << "]";
                    } else {
                        msg << "\n[No RKLLM model is currently loaded]";
                    }
                    write_sse_json(sink, msg.str());
                }

                write_sse(sink, "data: [DONE]\n\n");
                sink.done();
                return ctx.ok;
            });
    });

    std::cerr << "Listening on http://" << options.host << ":" << options.port << "\n";
    bool ok = server.listen(options.host, options.port);
    cleanup(0);
    return ok ? 0 : 1;
}
