#include "routes.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <limits>
#include <regex>
#include <shared_mutex>
#include <sstream>

#include "async_jobs.h"
#include "common/common.h"
#include "common/media_io.h"
#include "common/resource_owners.hpp"

static std::string extract_and_remove_sd_cpp_extra_args(std::string& text) {
    std::regex re("<sd_cpp_extra_args>(.*?)</sd_cpp_extra_args>");
    std::smatch match;

    std::string extracted;
    if (std::regex_search(text, match, re)) {
        extracted = match[1].str();
        text      = std::regex_replace(text, re, "");
    }
    return extracted;
}

static bool build_openai_generation_request(const httplib::Request& req,
                                            ServerRuntime& runtime,
                                            ImgGenJobRequest& request,
                                            std::string& error_message) {
    if (req.body.empty()) {
        error_message = "empty body";
        return false;
    }

    json j                    = json::parse(req.body);
    std::string prompt        = j.value("prompt", "");
    int n                     = std::max(1, j.value("n", 1));
    std::string size          = j.value("size", "");
    std::string output_format = j.value("output_format", "png");
    int output_compression    = j.value("output_compression", 100);
    auto width                = runtime.default_gen_params->width;
    auto height               = runtime.default_gen_params->height;
    if (!size.empty()) {
        auto pos = size.find('x');
        if (pos != std::string::npos) {
            try {
                width  = std::stoi(size.substr(0, pos));
                height = std::stoi(size.substr(pos + 1));
            } catch (...) {
            }
        }
    }

    if (prompt.empty()) {
        error_message = "prompt required";
        return false;
    }

    request.gen_params = *runtime.default_gen_params;
    if (!assign_output_options(request, output_format, output_compression, true, error_message)) {
        return false;
    }

    request.gen_params.prompt      = prompt;
    request.gen_params.width       = width;
    request.gen_params.height      = height;
    request.gen_params.batch_count = n;

    std::string sd_cpp_extra_args_str = extract_and_remove_sd_cpp_extra_args(request.gen_params.prompt);
    if (!sd_cpp_extra_args_str.empty() && !request.gen_params.from_json_str(sd_cpp_extra_args_str)) {
        error_message = "invalid sd_cpp_extra_args";
        return false;
    }

    // Intentionally disable prompt-embedded LoRA tag parsing for server APIs.
    if (!request.gen_params.resolve_and_validate(IMG_GEN, "", runtime.ctx_params->hires_upscalers_dir, true)) {
        error_message = "invalid params";
        return false;
    }
    return validate_server_img_gen_request(runtime, request, error_message);
}

static bool build_openai_edit_request(const httplib::Request& req,
                                      ServerRuntime& runtime,
                                      ImgGenJobRequest& request,
                                      std::string& error_message) {
    if (!req.is_multipart_form_data()) {
        error_message = "Content-Type must be multipart/form-data";
        return false;
    }

    std::string prompt = req.form.get_field("prompt");
    if (prompt.empty()) {
        error_message = "prompt required";
        return false;
    }

    size_t image_count    = req.form.get_file_count("image[]");
    bool has_legacy_image = req.form.has_file("image");

    std::vector<std::vector<uint8_t>> images_bytes;
    for (size_t i = 0; i < image_count; ++i) {
        auto file = req.form.get_file("image[]", i);
        images_bytes.emplace_back(file.content.begin(), file.content.end());
    }
    if (image_count == 0 && has_legacy_image) {
        auto file = req.form.get_file("image");
        images_bytes.emplace_back(file.content.begin(), file.content.end());
    }

    std::vector<uint8_t> mask_bytes;
    if (req.form.has_file("mask")) {
        auto file = req.form.get_file("mask");
        mask_bytes.assign(file.content.begin(), file.content.end());
    }

    int n = 1;
    if (req.form.has_field("n")) {
        try {
            n = std::stoi(req.form.get_field("n"));
        } catch (...) {
        }
    }

    std::string size = req.form.get_field("size");
    auto width       = runtime.default_gen_params->width;
    auto height      = runtime.default_gen_params->height;
    if (!size.empty()) {
        auto pos = size.find('x');
        if (pos != std::string::npos) {
            try {
                width  = std::stoi(size.substr(0, pos));
                height = std::stoi(size.substr(pos + 1));
            } catch (...) {
            }
        }
    }

    std::string output_format = req.form.has_field("output_format")
                                    ? req.form.get_field("output_format")
                                    : "png";

    int output_compression = 100;
    try {
        output_compression = std::stoi(req.form.get_field("output_compression"));
    } catch (...) {
    }

    request.gen_params = *runtime.default_gen_params;
    if (!assign_output_options(request, output_format, output_compression, false, error_message)) {
        return false;
    }

    request.gen_params.prompt      = prompt;
    request.gen_params.width       = width;
    request.gen_params.height      = height;
    request.gen_params.batch_count = n;

    std::string sd_cpp_extra_args_str = extract_and_remove_sd_cpp_extra_args(request.gen_params.prompt);
    for (auto& bytes : images_bytes) {
        int img_w            = 0;
        int img_h            = 0;
        int resolved_channel = 0;
        uint8_t* raw_pixels  = load_image_from_memory(
            reinterpret_cast<const char*>(bytes.data()),
            static_cast<int>(bytes.size()),
            img_w, img_h, resolved_channel,
            0, 0,
            0);
        if (raw_pixels == nullptr) {
            continue;
        }

        SDImageOwner image_owner({(uint32_t)img_w, (uint32_t)img_h, (uint32_t)resolved_channel, raw_pixels});
        request.gen_params.set_width_and_height_if_unset(image_owner.get().width, image_owner.get().height);

        request.gen_params.ref_images.push_back(std::move(image_owner));
    }

    if (!mask_bytes.empty()) {
        int mask_w       = 0;
        int mask_h       = 0;
        int mask_channel = 0;

        uint8_t* mask_raw = load_image_from_memory(
            reinterpret_cast<const char*>(mask_bytes.data()),
            static_cast<int>(mask_bytes.size()),
            mask_w, mask_h, mask_channel,
            0, 0, 1);
        request.gen_params.mask_image.reset({(uint32_t)mask_w, (uint32_t)mask_h, 1, mask_raw});
        const SDImage& mask_image = request.gen_params.mask_image.get();
        request.gen_params.set_width_and_height_if_unset(mask_image.width, mask_image.height);
    } else {
        request.gen_params.mask_image.reset({
            (uint32_t)request.gen_params.get_requested_width(),
            (uint32_t)request.gen_params.get_requested_height(),
            1,
            nullptr,
        });
    }

    if (!sd_cpp_extra_args_str.empty() && !request.gen_params.from_json_str(sd_cpp_extra_args_str)) {
        error_message = "invalid sd_cpp_extra_args";
        return false;
    }
    if (images_bytes.empty() && request.gen_params.prompt_images.empty()) {
        error_message = "at least one image[] or prompt_images in sd_cpp_extra_args required";
        return false;
    }

    // Intentionally disable prompt-embedded LoRA tag parsing for server APIs.
    if (!request.gen_params.resolve_and_validate(IMG_GEN, "", runtime.ctx_params->hires_upscalers_dir, true)) {
        error_message = "invalid params";
        return false;
    }

    return validate_server_img_gen_request(runtime, request, error_message);
}

static bool execute_sync_img_gen_request(ServerRuntime& runtime,
                                         ImgGenJobRequest& request,
                                         SDImageVec& results,
                                         std::string& error_message) {
    return generate_server_images(runtime.sd_ctx, request, results, error_message);
}

constexpr double k_openai_default_video_seconds = 4.0;
// Matches the core sd::VideoConfig default used when neither the request nor
// the server defaults set fps.
constexpr int k_default_video_fps = 16;

static void send_openai_error(httplib::Response& res,
                              int status,
                              const std::string& message,
                              const std::string& code  = "",
                              const std::string& param = "") {
    res.status = status;
    res.set_content(json({{"error",
                           {{"message", message},
                            {"type", status >= 500 ? "server_error" : "invalid_request_error"},
                            {"param", param.empty() ? json(nullptr) : json(param)},
                            {"code", code.empty() ? json(nullptr) : json(code)}}}})
                        .dump(),
                    "application/json");
}

static bool parse_video_size(const std::string& size, int& width, int& height) {
    auto pos = size.find('x');
    if (pos == std::string::npos) {
        return false;
    }
    const std::string width_text  = size.substr(0, pos);
    const std::string height_text = size.substr(pos + 1);
    try {
        size_t width_used  = 0;
        size_t height_used = 0;
        width              = std::stoi(width_text, &width_used);
        height             = std::stoi(height_text, &height_used);
        return width_used == width_text.size() && height_used == height_text.size() && width > 0 && height > 0;
    } catch (...) {
        return false;
    }
}

static bool parse_video_seconds(const json& value, double& seconds) {
    try {
        if (value.is_number()) {
            seconds = value.get<double>();
        } else if (value.is_string()) {
            const auto& text = value.get_ref<const std::string&>();
            size_t used      = 0;
            seconds          = std::stod(text, &used);
            if (used != text.size()) {
                return false;
            }
        } else {
            return false;
        }
    } catch (...) {
        return false;
    }
    return std::isfinite(seconds) && seconds > 0;
}

static std::string format_video_seconds(double seconds) {
    const double rounded = std::round(seconds);
    if (std::fabs(seconds - rounded) < 0.005) {
        return std::to_string(static_cast<long long>(rounded));
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << seconds;
    std::string text = oss.str();
    text.erase(text.find_last_not_of('0') + 1);
    return text;
}

static bool is_remote_url(const std::string& value) {
    return value.rfind("http://", 0) == 0 || value.rfind("https://", 0) == 0;
}

// Maps an OpenAI `POST /v1/videos` request (JSON or multipart) onto the native
// vid_gen body. Fields in <sd_cpp_extra_args> override the mapped OpenAI fields,
// matching the image endpoints.
static bool build_openai_video_request(const httplib::Request& req,
                                       ServerRuntime& runtime,
                                       json& body,
                                       std::string& model,
                                       std::string& error_message,
                                       std::string& error_param) {
    std::string prompt;
    std::string size;
    json seconds_value;
    std::string input_reference;

    if (req.is_multipart_form_data()) {
        prompt = req.form.get_field("prompt");
        model  = req.form.get_field("model");
        size   = req.form.get_field("size");
        if (req.form.has_field("seconds")) {
            seconds_value = req.form.get_field("seconds");
        }
        if (req.form.has_file("input_reference")) {
            auto file       = req.form.get_file("input_reference");
            input_reference = base64_encode(file.content.data(), file.content.size());
        } else if (req.form.has_field("input_reference")) {
            input_reference = req.form.get_field("input_reference");
        }
    } else {
        if (req.body.empty()) {
            error_message = "empty body";
            return false;
        }
        json j = json::parse(req.body);
        if (!j.is_object()) {
            error_message = "request body must be a JSON object";
            return false;
        }
        prompt = j.value("prompt", "");
        model  = j.value("model", "");
        size   = j.value("size", "");
        if (auto seconds = j.find("seconds"); seconds != j.end() && !seconds->is_null()) {
            seconds_value = *seconds;
        }
        if (auto ref = j.find("input_reference"); ref != j.end() && !ref->is_null()) {
            if (ref->is_string()) {
                input_reference = ref->get<std::string>();
            } else if (ref->is_object() && ref->contains("image_url") && ref->at("image_url").is_string()) {
                input_reference = ref->at("image_url").get<std::string>();
            } else {
                error_message = "input_reference must be an image data URL, a base64 string, or {\"image_url\": \"data:...\"}";
                error_param   = "input_reference";
                return false;
            }
        }
    }

    if (is_remote_url(input_reference)) {
        error_message = "remote input_reference URLs are not supported; upload the file or send a data URL";
        error_param   = "input_reference";
        return false;
    }
    if (prompt.empty()) {
        error_message = "prompt required";
        error_param   = "prompt";
        return false;
    }

    std::string sd_cpp_extra_args_str = extract_and_remove_sd_cpp_extra_args(prompt);

    body           = json::object();
    body["prompt"] = prompt;
    if (!size.empty()) {
        int width  = 0;
        int height = 0;
        if (!parse_video_size(size, width, height)) {
            error_message = "size must be WIDTHxHEIGHT, for example 832x480";
            error_param   = "size";
            return false;
        }
        body["width"]  = width;
        body["height"] = height;
    }
    if (!input_reference.empty()) {
        body["init_image"] = input_reference;
    }
    if (!sd_cpp_extra_args_str.empty()) {
        json extra_args = json::parse(sd_cpp_extra_args_str, nullptr, false);
        if (extra_args.is_discarded() || !extra_args.is_object()) {
            error_message = "invalid sd_cpp_extra_args";
            return false;
        }
        body.update(extra_args);
    }
    // OpenAI clients expect MP4 from /content; fall back to the native default otherwise.
    if (!body.contains("output_format") && !video_ffmpeg_path().empty()) {
        body["output_format"] = "mp4";
    }

    if (!body.contains("video_frames")) {
        double seconds = k_openai_default_video_seconds;
        if (!seconds_value.is_null() && !parse_video_seconds(seconds_value, seconds)) {
            error_message = "seconds must be a positive number";
            error_param   = "seconds";
            return false;
        }
        int fps = k_default_video_fps;
        if (body.contains("fps") && body["fps"].is_number_integer()) {
            fps = body["fps"].get<int>();
        } else if (!body.contains("model")) {
            std::shared_lock<std::shared_mutex> lock(runtime.models->model_mutex);
            fps = runtime.default_gen_params->fps.value_or(fps);
        }
        if (fps <= 0) {
            error_message = "fps must be positive";
            return false;
        }
        const double frames = std::round(seconds * fps);
        if (frames > std::numeric_limits<int>::max()) {
            error_message = "seconds is too large";
            error_param   = "seconds";
            return false;
        }
        body["video_frames"] = std::max(1, static_cast<int>(frames));
    }
    return true;
}

static const char* openai_video_status(AsyncJobStatus status) {
    switch (status) {
        case AsyncJobStatus::Queued:
            return "queued";
        case AsyncJobStatus::Generating:
            return "in_progress";
        case AsyncJobStatus::Completed:
            return "completed";
        default:
            return "failed";
    }
}

// Callers must hold manager.mutex.
static json make_openai_video_json(const AsyncJobManager& manager, const AsyncGenerationJob& job) {
    const json& meta = job.openai_video;

    int progress = 0;
    if (job.status == AsyncJobStatus::Completed) {
        progress = 100;
    } else if (job.status == AsyncJobStatus::Generating) {
        std::lock_guard<std::mutex> lock(job.progress_mutex);
        if (job.progress.total > 0) {
            progress = static_cast<int>(std::clamp<int64_t>(job.progress.completed * 100 / job.progress.total, 0, 99));
        }
    }

    json seconds = meta.value("seconds", json(nullptr));
    if (job.status == AsyncJobStatus::Completed && job.result_fps > 0 && job.result_frame_count > 0) {
        seconds = format_video_seconds(static_cast<double>(job.result_frame_count) / job.result_fps);
    }

    json expires_at = nullptr;
    json error      = nullptr;
    if (job.completed_at != 0) {
        const int64_t ttl_seconds = job.status == AsyncJobStatus::Completed ? manager.completed_ttl_seconds
                                                                            : manager.failed_ttl_seconds;
        expires_at                = job.completed_at / 1000 + ttl_seconds;
    }
    if (job.status == AsyncJobStatus::Failed || job.status == AsyncJobStatus::Cancelled) {
        std::string code = job.error_code;
        if (code.empty()) {
            code = job.status == AsyncJobStatus::Cancelled ? "cancelled" : "generation_failed";
        }
        error = {{"code", code}, {"message", job.error_message}};
    }

    return {
        {"id", job.id},
        {"object", "video"},
        {"model", meta.value("model", "sd-cpp-local")},
        {"status", openai_video_status(job.status)},
        {"progress", progress},
        {"created_at", job.created_at / 1000},
        {"completed_at", job.completed_at == 0 ? json(nullptr) : json(job.completed_at / 1000)},
        {"expires_at", expires_at},
        {"size", meta.value("size", json(nullptr))},
        {"seconds", seconds},
        {"quality", "standard"},
        {"remixed_from_video_id", nullptr},
        {"output_format", meta.value("output_format", json(nullptr))},
        {"error", error},
    };
}

// Callers must hold manager.mutex. Writes a 404 response when the video is unknown.
static std::shared_ptr<AsyncGenerationJob> find_openai_video(AsyncJobManager& manager,
                                                             const std::string& video_id,
                                                             httplib::Response& res) {
    purge_expired_jobs(manager);
    auto it = manager.jobs.find(video_id);
    if (it != manager.jobs.end() && it->second->kind == AsyncJobKind::VidGen && !it->second->openai_video.is_null()) {
        return it->second;
    }
    if (manager.expired_jobs.find(video_id) != manager.expired_jobs.end()) {
        send_openai_error(res, 404, "video '" + video_id + "' has expired", "video_expired");
    } else {
        send_openai_error(res, 404, "video '" + video_id + "' not found", "video_not_found");
    }
    return nullptr;
}

static void register_openai_video_endpoints(httplib::Server& svr, RuntimeRoutes& routes, ServerRuntime* runtime) {
    routes.post("/v1/videos", [runtime](const httplib::Request& req, httplib::Response& res) {
        try {
            json body;
            std::string model;
            std::string error_message;
            std::string error_param;
            if (!build_openai_video_request(req, *runtime, body, model, error_message, error_param)) {
                send_openai_error(res, 400, error_message, "", error_param);
                return;
            }

            int error_status = 500;
            json error_body;
            auto job = enqueue_generation_job(
                *runtime, std::move(body), VID_GEN, error_status, error_body, [&](AsyncGenerationJob& queued) {
                    const auto& params  = queued.vid_gen.gen_params;
                    const int fps       = std::max(1, params.fps.value_or(k_default_video_fps));
                    const int width     = params.get_requested_width();
                    const int height    = params.get_requested_height();
                    queued.openai_video = {
                        {"model", model.empty() ? "sd-cpp-local" : model},
                        {"size", width > 0 && height > 0 ? json(std::to_string(width) + "x" + std::to_string(height))
                                                         : json(nullptr)},
                        {"seconds", format_video_seconds(static_cast<double>(params.video_frames.value_or(1)) / fps)},
                        {"output_format", queued.vid_gen.output_format},
                    };
                });
            if (!job) {
                std::string message = "video generation request failed";
                std::string code;
                if (error_body.is_object()) {
                    message = error_body.value("error", message);
                    code    = error_body.value("code", "");
                }
                send_openai_error(res, error_status, message, code);
                return;
            }

            AsyncJobManager& manager = *runtime->async_job_manager;
            std::lock_guard<std::mutex> lock(manager.mutex);
            res.status = 200;
            res.set_content(make_openai_video_json(manager, *job).dump(), "application/json");
        } catch (const json::exception& error) {
            send_openai_error(res, 400, std::string("invalid request: ") + error.what());
        } catch (const std::exception& error) {
            send_openai_error(res, 500, error.what(), "server_error");
        }
    });

    // Polling routes skip RuntimeRoutes so they stay responsive while a model loads.
    svr.Get("/v1/videos", [runtime](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Cache-Control", "no-store");
        int limit = 20;
        if (req.has_param("limit")) {
            try {
                limit = std::stoi(req.get_param_value("limit"));
            } catch (...) {
                limit = 0;
            }
            if (limit < 1 || limit > 100) {
                send_openai_error(res, 400, "limit must be between 1 and 100", "", "limit");
                return;
            }
        }
        const std::string order = req.has_param("order") ? req.get_param_value("order") : "desc";
        if (order != "asc" && order != "desc") {
            send_openai_error(res, 400, "order must be 'asc' or 'desc'", "", "order");
            return;
        }
        const std::string after = req.get_param_value("after");

        AsyncJobManager& manager = *runtime->async_job_manager;
        std::lock_guard<std::mutex> lock(manager.mutex);
        purge_expired_jobs(manager);

        std::vector<std::shared_ptr<AsyncGenerationJob>> videos;
        for (const auto& entry : manager.jobs) {
            if (entry.second->kind == AsyncJobKind::VidGen && !entry.second->openai_video.is_null()) {
                videos.push_back(entry.second);
            }
        }
        std::sort(videos.begin(), videos.end(), [&](const auto& a, const auto& b) {
            if (a->created_at != b->created_at) {
                return order == "asc" ? a->created_at < b->created_at : a->created_at > b->created_at;
            }
            return order == "asc" ? a->id < b->id : a->id > b->id;
        });

        size_t start = 0;
        if (!after.empty()) {
            auto it = std::find_if(videos.begin(), videos.end(), [&](const auto& job) { return job->id == after; });
            start   = it == videos.end() ? videos.size() : static_cast<size_t>(it - videos.begin()) + 1;
        }
        const size_t end = std::min(videos.size(), start + static_cast<size_t>(limit));

        json data = json::array();
        for (size_t i = start; i < end; ++i) {
            data.push_back(make_openai_video_json(manager, *videos[i]));
        }
        json out = {
            {"object", "list"},
            {"data", data},
            {"first_id", data.empty() ? json(nullptr) : data.front()["id"]},
            {"last_id", data.empty() ? json(nullptr) : data.back()["id"]},
            {"has_more", end < videos.size()},
        };
        res.status = 200;
        res.set_content(out.dump(), "application/json");
    });

    svr.Get(R"(/v1/videos/([A-Za-z0-9_\-]+))", [runtime](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Cache-Control", "no-store");
        AsyncJobManager& manager = *runtime->async_job_manager;
        std::lock_guard<std::mutex> lock(manager.mutex);
        auto job = find_openai_video(manager, req.matches[1], res);
        if (!job) {
            return;
        }
        res.status = 200;
        res.set_content(make_openai_video_json(manager, *job).dump(), "application/json");
    });

    svr.Get(R"(/v1/videos/([A-Za-z0-9_\-]+)/content)", [runtime](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Cache-Control", "no-store");
        const std::string variant = req.has_param("variant") ? req.get_param_value("variant") : "video";
        if (variant != "video") {
            send_openai_error(res, 400, "variant '" + variant + "' is not supported; only 'video' is available", "unsupported_variant", "variant");
            return;
        }

        const std::string video_id = req.matches[1];
        std::string media_b64;
        std::string mime_type;
        std::string output_format;
        {
            AsyncJobManager& manager = *runtime->async_job_manager;
            std::lock_guard<std::mutex> lock(manager.mutex);
            auto job = find_openai_video(manager, video_id, res);
            if (!job) {
                return;
            }
            if (job->status != AsyncJobStatus::Completed) {
                send_openai_error(res, 400, std::string("video is not ready; status is ") + openai_video_status(job->status), "video_not_ready");
                return;
            }
            media_b64     = job->result_media_b64;
            mime_type     = job->result_media_mime_type;
            output_format = job->openai_video.value("output_format", "webm");
        }

        std::vector<uint8_t> bytes = decode_base64_bytes(media_b64);
        if (bytes.empty()) {
            send_openai_error(res, 500, "video content is unavailable", "server_error");
            return;
        }
        res.status = 200;
        res.set_header("Content-Disposition", "attachment; filename=\"" + video_id + "." + output_format + "\"");
        res.set_content(std::string(bytes.begin(), bytes.end()), mime_type.empty() ? "application/octet-stream" : mime_type);
    });

    svr.Delete(R"(/v1/videos/([A-Za-z0-9_\-]+))", [runtime](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Cache-Control", "no-store");
        const std::string video_id = req.matches[1];
        AsyncJobManager& manager   = *runtime->async_job_manager;
        std::lock_guard<std::mutex> lock(manager.mutex);
        auto job = find_openai_video(manager, video_id, res);
        if (!job) {
            return;
        }
        if (job->status == AsyncJobStatus::Queued) {
            cancel_queued_job(manager, *job);
        } else if (job->status == AsyncJobStatus::Generating) {
            // The worker keeps its own reference and drops the result once it sees the job is gone.
            job->cancel_requested.store(true);
        }
        manager.jobs.erase(video_id);
        res.status = 200;
        res.set_content(json({{"id", video_id}, {"object", "video.deleted"}, {"deleted", true}}).dump(), "application/json");
    });
}

void register_openai_api_endpoints(httplib::Server& svr, ServerRuntime& rt) {
    ServerRuntime* runtime = &rt;
    RuntimeRoutes routes(svr, rt);

    routes.get("/v1/models", [runtime](const httplib::Request&, httplib::Response& res) {
        json r;
        r["data"] = json::array();
        if (has_current_model(*runtime)) {
            r["data"].push_back({{"id", "sd-cpp-local"}, {"object", "model"}, {"owned_by", "local"}});
        }
        res.set_content(r.dump(), "application/json");
    });

    routes.post("/v1/images/generations", [runtime](const httplib::Request& req, httplib::Response& res) {
        try {
            if (!runtime_supports_generation_mode(*runtime, IMG_GEN)) {
                res.status = 400;
                res.set_content(json({{"error", unsupported_generation_mode_error(IMG_GEN)}}).dump(), "application/json");
                return;
            }

            ImgGenJobRequest request;
            std::string error_message;
            if (!build_openai_generation_request(req, *runtime, request, error_message)) {
                res.status = 400;
                res.set_content(json({{"error", error_message}}).dump(), "application/json");
                return;
            }

            LOG_DEBUG("%s\n", request.gen_params.to_string().c_str());

            SDImageVec results;
            if (!execute_sync_img_gen_request(*runtime, request, results, error_message)) {
                res.status = 500;
                res.set_content(json({{"error", error_message}}).dump(), "application/json");
                return;
            }

            json out;
            out["created"]       = static_cast<long long>(std::time(nullptr));
            out["data"]          = json::array();
            out["output_format"] = request.output_format;

            int result_count = results.count();

            for (int i = 0; i < result_count; ++i) {
                if (results[i].data == nullptr) {
                    continue;
                }
                std::string params = request.gen_params.embed_image_metadata
                                         ? results.generation_info(i)
                                         : "";
                auto image_bytes   = encode_image_to_vector(request.output_format == "jpeg"
                                                                ? EncodedImageFormat::JPEG
                                                            : request.output_format == "webp"
                                                                ? EncodedImageFormat::WEBP
                                                                : EncodedImageFormat::PNG,
                                                            results[i].data,
                                                            results[i].width,
                                                            results[i].height,
                                                            results[i].channel,
                                                            params,
                                                            request.output_compression);
                if (image_bytes.empty()) {
                    LOG_ERROR("write image to mem failed");
                    continue;
                }

                json item;
                item["b64_json"]        = base64_encode(image_bytes);
                item["generation_info"] = results.generation_info(i);
                out["data"].push_back(item);
            }

            res.set_content(out.dump(), "application/json");
            res.status = 200;

        } catch (const std::exception& e) {
            res.status = 500;
            json err;
            err["error"]   = "server_error";
            err["message"] = e.what();
            res.set_content(err.dump(), "application/json");
        }
    });

    routes.post("/v1/images/edits", [runtime](const httplib::Request& req, httplib::Response& res) {
        try {
            if (!runtime_supports_generation_mode(*runtime, IMG_GEN)) {
                res.status = 400;
                res.set_content(json({{"error", unsupported_generation_mode_error(IMG_GEN)}}).dump(), "application/json");
                return;
            }

            ImgGenJobRequest request;
            std::string error_message;
            if (!build_openai_edit_request(req, *runtime, request, error_message)) {
                res.status = 400;
                res.set_content(json({{"error", error_message}}).dump(), "application/json");
                return;
            }

            LOG_DEBUG("%s\n", request.gen_params.to_string().c_str());

            SDImageVec results;
            if (!execute_sync_img_gen_request(*runtime, request, results, error_message)) {
                res.status = 500;
                res.set_content(json({{"error", error_message}}).dump(), "application/json");
                return;
            }

            json out;
            out["created"]       = static_cast<long long>(std::time(nullptr));
            out["data"]          = json::array();
            out["output_format"] = request.output_format;

            int result_count = results.count();

            for (int i = 0; i < result_count; ++i) {
                if (results[i].data == nullptr) {
                    continue;
                }
                std::string params = request.gen_params.embed_image_metadata
                                         ? results.generation_info(i)
                                         : "";
                auto image_bytes   = encode_image_to_vector(request.output_format == "jpeg" ? EncodedImageFormat::JPEG : EncodedImageFormat::PNG,
                                                            results[i].data,
                                                            results[i].width,
                                                            results[i].height,
                                                            results[i].channel,
                                                            params,
                                                            request.output_compression);
                json item;
                item["b64_json"]        = base64_encode(image_bytes);
                item["generation_info"] = results.generation_info(i);
                out["data"].push_back(item);
            }

            res.set_content(out.dump(), "application/json");
            res.status = 200;

        } catch (const std::exception& e) {
            res.status = 500;
            json err;
            err["error"]   = "server_error";
            err["message"] = e.what();
            res.set_content(err.dump(), "application/json");
        }
    });

    register_openai_video_endpoints(svr, routes, runtime);
}
