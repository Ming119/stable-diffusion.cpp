#include "ffmpeg_video.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>

#include "common/media_io.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
extern char** environ;
#endif

namespace fs = std::filesystem;

namespace {

    constexpr size_t k_max_reported_log_bytes = 2000;

#ifdef _WIN32
    std::wstring utf8_to_wide(const std::string& text) {
        if (text.empty()) {
            return {};
        }
        const int size = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
        std::wstring wide(static_cast<size_t>(size), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), wide.data(), size);
        return wide;
    }

    // Quotes one argument so CommandLineToArgvW (and the MSVC CRT) parse it back verbatim.
    void append_quoted_argument(std::wstring& command_line, const std::wstring& argument) {
        if (!command_line.empty()) {
            command_line += L' ';
        }
        if (!argument.empty() && argument.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
            command_line += argument;
            return;
        }
        command_line += L'"';
        size_t backslashes = 0;
        for (wchar_t c : argument) {
            if (c == L'\\') {
                ++backslashes;
                continue;
            }
            if (c == L'"') {
                command_line.append(backslashes * 2 + 1, L'\\');
            } else {
                command_line.append(backslashes, L'\\');
            }
            backslashes = 0;
            command_line += c;
        }
        command_line.append(backslashes * 2, L'\\');
        command_line += L'"';
    }
#endif

    // Runs args[0] (searched on PATH) without a shell; stdout and stderr go to log_path.
    bool run_process(const std::vector<std::string>& args, const fs::path& log_path, int& exit_code, std::string& error_message) {
#ifdef _WIN32
        std::wstring command_line;
        for (const auto& arg : args) {
            append_quoted_argument(command_line, utf8_to_wide(arg));
        }

        SECURITY_ATTRIBUTES inherit = {sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
        HANDLE log_handle           = CreateFileW(log_path.wstring().c_str(), GENERIC_WRITE, FILE_SHARE_READ, &inherit,
                                                  CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        HANDLE null_handle          = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (log_handle == INVALID_HANDLE_VALUE || null_handle == INVALID_HANDLE_VALUE) {
            if (log_handle != INVALID_HANDLE_VALUE)
                CloseHandle(log_handle);
            if (null_handle != INVALID_HANDLE_VALUE)
                CloseHandle(null_handle);
            error_message = "could not create ffmpeg log file";
            return false;
        }

        // Limit inheritance to the two redirected handles so ffmpeg does not keep
        // the server's sockets or other inheritable handles alive.
        HANDLE inherited[] = {log_handle, null_handle};
        SIZE_T attr_size   = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
        std::vector<char> attr_buffer(attr_size);
        auto* attrs        = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buffer.data());
        const bool attr_ok = InitializeProcThreadAttributeList(attrs, 1, 0, &attr_size) &&
                             UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited,
                                                       sizeof(inherited), nullptr, nullptr);

        STARTUPINFOEXW startup         = {};
        startup.StartupInfo.cb         = sizeof(startup);
        startup.StartupInfo.dwFlags    = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput  = null_handle;
        startup.StartupInfo.hStdOutput = log_handle;
        startup.StartupInfo.hStdError  = log_handle;
        startup.lpAttributeList        = attr_ok ? attrs : nullptr;

        PROCESS_INFORMATION process = {};
        const BOOL started          = attr_ok && CreateProcessW(nullptr, command_line.data(), nullptr, nullptr, TRUE,
                                                                CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr,
                                                                nullptr, &startup.StartupInfo, &process);
        const DWORD start_error     = started ? 0 : GetLastError();
        if (attr_ok) {
            DeleteProcThreadAttributeList(attrs);
        }
        CloseHandle(log_handle);
        CloseHandle(null_handle);
        if (!started) {
            error_message = "could not start '" + args.front() + "' (Windows error " + std::to_string(start_error) + ")";
            return false;
        }

        WaitForSingleObject(process.hProcess, INFINITE);
        DWORD status = 1;
        GetExitCodeProcess(process.hProcess, &status);
        CloseHandle(process.hThread);
        CloseHandle(process.hProcess);
        exit_code = static_cast<int>(status);
        return true;
#else
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
        posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO);

        std::vector<char*> argv;
        for (const auto& arg : args) {
            argv.push_back(const_cast<char*>(arg.c_str()));
        }
        argv.push_back(nullptr);

        pid_t pid       = 0;
        const int spawn = posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ);
        posix_spawn_file_actions_destroy(&actions);
        if (spawn != 0) {
            error_message = "could not start '" + args.front() + "' (errno " + std::to_string(spawn) + ")";
            return false;
        }

        int status = 0;
        while (waitpid(pid, &status, 0) < 0) {
            if (errno != EINTR) {
                error_message = "could not wait for ffmpeg";
                return false;
            }
        }
        exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + (WIFSIGNALED(status) ? WTERMSIG(status) : 0);
        return true;
#endif
    }

    std::string read_log_tail(const fs::path& log_path) {
        std::ifstream file(log_path, std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ')) {
            text.pop_back();
        }
        if (text.size() > k_max_reported_log_bytes) {
            text = "..." + text.substr(text.size() - k_max_reported_log_bytes);
        }
        return text;
    }

    class TempDirectory {
        fs::path path_;

    public:
        TempDirectory() {
            static std::atomic<uint64_t> counter{0};
            std::random_device entropy;
            const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
            std::ostringstream name;
            name << "sdcpp-ffmpeg-" << std::hex << now << "-" << entropy() << "-" << counter++;
            path_ = fs::temp_directory_path() / name.str();
            fs::create_directories(path_);
        }

        ~TempDirectory() {
            std::error_code ignored;
            fs::remove_all(path_, ignored);
        }

        TempDirectory(const TempDirectory&)            = delete;
        TempDirectory& operator=(const TempDirectory&) = delete;

        const fs::path& path() const { return path_; }
    };

    const char* raw_pixel_format(uint32_t channels) {
        switch (channels) {
            case 1:
                return "gray";
            case 3:
                return "rgb24";
            case 4:
                return "rgba";
            default:
                return nullptr;
        }
    }

}  // namespace

bool probe_ffmpeg(const std::string& ffmpeg_path, std::string& error_message) {
    try {
        TempDirectory temp;
        int exit_code = 0;
        if (!run_process({ffmpeg_path, "-hide_banner", "-version"}, temp.path() / "probe.log", exit_code, error_message)) {
            return false;
        }
        if (exit_code != 0) {
            error_message = "'" + ffmpeg_path + " -version' exited with status " + std::to_string(exit_code);
            return false;
        }
        return true;
    } catch (const std::exception& error) {
        error_message = error.what();
        return false;
    }
}

std::vector<uint8_t> encode_mp4_with_ffmpeg(const std::string& ffmpeg_path,
                                            const SDImage* frames,
                                            int frame_count,
                                            int fps,
                                            int quality,
                                            const SDAudio* audio,
                                            std::string& error_message) {
    if (ffmpeg_path.empty()) {
        error_message = "mp4 output requires the server to be started with --ffmpeg";
        return {};
    }
    if (frames == nullptr || frame_count <= 0 || fps <= 0) {
        error_message = "mp4 encoding needs at least one frame and a positive fps";
        return {};
    }

    const uint32_t width    = frames[0].width;
    const uint32_t height   = frames[0].height;
    const uint32_t channels = frames[0].channel;
    const char* pix_fmt     = raw_pixel_format(channels);
    if (width == 0 || height == 0 || pix_fmt == nullptr) {
        error_message = "unsupported frame layout for mp4 encoding";
        return {};
    }
    const size_t frame_bytes = static_cast<size_t>(width) * height * channels;

    try {
        TempDirectory temp;
        const fs::path frames_path = temp.path() / "frames.raw";
        const fs::path audio_path  = temp.path() / "audio.wav";
        const fs::path output_path = temp.path() / "output.mp4";
        const fs::path log_path    = temp.path() / "ffmpeg.log";

        {
            std::ofstream raw(frames_path, std::ios::binary);
            for (int i = 0; i < frame_count; ++i) {
                const SDImage& frame = frames[i];
                if (frame.data == nullptr || frame.width != width || frame.height != height || frame.channel != channels) {
                    error_message = "all frames must share one size and channel count for mp4 encoding";
                    return {};
                }
                raw.write(reinterpret_cast<const char*>(frame.data), static_cast<std::streamsize>(frame_bytes));
            }
            if (!raw) {
                error_message = "could not write frames for ffmpeg";
                return {};
            }
        }

        const bool has_audio = audio != nullptr && audio->data != nullptr && audio->sample_count > 0 &&
                               audio->channels > 0 && audio->sample_rate > 0;
        if (has_audio && !write_wav_to_file(audio_path.u8string(), audio->data, audio->sample_count,
                                            audio->channels, audio->sample_rate)) {
            error_message = "could not write audio for ffmpeg";
            return {};
        }

        // quality 100 -> CRF 18 (visually lossless), quality 0 -> CRF 35.
        const int crf = static_cast<int>(std::lround(35.0 - std::clamp(quality, 0, 100) * 0.17));

        std::vector<std::string> args = {
            ffmpeg_path, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", pix_fmt,
            "-s", std::to_string(width) + "x" + std::to_string(height),
            "-framerate", std::to_string(fps),
            "-i", frames_path.u8string()};
        if (has_audio) {
            args.insert(args.end(), {"-i", audio_path.u8string()});
        }
        args.insert(args.end(), {"-map", "0:v:0"});
        if (has_audio) {
            args.insert(args.end(), {"-map", "1:a:0"});
        }
        // H.264 yuv420p needs even dimensions.
        args.insert(args.end(), {"-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                                 "-c:v", "libx264", "-preset", "medium", "-crf", std::to_string(crf),
                                 "-pix_fmt", "yuv420p"});
        if (has_audio) {
            // Pad audio with silence so the clip always ends with the last video frame.
            args.insert(args.end(), {"-c:a", "aac", "-b:a", "192k", "-af", "apad", "-shortest"});
        }
        args.insert(args.end(), {"-movflags", "+faststart", output_path.u8string()});

        int exit_code = 0;
        if (!run_process(args, log_path, exit_code, error_message)) {
            return {};
        }
        if (exit_code != 0) {
            const std::string log = read_log_tail(log_path);
            error_message         = "ffmpeg exited with status " + std::to_string(exit_code) + (log.empty() ? "" : ": " + log);
            return {};
        }

        std::ifstream encoded(output_path, std::ios::binary);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(encoded)), std::istreambuf_iterator<char>());
        if (bytes.empty()) {
            error_message = "ffmpeg produced no output";
        }
        return bytes;
    } catch (const std::exception& error) {
        error_message = std::string("mp4 encoding failed: ") + error.what();
        return {};
    }
}
