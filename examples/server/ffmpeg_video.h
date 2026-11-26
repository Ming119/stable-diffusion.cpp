#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "common/resource_owners.hpp"

// Runs `<ffmpeg_path> -version`. Returns false with error_message set when the
// executable cannot be started or exits with a non-zero status.
bool probe_ffmpeg(const std::string& ffmpeg_path, std::string& error_message);

// Encodes frames (and optional audio) to MP4 (H.264 yuv420p, AAC) with an
// external ffmpeg executable. quality follows the other video encoders:
// 0..100, higher is better. Returns an empty vector with error_message set on failure.
std::vector<uint8_t> encode_mp4_with_ffmpeg(const std::string& ffmpeg_path,
                                            const SDImage* frames,
                                            int frame_count,
                                            int fps,
                                            int quality,
                                            const SDAudio* audio,
                                            std::string& error_message);
