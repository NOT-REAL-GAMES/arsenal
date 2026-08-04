#include "arsenal/dynamic_resolution.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace arsenal {

DynamicResolutionController::DynamicResolutionController(DynamicResolutionConfig config) : config_(config) {
    if (config_.targetMilliseconds <= 0.0F || config_.minimumScale <= 0.0F ||
        config_.minimumScale > config_.maximumScale || config_.maximumScale > 1.0F ||
        config_.averagingWindow == 0) {
        throw std::invalid_argument("invalid dynamic-resolution configuration");
    }
    samples_.resize(config_.averagingWindow);
    reset();
}

DynamicResolutionResult DynamicResolutionController::update(float gpuMilliseconds) {
    if (!std::isfinite(gpuMilliseconds) || gpuMilliseconds <= 0.0F) {
        return {scale_, sampleCount_ == 0 ? 0.0F : sampleSum_ / static_cast<float>(sampleCount_), false};
    }

    if (sampleCount_ < samples_.size()) {
        samples_[cursor_] = gpuMilliseconds;
        sampleSum_ += gpuMilliseconds;
        ++sampleCount_;
    } else {
        sampleSum_ -= samples_[cursor_];
        samples_[cursor_] = gpuMilliseconds;
        sampleSum_ += gpuMilliseconds;
    }
    cursor_ = (cursor_ + 1) % samples_.size();

    const float average = sampleSum_ / static_cast<float>(sampleCount_);
    const float oldScale = scale_;
    if (average > config_.targetMilliseconds + config_.hysteresisMilliseconds) {
        const float desired = scale_ * std::sqrt(config_.targetMilliseconds / average);
        scale_ = std::max(scale_ - config_.maximumStep, desired);
    } else if (average < config_.targetMilliseconds - config_.hysteresisMilliseconds) {
        const float desired = scale_ * std::sqrt(config_.targetMilliseconds / average);
        scale_ = std::min(scale_ + config_.maximumStep, desired);
    }
    scale_ = std::clamp(scale_, config_.minimumScale, config_.maximumScale);

    const bool resetHistory = std::abs(scale_ - oldScale) >= config_.historyResetThreshold;
    return {scale_, average, resetHistory};
}

void DynamicResolutionController::reset(float scale) {
    scale_ = std::clamp(scale, config_.minimumScale, config_.maximumScale);
    std::fill(samples_.begin(), samples_.end(), 0.0F);
    sampleSum_ = 0.0F;
    sampleCount_ = 0;
    cursor_ = 0;
}

} // namespace arsenal
