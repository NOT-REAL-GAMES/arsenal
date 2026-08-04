#pragma once

#include <cstddef>
#include <vector>

namespace arsenal {

struct DynamicResolutionConfig {
    float targetMilliseconds{8.333F};
    float minimumScale{0.67F};
    float maximumScale{1.0F};
    float hysteresisMilliseconds{0.20F};
    float maximumStep{0.05F};
    float historyResetThreshold{0.08F};
    std::size_t averagingWindow{16};
};

struct DynamicResolutionResult {
    float scale{1.0F};
    float averagedGpuMilliseconds{};
    bool historyInvalidated{};
};

class DynamicResolutionController {
  public:
    explicit DynamicResolutionController(DynamicResolutionConfig config = {});

    [[nodiscard]] DynamicResolutionResult update(float gpuMilliseconds);
    void reset(float scale = 1.0F);
    [[nodiscard]] float scale() const {
        return scale_;
    }

  private:
    DynamicResolutionConfig config_;
    float scale_{1.0F};
    float sampleSum_{};
    std::size_t cursor_{};
    std::size_t sampleCount_{};
    std::vector<float> samples_;
};

} // namespace arsenal
