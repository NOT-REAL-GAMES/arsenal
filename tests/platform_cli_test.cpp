#include "platform/cli.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <iterator>
#include <numbers>

TEST_CASE("renderer CLI parses environment and exposure controls", "[cli]") {
    const char* arguments[] = {"arsenal", "--environment",          "studio.hdr", "--environment-intensity",
                               "1.5",     "--environment-rotation", "90",         "--exposure-bias",
                               "-1.25"};
    auto options = arsenal::platform::parseCommandLine(static_cast<int>(std::size(arguments)),
                                                       const_cast<char**>(arguments));
    REQUIRE(options.has_value());
    REQUIRE(options->environment.has_value());
    CHECK(options->environment->filename() == "studio.hdr");
    CHECK(options->environmentIntensity == 1.5F);
    CHECK(options->environmentRotationRadians == Catch::Approx(std::numbers::pi_v<float> / 2.0F));
    CHECK(options->exposureBiasEv == -1.25F);
}

TEST_CASE("renderer CLI captures a screenshot of the final frame", "[cli]") {
    const char* arguments[] = {"arsenal", "--frames", "60", "--screenshot", "shot.png"};
    auto options = arsenal::platform::parseCommandLine(static_cast<int>(std::size(arguments)),
                                                       const_cast<char**>(arguments));
    REQUIRE(options.has_value());
    REQUIRE(options->screenshot.has_value());
    CHECK(options->screenshot->filename() == "shot.png");
    CHECK(options->frames == 60U);

    const char* unbounded[] = {"arsenal", "--screenshot", "shot.png"};
    CHECK_FALSE(arsenal::platform::parseCommandLine(static_cast<int>(std::size(unbounded)),
                                                    const_cast<char**>(unbounded))
                    .has_value());
}

TEST_CASE("renderer CLI rejects invalid environment controls", "[cli]") {
    const char* arguments[] = {"arsenal", "--environment-intensity", "-1"};
    CHECK_FALSE(arsenal::platform::parseCommandLine(static_cast<int>(std::size(arguments)),
                                                    const_cast<char**>(arguments))
                    .has_value());
}

TEST_CASE("renderer CLI toggles split radiance cascades", "[cli]") {
    const char* defaults[] = {"arsenal"};
    auto enabled = arsenal::platform::parseCommandLine(1, const_cast<char**>(defaults));
    REQUIRE(enabled.has_value());
    CHECK(enabled->globalIllumination);

    const char* arguments[] = {"arsenal", "--no-gi"};
    auto disabled = arsenal::platform::parseCommandLine(static_cast<int>(std::size(arguments)),
                                                        const_cast<char**>(arguments));
    REQUIRE(disabled.has_value());
    CHECK_FALSE(disabled->globalIllumination);
}

TEST_CASE("renderer CLI sets per-effect resolution scales", "[cli]") {
    const char* defaults[] = {"arsenal"};
    auto parsed = arsenal::platform::parseCommandLine(1, const_cast<char**>(defaults));
    REQUIRE(parsed.has_value());
    CHECK(parsed->scales == arsenal::RenderScaleConfig{});

    const char* arguments[] = {"arsenal",        "--reflection-scale", "0.5",  "--gi-scale", "0.25",
                               "--shadow-scale", "0.75",               "--refraction-scale", "0.125"};
    auto scaled = arsenal::platform::parseCommandLine(static_cast<int>(std::size(arguments)),
                                                      const_cast<char**>(arguments));
    REQUIRE(scaled.has_value());
    CHECK(scaled->scales.reflections == 0.5F);
    CHECK(scaled->scales.globalIllumination == 0.25F);
    CHECK(scaled->scales.shadows == 0.75F);
    CHECK(scaled->scales.refraction == 0.125F);

    const char* menu[] = {"arsenal", "--settings"};
    auto withMenu = arsenal::platform::parseCommandLine(static_cast<int>(std::size(menu)), const_cast<char**>(menu));
    REQUIRE(withMenu.has_value());
    CHECK(withMenu->settingsMenu);
    CHECK_FALSE(parsed->settingsMenu);

    for (const char* value : {"0.1", "1.5", "0", "half"}) {
        const char* invalid[] = {"arsenal", "--gi-scale", value};
        CHECK_FALSE(arsenal::platform::parseCommandLine(static_cast<int>(std::size(invalid)),
                                                        const_cast<char**>(invalid))
                        .has_value());
    }
}

TEST_CASE("renderer CLI selects the visibility rasterizer", "[cli]") {
    const char* defaults[] = {"arsenal"};
    auto mesh = arsenal::platform::parseCommandLine(1, const_cast<char**>(defaults));
    REQUIRE(mesh.has_value());
    CHECK(mesh->raster.mode == arsenal::RasterMode::Mesh);

    const char* arguments[] = {
        "arsenal", "--raster", "hybrid", "--raster-cluster-pixels", "48", "--raster-triangle-pixels", "2.5"};
    auto hybrid = arsenal::platform::parseCommandLine(static_cast<int>(std::size(arguments)),
                                                      const_cast<char**>(arguments));
    REQUIRE(hybrid.has_value());
    CHECK(hybrid->raster.mode == arsenal::RasterMode::Hybrid);
    CHECK(hybrid->raster.clusterPixels == 48.0F);
    CHECK(hybrid->raster.trianglePixels == 2.5F);

    const char* culling[] = {"arsenal", "--lod-error-pixels", "0.5", "--cull-pixels", "0"};
    auto culled = arsenal::platform::parseCommandLine(static_cast<int>(std::size(culling)),
                                                      const_cast<char**>(culling));
    REQUIRE(culled.has_value());
    CHECK(culled->raster.lodErrorPixels == 0.5F);
    CHECK(culled->raster.cullPixels == 0.0F);
    const char* zeroError[] = {"arsenal", "--lod-error-pixels", "0"};
    CHECK_FALSE(arsenal::platform::parseCommandLine(static_cast<int>(std::size(zeroError)),
                                                    const_cast<char**>(zeroError))
                    .has_value());

    const char* unknown[] = {"arsenal", "--raster", "software"};
    CHECK_FALSE(arsenal::platform::parseCommandLine(static_cast<int>(std::size(unknown)),
                                                    const_cast<char**>(unknown))
                    .has_value());
    const char* zero[] = {"arsenal", "--raster-cluster-pixels", "0"};
    CHECK_FALSE(arsenal::platform::parseCommandLine(static_cast<int>(std::size(zero)), const_cast<char**>(zero))
                    .has_value());
    const char* zeroArea[] = {"arsenal", "--raster-triangle-pixels", "0"};
    CHECK_FALSE(arsenal::platform::parseCommandLine(static_cast<int>(std::size(zeroArea)),
                                                    const_cast<char**>(zeroArea))
                    .has_value());
}
