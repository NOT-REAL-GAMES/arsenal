#ifndef ARSENAL_PROXIMA_GGX_SLANG
#define ARSENAL_PROXIMA_GGX_SLANG

// Proxima diffuse and Schlick-GGX direct lighting, adapted from the lighting model
// presented for The Callisto Protocol. The reference implementation is MIT licensed:
// https://godotshaders.com/shader/proxima-ggx-the-callisto-protocol-light-model/

static const float kProximaInvPi = 0.31830988618379067154;
static const float kProximaSpecularFresnelFalloff = 0.5;

float proximaDistributionGgx(float noH, float perceptualRoughness)
{
    float alpha = perceptualRoughness * perceptualRoughness;
    float alpha2 = alpha * alpha;
    float denominator = 1.0 + (alpha2 - 1.0) * noH * noH;
    return alpha2 * kProximaInvPi / max(denominator * denominator, 1.0e-7);
}

float proximaVisibilitySmithGgx(float noV, float noL, float perceptualRoughness)
{
    float alpha = perceptualRoughness * perceptualRoughness;
    float alpha2 = alpha * alpha;
    float lambdaL = noL + sqrt(max(alpha2 + (1.0 - alpha2) * noL * noL, 1.0e-7));
    float lambdaV = noV + sqrt(max(alpha2 + (1.0 - alpha2) * noV * noV, 1.0e-7));
    return 1.0 / max(lambdaL * lambdaV, 1.0e-7);
}

float3 proximaFresnelSchlick(float loH, float3 f0)
{
    float remappedFalloff = 2.0 * (1.0 - kProximaSpecularFresnelFalloff);
    float grazingScale = saturate(2.0 - remappedFalloff);
    float factor = pow(saturate(1.0 - loH), 5.0 * remappedFalloff);
    return f0 + grazingScale * (1.0 - f0) * factor;
}

float proximaDiffuseResponse(float noL, float backscatter, float perceptualRoughness)
{
    float alpha = perceptualRoughness * perceptualRoughness;
    float safeNoL = max(noL, 1.0e-4);
    float response =
        1.0 + alpha * (-0.55 + 0.19 / safeNoL) * (1.0 - sqrt(saturate(backscatter)));
    return max(response, 0.0);
}

struct ProximaDirectBrdf
{
    float3 diffuse;
    float3 specular;
    float3 fresnel;
    float noL;
};

ProximaDirectBrdf evaluateProximaDirect(float3 normal, float3 view, float3 light,
                                        float3 diffuseColor, float3 f0,
                                        float perceptualRoughness)
{
    ProximaDirectBrdf result;
    result.diffuse = float3(0.0);
    result.specular = float3(0.0);
    result.fresnel = f0;
    result.noL = saturate(dot(normal, light));
    if (result.noL <= 0.0)
        return result;

    float noV = clamp(dot(normal, view), 1.0e-3, 1.0);
    float3 halfVectorSum = view + light;
    float halfVectorLength2 = dot(halfVectorSum, halfVectorSum);
    if (halfVectorLength2 <= 1.0e-8)
        return result;
    float3 halfVector = halfVectorSum * rsqrt(halfVectorLength2);
    float noH = saturate(dot(normal, halfVector));
    float loH = saturate(dot(light, halfVector));
    float backscatter = saturate(dot(-view, light));

    result.fresnel = proximaFresnelSchlick(loH, f0);
    result.specular = proximaDistributionGgx(noH, perceptualRoughness) *
                      proximaVisibilitySmithGgx(noV, result.noL, perceptualRoughness) *
                      result.fresnel;
    result.diffuse = diffuseColor * (1.0 - result.fresnel) * kProximaInvPi *
                     proximaDiffuseResponse(result.noL, backscatter, perceptualRoughness);
    return result;
}

#endif
