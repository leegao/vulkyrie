#pragma once

#include <string>
#include <string_view>

namespace mali {

/// Canonical Bifrost/Valhall LLVM intrinsic naming and classification helpers.
///
/// DDK r54p3 emits symbolic `@llvm.bifrost.*` names (e.g., `@llvm.bifrost.ld.var.v4f32`),
/// whereas r55p0 dumps use numeric intrinsic IDs (e.g., `@llvm.bifrost.2667.v4f32`).
/// All downstream passes should query these predicates so they remain agnostic
/// to symbolic vs. numeric naming across compiler reference modes.
namespace intrinsics {

inline bool startsWith(std::string_view S, std::string_view Prefix) {
    return S.size() >= Prefix.size() && S.compare(0, Prefix.size(), Prefix) == 0;
}

inline std::string getAttributeIndex(bool ReferenceR55p0) {
    return ReferenceR55p0 ? "llvm.bifrost.2587" : "llvm.bifrost.get.attribute.index";
}

inline std::string getBufferOf(bool ReferenceR55p0) {
    return ReferenceR55p0 ? "llvm.bifrost.2588" : "llvm.bifrost.get.buffer.of";
}

inline std::string getCumulativeCoverage(bool ReferenceR55p0) {
    return ReferenceR55p0 ? "llvm.bifrost.2590" : "llvm.bifrost.get.cumulative.coverage";
}

inline std::string getSampleCentroidId(bool ReferenceR55p0) {
    return ReferenceR55p0 ? "llvm.bifrost.2610" : "llvm.bifrost.get.sample.centroid.id";
}

inline std::string getInternalBlendDescriptor(bool ReferenceR55p0) {
    return ReferenceR55p0 ? "llvm.bifrost.2598" : "llvm.bifrost.get.internal.blend.descriptor";
}

inline std::string ldVar(const std::string& TypeSuffix, bool ReferenceR55p0) {
    return (ReferenceR55p0 ? "llvm.bifrost.2667." : "llvm.bifrost.ld.var.") + TypeSuffix;
}

inline std::string ldUniform(const std::string& TypeSuffix, bool ReferenceR55p0) {
    return (ReferenceR55p0 ? "llvm.bifrost.2665." : "llvm.bifrost.ld.uniform.") + TypeSuffix;
}

inline std::string blend(const std::string& TypeSuffix, bool ReferenceR55p0) {
    return (ReferenceR55p0 ? "llvm.bifrost.2479." : "llvm.bifrost.blend.") + TypeSuffix;
}

inline std::string textureConv2D(bool ReferenceR55p0) {
    return ReferenceR55p0 ? "llvm.mali.tex.2d.v4f32" : "llvm.bifrost.texture.conv.v4f32.f32";
}

inline std::string discard(bool ReferenceR55p0) {
    return ReferenceR55p0 ? "llvm.bifrost.2508" : "llvm.bifrost.discard";
}

inline std::string atest(bool ReferenceR55p0) {
    return ReferenceR55p0 ? "llvm.bifrost.2473.f16" : "llvm.bifrost.atest.f16";
}

inline bool isAttrIndex(std::string_view Name) {
    return Name == "llvm.bifrost.2587" || Name == "llvm.bifrost.get.attribute.index";
}

inline bool isBufferOf(std::string_view Name) {
    return Name == "llvm.bifrost.2588" || Name == "llvm.bifrost.get.buffer.of";
}

inline bool isCumulativeCoverage(std::string_view Name) {
    return Name == "llvm.bifrost.2590" || Name == "llvm.bifrost.get.cumulative.coverage";
}

inline bool isSampleCentroidId(std::string_view Name) {
    return Name == "llvm.bifrost.2610" || Name == "llvm.bifrost.get.sample.centroid.id";
}

inline bool isBlendDescriptor(std::string_view Name) {
    return Name == "llvm.bifrost.2598" || Name == "llvm.bifrost.get.internal.blend.descriptor";
}

inline bool isLdVar(std::string_view Name) {
    return startsWith(Name, "llvm.bifrost.2667") ||
           (startsWith(Name, "llvm.bifrost.ld.var.") && !startsWith(Name, "llvm.bifrost.ld.var.sys"));
}

inline bool isLdUniform(std::string_view Name) {
    return startsWith(Name, "llvm.bifrost.2665") || startsWith(Name, "llvm.bifrost.ld.uniform");
}

inline bool isLdUniformScalarF32(std::string_view Name) {
    return Name == "llvm.bifrost.2665.f32" || Name == "llvm.bifrost.ld.uniform.f32";
}

inline bool isLdUniformV4F32(std::string_view Name) {
    return Name == "llvm.bifrost.2665.v4f32" || Name == "llvm.bifrost.ld.uniform.v4f32";
}

inline bool isLdUniformV3F32(std::string_view Name) {
    return Name == "llvm.bifrost.2665.v3f32" || Name == "llvm.bifrost.ld.uniform.v3f32";
}

inline bool isLdUniformV2F32(std::string_view Name) {
    return Name == "llvm.bifrost.2665.v2f32" || Name == "llvm.bifrost.ld.uniform.v2f32";
}

inline bool isBlend(std::string_view Name) {
    return startsWith(Name, "llvm.bifrost.2479") || startsWith(Name, "llvm.bifrost.blend");
}

inline bool isDiscard(std::string_view Name) {
    return Name == "llvm.bifrost.2508" || Name == "llvm.bifrost.discard" || Name == "llvm.mali.discard";
}

inline bool isAtest(std::string_view Name) {
    return startsWith(Name, "llvm.bifrost.2473") || startsWith(Name, "llvm.bifrost.atest");
}

inline bool isTexture2D(std::string_view Name) {
    return startsWith(Name, "llvm.mali.tex.2d") || startsWith(Name, "llvm.bifrost.texture.conv") || startsWith(Name, "llvm.bifrost.texture.v4f32");
}

inline bool isResourceHandle(std::string_view Name) {
    return isAttrIndex(Name) || isBufferOf(Name) || isCumulativeCoverage(Name) ||
           isSampleCentroidId(Name) || isBlendDescriptor(Name);
}

} // namespace intrinsics
} // namespace mali
