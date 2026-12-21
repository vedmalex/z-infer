//! z-infer: Pure-Zig inference engine (0 C/C++, 0 Python, 0 inline asm).

const std = @import("std");

pub const core = struct {
    pub const gguf = @import("core/gguf.zig");
    pub const tokenizer = @import("core/tokenizer.zig");
    pub const kernels = @import("core/kernels.zig");
    pub const vector_index = @import("core/vector_index.zig");
    pub const model_manager = @import("core/model_manager.zig");
    pub const audio = @import("core/audio.zig");
    pub const conformer = @import("core/conformer.zig");
    pub const causal_lm = @import("core/causal_lm.zig");
    pub const safetensors = @import("core/safetensors.zig");
    pub const hf_tokenizer = @import("core/hf_tokenizer.zig");
    pub const dac_decoder = @import("core/dac_decoder.zig");
    pub const quantize_safetensors = @import("core/quantize_safetensors.zig");
    pub const metal = @import("core/metal.zig");
};

pub const models = struct {
    pub const embeddinggemma = @import("models/embeddinggemma.zig");
    pub const silero_vad = @import("models/silero_vad.zig");
    pub const nemotron_diarization = @import("models/nemotron_diarization.zig");
    pub const whisper = @import("models/whisper.zig");
    pub const gigaam = @import("models/gigaam.zig");
    pub const qwen3_asr = @import("models/qwen3_asr.zig");
    pub const cohere_transcribe = @import("models/cohere_transcribe.zig");
    pub const smart_turn = @import("models/smart_turn.zig");
    pub const sava = @import("models/sava.zig");
    pub const ecapa_langid = @import("models/ecapa_langid.zig");
    pub const higgs_stt = @import("models/higgs_stt.zig");
    pub const qwen3_tts = @import("models/qwen3_tts.zig");
    pub const higgs_tts = @import("models/higgs_tts.zig");
    pub const higgs_tts_v3 = @import("models/higgs_tts_v3.zig");
};

// Convenience top-level re-exports
pub const gguf = core.gguf;
pub const tokenizer = core.tokenizer;
pub const kernels = core.kernels;
pub const vector_index = core.vector_index;
pub const model_manager = core.model_manager;
pub const audio = core.audio;
pub const conformer = core.conformer;
pub const causal_lm = core.causal_lm;
pub const safetensors = core.safetensors;
pub const hf_tokenizer = core.hf_tokenizer;
pub const dac_decoder = core.dac_decoder;
pub const quantize_safetensors = core.quantize_safetensors;
pub const metal = core.metal;
pub const embeddinggemma = models.embeddinggemma;
pub const silero_vad = models.silero_vad;
pub const nemotron_diarization = models.nemotron_diarization;
pub const whisper = models.whisper;
pub const gigaam = models.gigaam;
pub const qwen3_asr = models.qwen3_asr;
pub const cohere_transcribe = models.cohere_transcribe;
pub const smart_turn = models.smart_turn;
pub const sava = models.sava;
pub const ecapa_langid = models.ecapa_langid;
pub const higgs_stt = models.higgs_stt;
pub const qwen3_tts = models.qwen3_tts;
pub const higgs_tts = models.higgs_tts;
pub const higgs_tts_v3 = models.higgs_tts_v3;

test {
    std.testing.refAllDecls(core.gguf);
    std.testing.refAllDecls(core.tokenizer);
    std.testing.refAllDecls(core.kernels);
    std.testing.refAllDecls(core.vector_index);
    std.testing.refAllDecls(core.model_manager);
    std.testing.refAllDecls(core.audio);
    std.testing.refAllDecls(core.conformer);
    std.testing.refAllDecls(core.causal_lm);
    std.testing.refAllDecls(core.safetensors);
    std.testing.refAllDecls(core.hf_tokenizer);
    std.testing.refAllDecls(core.dac_decoder);
    std.testing.refAllDecls(core.quantize_safetensors);
    std.testing.refAllDecls(core.metal);
    std.testing.refAllDecls(models.embeddinggemma);
    std.testing.refAllDecls(models.silero_vad);
    std.testing.refAllDecls(models.nemotron_diarization);
    std.testing.refAllDecls(models.whisper);
    std.testing.refAllDecls(models.gigaam);
    std.testing.refAllDecls(models.qwen3_asr);
    std.testing.refAllDecls(models.cohere_transcribe);
    std.testing.refAllDecls(models.smart_turn);
    std.testing.refAllDecls(models.sava);
    std.testing.refAllDecls(models.ecapa_langid);
    std.testing.refAllDecls(models.higgs_stt);
    std.testing.refAllDecls(models.qwen3_tts);
    std.testing.refAllDecls(models.higgs_tts);
    std.testing.refAllDecls(models.higgs_tts_v3);
}
