//! z-infer: Pure-Zig inference engine (0 C/C++, 0 Python, 0 inline asm).

const std = @import("std");

pub const core = struct {
    pub const gguf = @import("core/gguf.zig");
    pub const tokenizer = @import("core/tokenizer.zig");
    pub const kernels = @import("core/kernels.zig");
    pub const vector_index = @import("core/vector_index.zig");
};

pub const models = struct {
    pub const embeddinggemma = @import("models/embeddinggemma.zig");
};

// Convenience top-level re-exports
pub const gguf = core.gguf;
pub const tokenizer = core.tokenizer;
pub const kernels = core.kernels;
pub const vector_index = core.vector_index;
pub const embeddinggemma = models.embeddinggemma;

test {
    std.testing.refAllDecls(core.gguf);
    std.testing.refAllDecls(core.tokenizer);
    std.testing.refAllDecls(core.kernels);
    std.testing.refAllDecls(core.vector_index);
    std.testing.refAllDecls(models.embeddinggemma);
}
