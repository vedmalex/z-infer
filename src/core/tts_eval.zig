const std = @import("std");

pub const EvalError = error{
    InvalidUtf8,
    InvalidTermRange,
    EmptyTermDenominator,
    ZeroSpectralNorm,
};

pub const EditStats = struct {
    edits: usize,
    ref_len: usize,

    pub fn rate(self: EditStats) f64 {
        if (self.ref_len == 0) {
            return if (self.edits == 0) 0.0 else 1.0;
        }
        return @as(f64, @floatFromInt(self.edits)) / @as(f64, @floatFromInt(self.ref_len));
    }
};

pub const TermSpan = struct {
    phrase_id: []const u8,
    term_raw: []const u8,
    term_norm: []const u8,
    start: usize,
    end: usize,
};

pub const CORPUS_SANSKRIT_TERMS = [_]TermSpan{
    .{ .phrase_id = "RU-sanskrit-01", .term_raw = "Шримад-Бхагаватам", .term_norm = "шримад бхагаватам", .start = 14, .end = 31 },
    .{ .phrase_id = "RU-sanskrit-02", .term_raw = "Бхагавад-гита", .term_norm = "бхагавад гита", .start = 21, .end = 34 },
    .{ .phrase_id = "RU-sanskrit-03", .term_raw = "Вриндаван", .term_norm = "вриндаван", .start = 12, .end = 21 },
    .{ .phrase_id = "RU-sanskrit-03", .term_raw = "Кришна", .term_norm = "кришна", .start = 51, .end = 57 },
    .{ .phrase_id = "RU-sanskrit-04", .term_raw = "Аштадхьяи", .term_norm = "аштадхьяи", .start = 34, .end = 43 },
    .{ .phrase_id = "RU-sanskrit-05", .term_raw = "Мадхья-лила", .term_norm = "мадхья лила", .start = 38, .end = 49 },
    .{ .phrase_id = "RU-sanskrit-06", .term_raw = "Шукадева Госвами", .term_norm = "шукадева госвами", .start = 7, .end = 23 },
    .{ .phrase_id = "RU-sanskrit-06", .term_raw = "Дхармакшетра", .term_norm = "дхармакшетра", .start = 60, .end = 72 },
};

pub const TermEvalResult = struct {
    /// Canonical-path edits (`diag -> del -> ins` backtrace), excluding boundary insertions.
    edits_term: usize,
    /// Number of Unicode codepoints in the reference term (`term_end - term_start`).
    ref_len: usize,
    /// Minimum term edits across all optimal paths in the Levenshtein DAG.
    min_edits_term: usize,
    /// Maximum term edits across all optimal paths in the Levenshtein DAG.
    max_edits_term: usize,
    /// True iff at least two optimal paths align the term to different sets of `hyp` positions.
    has_diff_hyp_positions: bool,
    /// True iff there exists an optimal path with a boundary insertion at `i == term_start` or `i == term_end`.
    has_boundary_insertion: bool,
    /// True iff any of the 3 DAG ambiguity conditions holds.
    is_ambiguous: bool,
    /// Total optimal Levenshtein distance between `ref` and `hyp`.
    d_opt: usize,
};

const NumberEntry = struct {
    digits: []const u8,
    words: []const u8,
};

const CORPUS_NUMBER_DICT = [_]NumberEntry{
    .{ .digits = "1825", .words = "тысяча восемьсот двадцать пятом" },
    .{ .digits = "200", .words = "двести" },
    .{ .digits = "3", .words = "три" },
    .{ .digits = "12", .words = "двенадцать" },
};

/// Expands standalone numeric tokens according to the fixed Wave 11 corpus dictionary.
pub fn expandCorpusNumbers(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var i: usize = 0;
    while (i < text.len) {
        if (std.ascii.isDigit(text[i])) {
            const start = i;
            while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) {}
            const token = text[start..i];
            var replaced = false;
            for (CORPUS_NUMBER_DICT) |entry| {
                if (std.mem.eql(u8, token, entry.digits)) {
                    try out.appendSlice(allocator, entry.words);
                    replaced = true;
                    break;
                }
            }
            if (!replaced) {
                try out.appendSlice(allocator, token);
            }
        } else {
            try out.append(allocator, text[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(allocator);
}

fn toLowerCodepoint(cp: u21) u21 {
    if (cp >= 'A' and cp <= 'Z') return cp + 0x20;
    // Cyrillic А..Я -> а..я
    if (cp >= 0x0410 and cp <= 0x042F) return cp + 0x20;
    // Cyrillic Ѐ..Џ (includes Ё = 0x0401 -> ё = 0x0451)
    if (cp >= 0x0400 and cp <= 0x040F) return cp + 0x50;
    // Latin-1 Supplement uppercase
    if ((cp >= 0x00C0 and cp <= 0x00D6) or (cp >= 0x00D8 and cp <= 0x00DE)) return cp + 0x20;
    return cp;
}

fn isHyphenOrDash(cp: u21) bool {
    return switch (cp) {
        '-', 0x2010, 0x2011, 0x2013, 0x2014 => true,
        else => false,
    };
}

fn isEvalWhitespace(cp: u21) bool {
    return switch (cp) {
        ' ', '\t', '\n', '\r', 0x0B, 0x0C, 0x00A0, 0x2000...0x200A, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

fn isRemovedPunctuation(cp: u21) bool {
    return switch (cp) {
        // Explicit punctuation set + ASCII punctuation (excluding '-')
        '!', '"', '#', '$', '%', '&', '\'', '(', ')', '*', '+', ',', '.', '/',
        ':', ';', '<', '=', '>', '?', '@', '[', '\\', ']', '^', '_', '`', '{', '|', '}', '~',
        // Guillemets, inverted punctuation, middle dot, section, etc.
        0x00A1, 0x00A7, 0x00AB, 0x00B6, 0x00B7, 0x00BB, 0x00BF,
        // General Punctuation (curly quotes, ellipsis, daggers, bullets, primes, etc.)
        0x2012, 0x2015...0x2027, 0x2030...0x205E,
        => true,
        else => false,
    };
}

/// Deterministic Wave 11 text normalization:
/// (a) Unicode lowercase (including Cyrillic А–Я -> а–я, Ё -> ё)
/// (b) ё -> е
/// (c) hyphens and dashes (-, U+2010, U+2011, U+2013, U+2014) -> single ASCII space
/// (d) remove other punctuation (.,!?;:«»"'()[]{}… and Unicode P*)
/// (e) collapse whitespace into single ASCII space and trim.
pub fn normalizeEvalText(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    const view = std.unicode.Utf8View.init(text) catch return error.InvalidUtf8;
    var it = view.iterator();

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var pending_space = false;
    var has_content = false;
    var buf: [4]u8 = undefined;

    while (it.nextCodepoint()) |raw_cp| {
        if (isHyphenOrDash(raw_cp) or isEvalWhitespace(raw_cp)) {
            if (has_content) pending_space = true;
            continue;
        }
        if (isRemovedPunctuation(raw_cp)) {
            continue;
        }

        var cp = toLowerCodepoint(raw_cp);
        if (cp == 0x0451) { // ё -> е
            cp = 0x0435;
        }

        if (pending_space) {
            try out.append(allocator, ' ');
            pending_space = false;
        }

        const len = std.unicode.utf8Encode(cp, &buf) catch return error.InvalidUtf8;
        try out.appendSlice(allocator, buf[0..len]);
        has_content = true;
    }

    return out.toOwnedSlice(allocator);
}

/// Convenience helper: expands corpus numbers and applies `normalizeEvalText`.
pub fn normalizeEvalTextWithNumbers(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    const expanded = try expandCorpusNumbers(allocator, text);
    defer allocator.free(expanded);
    return normalizeEvalText(allocator, expanded);
}

fn decodeCodepoints(allocator: std.mem.Allocator, text: []const u8) ![]u21 {
    const view = std.unicode.Utf8View.init(text) catch return error.InvalidUtf8;
    var it = view.iterator();
    var list: std.ArrayList(u21) = .empty;
    errdefer list.deinit(allocator);
    while (it.nextCodepoint()) |cp| {
        try list.append(allocator, cp);
    }
    return list.toOwnedSlice(allocator);
}

fn levenshteinDistanceSlice(
    comptime T: type,
    allocator: std.mem.Allocator,
    ref_items: []const T,
    hyp_items: []const T,
    comptime eqFn: fn (T, T) bool,
) !usize {
    const m = ref_items.len;
    const n = hyp_items.len;
    if (m == 0) return n;
    if (n == 0) return m;

    const prev = try allocator.alloc(usize, n + 1);
    defer allocator.free(prev);
    const curr = try allocator.alloc(usize, n + 1);
    defer allocator.free(curr);

    for (0..n + 1) |j| prev[j] = j;

    for (1..m + 1) |i| {
        curr[0] = i;
        for (1..n + 1) |j| {
            const sub_cost: usize = if (eqFn(ref_items[i - 1], hyp_items[j - 1])) 0 else 1;
            const d_diag = prev[j - 1] + sub_cost;
            const d_del = prev[j] + 1;
            const d_ins = curr[j - 1] + 1;
            curr[j] = @min(d_diag, @min(d_del, d_ins));
        }
        @memcpy(prev, curr);
    }
    return prev[n];
}

fn eqlCodepoint(a: u21, b: u21) bool {
    return a == b;
}

fn eqlSlice(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

/// Computes Character Error Rate (CER) over Unicode codepoints (`ref -> hyp`).
/// Returns exact integer `(edits, ref_len)` for exact numerator comparison.
pub fn computeCer(allocator: std.mem.Allocator, ref_norm: []const u8, hyp_norm: []const u8) !EditStats {
    const ref_cp = try decodeCodepoints(allocator, ref_norm);
    defer allocator.free(ref_cp);
    const hyp_cp = try decodeCodepoints(allocator, hyp_norm);
    defer allocator.free(hyp_cp);

    const edits = try levenshteinDistanceSlice(u21, allocator, ref_cp, hyp_cp, eqlCodepoint);
    return .{
        .edits = edits,
        .ref_len = ref_cp.len,
    };
}

/// Computes Word Error Rate (WER) over ASCII-space-delimited words (`ref -> hyp`).
/// Returns exact integer `(edits, ref_len)` for exact numerator comparison.
pub fn computeWer(allocator: std.mem.Allocator, ref_norm: []const u8, hyp_norm: []const u8) !EditStats {
    var ref_words: std.ArrayList([]const u8) = .empty;
    defer ref_words.deinit(allocator);
    var ref_it = std.mem.tokenizeScalar(u8, ref_norm, ' ');
    while (ref_it.next()) |w| try ref_words.append(allocator, w);

    var hyp_words: std.ArrayList([]const u8) = .empty;
    defer hyp_words.deinit(allocator);
    var hyp_it = std.mem.tokenizeScalar(u8, hyp_norm, ' ');
    while (hyp_it.next()) |w| try hyp_words.append(allocator, w);

    const edits = try levenshteinDistanceSlice([]const u8, allocator, ref_words.items, hyp_words.items, eqlSlice);
    return .{
        .edits = edits,
        .ref_len = ref_words.items.len,
    };
}

/// Evaluates a Sanskrit term on half-open codepoint interval `[term_start, term_end)` of `ref_norm`
/// against `hyp_norm` using the full optimal-path Levenshtein DAG (`d_fwd[u] + cost(u->v) + d_bwd[v] == d_opt`).
///
/// Backtrace priority for canonical `edits_term`: `diag -> del -> ins`.
/// Ambiguity conditions over the optimal-path DAG:
/// 1. Different sets of `hyp` positions aligned to the term across optimal paths;
/// 2. `min_edits_term != max_edits_term`;
/// 3. `has_boundary_insertion` (existence of an optimal edge `(i, j-1) -> (i, j)` at `i == term_start` or `i == term_end`).
pub fn evalTermDag(
    allocator: std.mem.Allocator,
    ref_norm: []const u8,
    hyp_norm: []const u8,
    term_start: usize,
    term_end: usize,
) !TermEvalResult {
    const ref_cp = try decodeCodepoints(allocator, ref_norm);
    defer allocator.free(ref_cp);
    const hyp_cp = try decodeCodepoints(allocator, hyp_norm);
    defer allocator.free(hyp_cp);

    const m = ref_cp.len;
    const n = hyp_cp.len;
    if (term_start >= term_end or term_end > m) {
        return error.InvalidTermRange;
    }

    const cols = n + 1;
    const total = (m + 1) * cols;

    const d_fwd = try allocator.alloc(usize, total);
    defer allocator.free(d_fwd);
    const d_bwd = try allocator.alloc(usize, total);
    defer allocator.free(d_bwd);

    // Forward DP: (0, 0) -> (m, n)
    for (0..m + 1) |i| d_fwd[i * cols + 0] = i;
    for (0..n + 1) |j| d_fwd[0 * cols + j] = j;
    for (1..m + 1) |i| {
        for (1..n + 1) |j| {
            const sub_cost: usize = if (ref_cp[i - 1] == hyp_cp[j - 1]) 0 else 1;
            const d_diag = d_fwd[(i - 1) * cols + (j - 1)] + sub_cost;
            const d_del = d_fwd[(i - 1) * cols + j] + 1;
            const d_ins = d_fwd[i * cols + (j - 1)] + 1;
            d_fwd[i * cols + j] = @min(d_diag, @min(d_del, d_ins));
        }
    }
    const d_opt = d_fwd[m * cols + n];

    // Backward DP: (m, n) -> (0, 0)
    for (0..m + 1) |i| d_bwd[i * cols + n] = m - i;
    for (0..n + 1) |j| d_bwd[m * cols + j] = n - j;
    var i_rev: usize = m;
    while (i_rev > 0) {
        i_rev -= 1;
        var j_rev: usize = n;
        while (j_rev > 0) {
            j_rev -= 1;
            const sub_cost: usize = if (ref_cp[i_rev] == hyp_cp[j_rev]) 0 else 1;
            const d_diag = d_bwd[(i_rev + 1) * cols + (j_rev + 1)] + sub_cost;
            const d_del = d_bwd[(i_rev + 1) * cols + j_rev] + 1;
            const d_ins = d_bwd[i_rev * cols + (j_rev + 1)] + 1;
            d_bwd[i_rev * cols + j_rev] = @min(d_diag, @min(d_del, d_ins));
        }
    }

    // Canonical path backtrace with fixed priority: diag -> del -> ins
    var edits_term_canon: usize = 0;
    {
        var ci: usize = m;
        var cj: usize = n;
        while (ci > 0 or cj > 0) {
            if (ci > 0 and cj > 0) {
                const sub_cost: usize = if (ref_cp[ci - 1] == hyp_cp[cj - 1]) 0 else 1;
                if (d_fwd[(ci - 1) * cols + (cj - 1)] + sub_cost == d_fwd[ci * cols + cj]) {
                    if (ci - 1 >= term_start and ci - 1 < term_end) {
                        edits_term_canon += sub_cost;
                    }
                    ci -= 1;
                    cj -= 1;
                    continue;
                }
            }
            if (ci > 0 and d_fwd[(ci - 1) * cols + cj] + 1 == d_fwd[ci * cols + cj]) {
                if (ci - 1 >= term_start and ci - 1 < term_end) {
                    edits_term_canon += 1;
                }
                ci -= 1;
                continue;
            }
            // ins: (ci, cj-1) -> (ci, cj)
            if (ci > term_start and ci < term_end) {
                edits_term_canon += 1;
            }
            cj -= 1;
        }
    }

    // Condition 3: boundary insertion at i == term_start or i == term_end on any optimal path
    var has_boundary_insertion = false;
    for (1..n + 1) |j| {
        if (d_fwd[term_start * cols + (j - 1)] + 1 + d_bwd[term_start * cols + j] == d_opt) {
            has_boundary_insertion = true;
            break;
        }
        if (d_fwd[term_end * cols + (j - 1)] + 1 + d_bwd[term_end * cols + j] == d_opt) {
            has_boundary_insertion = true;
            break;
        }
    }

    // Forward topological pass over the optimal-path DAG for:
    // - min_edits_term / max_edits_term (Condition 2)
    // - hyp position set tracking (Condition 1):
    //   Any optimal path's consumed hyp positions for the term form either the empty set
    //   or a contiguous interval [first_hyp, last_hyp].
    const INF = std.math.maxInt(usize);
    const min_term = try allocator.alloc(usize, total);
    defer allocator.free(min_term);
    const max_term = try allocator.alloc(usize, total);
    defer allocator.free(max_term);
    const min_first = try allocator.alloc(usize, total);
    defer allocator.free(min_first);
    const max_first = try allocator.alloc(usize, total);
    defer allocator.free(max_first);
    const min_last = try allocator.alloc(usize, total);
    defer allocator.free(min_last);
    const max_last = try allocator.alloc(usize, total);
    defer allocator.free(max_last);
    const has_empty = try allocator.alloc(bool, total);
    defer allocator.free(has_empty);
    const has_nonempty = try allocator.alloc(bool, total);
    defer allocator.free(has_nonempty);

    @memset(min_term, INF);
    @memset(max_term, 0);
    @memset(min_first, INF);
    @memset(max_first, 0);
    @memset(min_last, INF);
    @memset(max_last, 0);
    @memset(has_empty, false);
    @memset(has_nonempty, false);

    min_term[0] = 0;
    max_term[0] = 0;
    has_empty[0] = true;

    for (0..m + 1) |i| {
        for (0..n + 1) |j| {
            const u = i * cols + j;
            if (d_fwd[u] + d_bwd[u] != d_opt) continue;
            if (min_term[u] == INF) continue;

            // 1. diag: (i, j) -> (i+1, j+1)
            if (i < m and j < n) {
                const sub_cost: usize = if (ref_cp[i] == hyp_cp[j]) 0 else 1;
                const v = (i + 1) * cols + (j + 1);
                if (d_fwd[u] + sub_cost + d_bwd[v] == d_opt) {
                    const in_term = (i >= term_start and i < term_end);
                    const w: usize = if (in_term) sub_cost else 0;
                    relaxDagEdge(
                        u,
                        v,
                        w,
                        in_term,
                        j,
                        min_term,
                        max_term,
                        min_first,
                        max_first,
                        min_last,
                        max_last,
                        has_empty,
                        has_nonempty,
                    );
                }
            }

            // 2. del: (i, j) -> (i+1, j)
            if (i < m) {
                const v = (i + 1) * cols + j;
                if (d_fwd[u] + 1 + d_bwd[v] == d_opt) {
                    const in_term = (i >= term_start and i < term_end);
                    const w: usize = if (in_term) 1 else 0;
                    relaxDagEdge(
                        u,
                        v,
                        w,
                        false,
                        0,
                        min_term,
                        max_term,
                        min_first,
                        max_first,
                        min_last,
                        max_last,
                        has_empty,
                        has_nonempty,
                    );
                }
            }

            // 3. ins: (i, j) -> (i, j+1)
            if (j < n) {
                const v = i * cols + (j + 1);
                if (d_fwd[u] + 1 + d_bwd[v] == d_opt) {
                    const internal_ins = (i > term_start and i < term_end);
                    const w: usize = if (internal_ins) 1 else 0;
                    relaxDagEdge(
                        u,
                        v,
                        w,
                        internal_ins,
                        j,
                        min_term,
                        max_term,
                        min_first,
                        max_first,
                        min_last,
                        max_last,
                        has_empty,
                        has_nonempty,
                    );
                }
            }
        }
    }

    const sink = m * cols + n;
    const min_e = min_term[sink];
    const max_e = max_term[sink];

    const has_diff_hyp_positions =
        (has_empty[sink] and has_nonempty[sink]) or
        (has_nonempty[sink] and (min_first[sink] != max_first[sink] or min_last[sink] != max_last[sink]));

    const is_ambiguous = has_diff_hyp_positions or (min_e != max_e) or has_boundary_insertion;

    return .{
        .edits_term = edits_term_canon,
        .ref_len = term_end - term_start,
        .min_edits_term = min_e,
        .max_edits_term = max_e,
        .has_diff_hyp_positions = has_diff_hyp_positions,
        .has_boundary_insertion = has_boundary_insertion,
        .is_ambiguous = is_ambiguous,
        .d_opt = d_opt,
    };
}

fn relaxDagEdge(
    u: usize,
    v: usize,
    w: usize,
    consumes_term_hyp: bool,
    hyp_pos: usize,
    min_term: []usize,
    max_term: []usize,
    min_first: []usize,
    max_first: []usize,
    min_last: []usize,
    max_last: []usize,
    has_empty: []bool,
    has_nonempty: []bool,
) void {
    min_term[v] = @min(min_term[v], min_term[u] + w);
    max_term[v] = @max(max_term[v], max_term[u] + w);

    if (consumes_term_hyp) {
        if (has_empty[u]) {
            has_nonempty[v] = true;
            min_first[v] = @min(min_first[v], hyp_pos);
            max_first[v] = @max(max_first[v], hyp_pos);
            min_last[v] = @min(min_last[v], hyp_pos);
            max_last[v] = @max(max_last[v], hyp_pos);
        }
        if (has_nonempty[u]) {
            has_nonempty[v] = true;
            min_first[v] = @min(min_first[v], min_first[u]);
            max_first[v] = @max(max_first[v], max_first[u]);
            min_last[v] = @min(min_last[v], hyp_pos);
            max_last[v] = @max(max_last[v], hyp_pos);
        }
    } else {
        if (has_empty[u]) has_empty[v] = true;
        if (has_nonempty[u]) {
            has_nonempty[v] = true;
            min_first[v] = @min(min_first[v], min_first[u]);
            max_first[v] = @max(max_first[v], max_first[u]);
            min_last[v] = @min(min_last[v], min_last[u]);
            max_last[v] = @max(max_last[v], max_last[u]);
        }
    }
}

/// Micro-average `CER_sanskrit = sum(edits_term) / sum(ref_len)`.
/// Returns `error.EmptyTermDenominator` if `sum(ref_len) == 0`.
pub fn computeSanskritMicroCer(results: []const TermEvalResult) EvalError!f64 {
    var total_edits: usize = 0;
    var total_ref_len: usize = 0;
    for (results) |r| {
        total_edits += r.edits_term;
        total_ref_len += r.ref_len;
    }
    if (total_ref_len == 0) return error.EmptyTermDenominator;
    return @as(f64, @floatFromInt(total_edits)) / @as(f64, @floatFromInt(total_ref_len));
}

// ---------------------------------------------------------------------------
// Spectral Similarity: Cosine of Time-Averaged Log-Mel Vectors (Pure Zig)
// ---------------------------------------------------------------------------

const MEL_N_FFT: usize = 512;
const MEL_HOP: usize = 256;
const MEL_BINS: usize = 80;
const MEL_N_FREQ: usize = MEL_N_FFT / 2 + 1;

fn hzToMel(hz: f64) f64 {
    return 2595.0 * std.math.log10(1.0 + hz / 700.0);
}

fn melToHz(mel: f64) f64 {
    return 700.0 * (std.math.pow(f64, 10.0, mel / 2595.0) - 1.0);
}

fn fftRadix2(re: []f64, im: []f64) void {
    const n = re.len;
    // Bit-reversal permutation
    var j: usize = 0;
    for (1..n) |i| {
        var bit = n >> 1;
        while (j & bit != 0) : (bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std.mem.swap(f64, &re[i], &re[j]);
            std.mem.swap(f64, &im[i], &im[j]);
        }
    }

    var len: usize = 2;
    while (len <= n) : (len <<= 1) {
        const half = len >> 1;
        const ang = -2.0 * std.math.pi / @as(f64, @floatFromInt(len));
        const wlen_re = @cos(ang);
        const wlen_im = @sin(ang);

        var start: usize = 0;
        while (start < n) : (start += len) {
            var w_re: f64 = 1.0;
            var w_im: f64 = 0.0;
            for (0..half) |k| {
                const u_re = re[start + k];
                const u_im = im[start + k];
                const v_re = re[start + k + half] * w_re - im[start + k + half] * w_im;
                const v_im = re[start + k + half] * w_im + im[start + k + half] * w_re;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                const next_w_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
            }
        }
    }
}

fn computeMeanLogMel(pcm: []const f32, sample_rate: u32, out_mel: *[MEL_BINS]f64) void {
    @memset(out_mel, 0.0);
    if (pcm.len == 0 or sample_rate == 0) return;

    // Precompute Hann window
    var window: [MEL_N_FFT]f64 = undefined;
    for (0..MEL_N_FFT) |i| {
        window[i] = 0.5 * (1.0 - @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(MEL_N_FFT))));
    }

    // Precompute triangular mel filterbank bin centers
    const f_max = @as(f64, @floatFromInt(sample_rate)) * 0.5;
    const mel_min = hzToMel(0.0);
    const mel_max = hzToMel(f_max);

    var bin_pts: [MEL_BINS + 2]f64 = undefined;
    for (0..MEL_BINS + 2) |m| {
        const frac = @as(f64, @floatFromInt(m)) / @as(f64, @floatFromInt(MEL_BINS + 1));
        const hz = melToHz(mel_min + frac * (mel_max - mel_min));
        bin_pts[m] = hz * @as(f64, @floatFromInt(MEL_N_FFT)) / @as(f64, @floatFromInt(sample_rate));
    }

    const n_frames: usize = if (pcm.len <= MEL_N_FFT) 1 else (pcm.len - MEL_N_FFT) / MEL_HOP + 1;
    var re: [MEL_N_FFT]f64 = undefined;
    var im: [MEL_N_FFT]f64 = undefined;
    var power: [MEL_N_FREQ]f64 = undefined;

    for (0..n_frames) |frame| {
        const offset = frame * MEL_HOP;
        for (0..MEL_N_FFT) |i| {
            const idx = offset + i;
            const s: f64 = if (idx < pcm.len) @as(f64, pcm[idx]) else 0.0;
            re[i] = s * window[i];
            im[i] = 0.0;
        }
        fftRadix2(&re, &im);

        for (0..MEL_N_FREQ) |k| {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }

        for (0..MEL_BINS) |m| {
            const left = bin_pts[m];
            const center = bin_pts[m + 1];
            const right = bin_pts[m + 2];
            const k_start: usize = @intFromFloat(@max(0.0, @floor(left)));
            const k_end: usize = @min(MEL_N_FREQ - 1, @as(usize, @intFromFloat(@ceil(right))));
            var mel_energy: f64 = 0.0;
            if (k_start <= k_end) {
                for (k_start..k_end + 1) |k| {
                    const kf = @as(f64, @floatFromInt(k));
                    var w: f64 = 0.0;
                    if (kf >= left and kf <= center and center > left) {
                        w = (kf - left) / (center - left);
                    } else if (kf > center and kf <= right and right > center) {
                        w = (right - kf) / (right - center);
                    }
                    mel_energy += power[k] * w;
                }
            }
            // log1p(mel_energy) maps zero energy -> 0.0 exactly, ensuring zero signal -> zero norm.
            out_mel[m] += @log(1.0 + mel_energy);
        }
    }

    const inv_frames = 1.0 / @as(f64, @floatFromInt(n_frames));
    for (0..MEL_BINS) |m| {
        out_mel[m] *= inv_frames;
    }
}

/// Computes cosine similarity of time-averaged log-mel vectors between `pcm_a` and `pcm_b`.
/// Returns `error.ZeroSpectralNorm` if either signal has zero spectral norm.
pub fn computeSpectralSim(pcm_a: []const f32, pcm_b: []const f32, sample_rate: u32) EvalError!f64 {
    if (pcm_a.len == 0 or pcm_b.len == 0 or sample_rate == 0) {
        return error.ZeroSpectralNorm;
    }

    var mel_a: [MEL_BINS]f64 = undefined;
    var mel_b: [MEL_BINS]f64 = undefined;
    computeMeanLogMel(pcm_a, sample_rate, &mel_a);
    computeMeanLogMel(pcm_b, sample_rate, &mel_b);

    var dot: f64 = 0.0;
    var norm_a_sq: f64 = 0.0;
    var norm_b_sq: f64 = 0.0;
    for (0..MEL_BINS) |m| {
        dot += mel_a[m] * mel_b[m];
        norm_a_sq += mel_a[m] * mel_a[m];
        norm_b_sq += mel_b[m] * mel_b[m];
    }

    if (norm_a_sq == 0.0 or norm_b_sq == 0.0 or !std.math.isFinite(norm_a_sq) or !std.math.isFinite(norm_b_sq)) {
        return error.ZeroSpectralNorm;
    }

    return dot / (@sqrt(norm_a_sq) * @sqrt(norm_b_sq));
}

// ---------------------------------------------------------------------------
// Golden Unit Tests
// ---------------------------------------------------------------------------

test "normalizeEvalText: lowercase, ё->е, hyphens/dashes, punctuation, whitespace" {
    const allocator = std.testing.allocator;

    const raw = "  «Шримад-Бхагаватам» — тёплый\t\n текст…  Бхагавад\u{2010}гита, Мадхья\u{2011}лила\u{2013}тест!  ";
    const norm = try normalizeEvalText(allocator, raw);
    defer allocator.free(norm);

    try std.testing.expectEqualStrings(
        "шримад бхагаватам теплый текст бхагавад гита мадхья лила тест",
        norm,
    );
}

test "expandCorpusNumbers: RU-stress-edge-03" {
    const allocator = std.testing.allocator;

    const raw = "В 1825 году — ровно 200 лет назад — на тихом берегу стояло 3 старых дома и 12 рыбацких лодок.";
    const norm = try normalizeEvalTextWithNumbers(allocator, raw);
    defer allocator.free(norm);

    try std.testing.expectEqualStrings(
        "в тысяча восемьсот двадцать пятом году ровно двести лет назад на тихом берегу стояло три старых дома и двенадцать рыбацких лодок",
        norm,
    );
}

test "WER and CER exact integer counts (ref -> hyp)" {
    const allocator = std.testing.allocator;

    const cer = try computeCer(allocator, "кришна", "кришн");
    try std.testing.expectEqual(@as(usize, 1), cer.edits);
    try std.testing.expectEqual(@as(usize, 6), cer.ref_len);

    const wer = try computeWer(allocator, "один два три", "один четыре три пять");
    try std.testing.expectEqual(@as(usize, 2), wer.edits);
    try std.testing.expectEqual(@as(usize, 3), wer.ref_len);
}

test "Golden: all 8 Sanskrit terms from WAVE11_EVAL_CORPUS.md (exact, hyphens, substitutions, omissions)" {
    const allocator = std.testing.allocator;

    const raw_phrases = [_]struct { id: []const u8, text: []const u8 }{
        .{ .id = "RU-sanskrit-01", .text = "Древний текст Шримад-Бхагаватам открывает читателю глубокую философию преданности и гармонии мира." },
        .{ .id = "RU-sanskrit-02", .text = "В беседе на поле боя Бхагавад-гита раскрывает природу долга, знания и духовного равновесия." },
        .{ .id = "RU-sanskrit-03", .text = "Легендарный Вриндаван хранит память о том, как юный Кришна играл на флейте среди тенистых рощ." },
        .{ .id = "RU-sanskrit-04", .text = "Знаменитый грамматический трактат Аштадхьяи поражает точностью формул и стройностью своей логической системы." },
        .{ .id = "RU-sanskrit-05", .text = "Второй раздел биографии, известный как Мадхья-лила, описывает долгие странствия и важные духовные беседы." },
        .{ .id = "RU-sanskrit-06", .text = "Мудрец Шукадева Госвами поведал историю о том, как священная Дхармакшетра стала местом великого испытания." },
    };

    var exact_results: [CORPUS_SANSKRIT_TERMS.len]TermEvalResult = undefined;
    var total_term_len: usize = 0;

    for (CORPUS_SANSKRIT_TERMS, 0..) |term, idx| {
        var raw_text: []const u8 = "";
        for (raw_phrases) |p| {
            if (std.mem.eql(u8, p.id, term.phrase_id)) {
                raw_text = p.text;
                break;
            }
        }
        try std.testing.expect(raw_text.len > 0);

        const ref_norm = try normalizeEvalText(allocator, raw_text);
        defer allocator.free(ref_norm);

        // Verify the half-open codepoint interval [term.start, term.end) matches term.term_norm exactly
        const ref_cp = try decodeCodepoints(allocator, ref_norm);
        defer allocator.free(ref_cp);
        const term_cp = try decodeCodepoints(allocator, term.term_norm);
        defer allocator.free(term_cp);

        try std.testing.expectEqual(term_cp.len, term.end - term.start);
        try std.testing.expectEqualSlices(u21, term_cp, ref_cp[term.start..term.end]);

        // 1. Exact match -> 0 edits, unambiguous
        const res_exact = try evalTermDag(allocator, ref_norm, ref_norm, term.start, term.end);
        try std.testing.expectEqual(@as(usize, 0), res_exact.edits_term);
        try std.testing.expectEqual(term_cp.len, res_exact.ref_len);
        try std.testing.expect(!res_exact.is_ambiguous);
        exact_results[idx] = res_exact;
        total_term_len += res_exact.ref_len;
    }

    // Sum of all 8 term lengths == 93 codepoints per WAVE11_EVAL_CORPUS.md §4
    try std.testing.expectEqual(@as(usize, 93), total_term_len);
    try std.testing.expectEqual(@as(f64, 0.0), try computeSanskritMicroCer(&exact_results));

    // Empty denominator error check
    try std.testing.expectError(error.EmptyTermDenominator, computeSanskritMicroCer(&.{}));

    // 2. Hyphenated vs space-separated hypothesis for Шримад-Бхагаватам (term 0) -> 0 edits
    {
        const ref_norm = try normalizeEvalText(allocator, raw_phrases[0].text);
        defer allocator.free(ref_norm);
        const hyp_norm = try normalizeEvalText(allocator, "Древний текст Шримад Бхагаватам открывает читателю глубокую философию преданности и гармонии мира.");
        defer allocator.free(hyp_norm);
        const res = try evalTermDag(allocator, ref_norm, hyp_norm, 14, 31);
        try std.testing.expectEqual(@as(usize, 0), res.edits_term);
        try std.testing.expect(!res.is_ambiguous);
    }

    // 3. Substitution inside Вриндаван (term 2: "вриндаван" -> "врендаван", 1 substitution)
    {
        const ref_norm = try normalizeEvalText(allocator, raw_phrases[2].text);
        defer allocator.free(ref_norm);
        const hyp_norm = try normalizeEvalText(allocator, "Легендарный Врендаван хранит память о том, как юный Кришна играл на флейте среди тенистых рощ.");
        defer allocator.free(hyp_norm);
        const res = try evalTermDag(allocator, ref_norm, hyp_norm, 12, 21);
        try std.testing.expectEqual(@as(usize, 1), res.edits_term);
        try std.testing.expectEqual(@as(usize, 1), res.min_edits_term);
        try std.testing.expectEqual(@as(usize, 1), res.max_edits_term);
        try std.testing.expect(!res.is_ambiguous);
    }

    // 4. Full omission of Аштадхьяи (term 4: len = 9)
    {
        const ref_norm = try normalizeEvalText(allocator, raw_phrases[3].text);
        defer allocator.free(ref_norm);

        // 4a. Empty hypothesis -> unambiguous 9 deletions
        const res_empty = try evalTermDag(allocator, ref_norm, "", 34, 43);
        try std.testing.expectEqual(@as(usize, 9), res_empty.edits_term);
        try std.testing.expectEqual(@as(usize, 9), res_empty.min_edits_term);
        try std.testing.expectEqual(@as(usize, 9), res_empty.max_edits_term);
        try std.testing.expectEqual(@as(usize, 9), res_empty.ref_len);
        try std.testing.expect(!res_empty.is_ambiguous);

        // 4b. Omission in context ("трактат " shares 'а','т' with "аштадхьяи") -> DAG detects ambiguity, max == 9
        const hyp_norm = try normalizeEvalText(allocator, "Знаменитый грамматический трактат поражает точностью формул и стройностью своей логической системы.");
        defer allocator.free(hyp_norm);
        const res_ctx = try evalTermDag(allocator, ref_norm, hyp_norm, 34, 43);
        try std.testing.expectEqual(@as(usize, 9), res_ctx.max_edits_term);
        try std.testing.expectEqual(@as(usize, 9), res_ctx.ref_len);
        try std.testing.expect(res_ctx.is_ambiguous);
    }
}

test "DAG ambiguity detector: min!=max, different hyp positions, and boundary insertion with edits_term==0" {
    const allocator = std.testing.allocator;

    // Case 1: min_edits_term != max_edits_term AND different hyp positions
    // ref = "aa", term = [1, 2) ("a"), hyp = "a".
    // Optimal paths (d_opt = 1):
    //   Path A: del ref[0], match ref[1]==hyp[0] -> edits_term = 0, hyp_pos = {0}
    //   Path B: match ref[0]==hyp[0], del ref[1] -> edits_term = 1, hyp_pos = {}
    {
        const res = try evalTermDag(allocator, "aa", "a", 1, 2);
        try std.testing.expectEqual(@as(usize, 1), res.d_opt);
        try std.testing.expectEqual(@as(usize, 0), res.min_edits_term);
        try std.testing.expectEqual(@as(usize, 1), res.max_edits_term);
        try std.testing.expect(res.has_diff_hyp_positions);
        try std.testing.expect(res.is_ambiguous);
    }

    // Case 2: Boundary insertion with edits_term == 0
    // ref = "ab", term = [1, 2) ("b"), hyp = "axb".
    // Unique optimal path (d_opt = 1): match 'a' (0,0)->(1,1), ins 'x' at i=1==term_start (1,1)->(1,2), match 'b' (1,2)->(2,3).
    // edits_term == 0, min == max == 0, single hyp position {2}, BUT has_boundary_insertion == true -> ambiguous!
    {
        const res = try evalTermDag(allocator, "ab", "axb", 1, 2);
        try std.testing.expectEqual(@as(usize, 1), res.d_opt);
        try std.testing.expectEqual(@as(usize, 0), res.edits_term);
        try std.testing.expectEqual(@as(usize, 0), res.min_edits_term);
        try std.testing.expectEqual(@as(usize, 0), res.max_edits_term);
        try std.testing.expect(!res.has_diff_hyp_positions);
        try std.testing.expect(res.has_boundary_insertion);
        try std.testing.expect(res.is_ambiguous);
    }
}

test "computeSpectralSim: identical signal -> 1.0, zero signal -> error.ZeroSpectralNorm" {
    const sample_rate: u32 = 24000;
    var sine: [1024]f32 = undefined;
    for (0..sine.len) |i| {
        const t = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(sample_rate));
        sine[i] = @floatCast(0.5 * @sin(2.0 * std.math.pi * 440.0 * t));
    }

    const sim_same = try computeSpectralSim(&sine, &sine, sample_rate);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), sim_same, 1e-12);

    const zeros: [1024]f32 = @splat(0.0);
    try std.testing.expectError(error.ZeroSpectralNorm, computeSpectralSim(&zeros, &sine, sample_rate));
    try std.testing.expectError(error.ZeroSpectralNorm, computeSpectralSim(&sine, &zeros, sample_rate));
    try std.testing.expectError(error.ZeroSpectralNorm, computeSpectralSim(&zeros, &zeros, sample_rate));
}
