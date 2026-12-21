// The lattice codec's arithmetic coder and its step-class coders (2026-12-11).
//
// The coder (ArithmeticEncoder16 / ArithmeticDecoder16: 32-bit low/high, 16-bit CDFs of 17 entries) is copied
// unchanged from third_party/ELiCv1/csrc/arithmetic_coding.cpp (commit 1947a0e, BSD 3-Clause License, Copyright (c)
// 2025-2026 Electronics and Telecommunications Research Institute (ETRI); see third_party/ELiCv1/LICENSE). Streams
// are byte-identical to the upstream coder's.
//
// Added: the step-class coders of pcc.lattice.codec (code_steps = LAT2, code_steps_xl = LAT3, code_steps_mask = LATN)
// in C++, on the same coder objects - the Python versions code one symbol per call (~100 us each, 120k symbols per
// frame). Same symbols, CDFs and adaptation (integer arithmetic only), so the payload is byte-identical to the Python
// versions (tests/test_lattice_codec.py::test_steps_cpp_identical).
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace py = pybind11;

using cdf_t = uint16_t;

static constexpr int kLp = 17;
static constexpr int kMaxSym = 15;
static constexpr int kPrecision = 16;
static constexpr uint32_t kFull = 0x10000U;

static inline void check_cdf_16(const torch::Tensor& cdf) {
    TORCH_CHECK(cdf.device().is_cpu(), "cdf must be on CPU");
    TORCH_CHECK(cdf.dim() == 2, "cdf must be 2D (N,17)");
    TORCH_CHECK(cdf.size(1) == kLp, "cdf must have shape (N,17)");
    TORCH_CHECK(cdf.scalar_type() == torch::kInt16, "cdf must be torch.int16 (kShort)");
    TORCH_CHECK(cdf.is_contiguous(), "cdf must be contiguous");
}

static inline void check_sym_1d(const torch::Tensor& sym) {
    TORCH_CHECK(sym.device().is_cpu(), "sym must be on CPU");
    TORCH_CHECK(sym.dim() == 1, "sym must be 1D (N)");
    TORCH_CHECK(sym.scalar_type() == torch::kInt16, "sym must be torch.int16 (kShort)");
    TORCH_CHECK(sym.is_contiguous(), "sym must be contiguous");
}

// ------------------------- Bit IO (upstream) -------------------------

class OutCacheString {
public:
    std::string out{};
    uint8_t cache{0};
    uint8_t count{0};

    inline void append(int bit) {
        cache <<= 1;
        cache |= static_cast<uint8_t>(bit & 1);
        count += 1;
        if (count == 8) {
            out.append(reinterpret_cast<const char*>(&cache), 1);
            count = 0;
            cache = 0;
        }
    }

    inline void append_bit_and_pending(int bit, uint64_t& pending_bits) {
        append(bit);
        while (pending_bits > 0) {
            append(!bit);
            pending_bits--;
        }
    }

    inline void flush_to_byte_boundary() {
        if (count > 0) {
            for (int i = count; i < 8; ++i) append(0);
            assert(count == 0);
        }
    }

    inline void clear() {
        out.clear();
        cache = 0;
        count = 0;
    }
};

class InCacheString {
private:
    const std::string* in_{nullptr};

public:
    uint8_t cache{0};
    uint8_t cached_bits{0};
    size_t in_ptr{0};

    InCacheString() = default;
    explicit InCacheString(const std::string* in) : in_(in) {}

    inline void reset(const std::string* in) {
        in_ = in;
        cache = 0;
        cached_bits = 0;
        in_ptr = 0;
    }

    inline void get(uint32_t& value) {
        if (cached_bits == 0) {
            if (!in_ || in_ptr == in_->size()) {
                value <<= 1;
                return;
            }
            cache = static_cast<uint8_t>((*in_)[in_ptr]);
            in_ptr++;
            cached_bits = 8;
        }
        value <<= 1;
        value |= (cache >> (cached_bits - 1)) & 1;
        cached_bits--;
    }

    inline void initialize(uint32_t& value) {
        for (int i = 0; i < 32; ++i) get(value);
    }
};

static inline cdf_t binsearch16(const cdf_t* cdf, cdf_t target, int64_t offset) {
    cdf_t left = 0;
    cdf_t right = 16;
    while (left + 1 < right) {
        const cdf_t m = static_cast<cdf_t>((left + right) / 2);
        const cdf_t v = cdf[offset + m];
        if (v < target) left = m;
        else if (v > target) right = m;
        else return m;
    }
    return left;
}

// ------------------------- Encoder (upstream; one-symbol entry added) -------------------------

class ArithmeticEncoder16 {
public:
    uint32_t low_{0};
    uint32_t high_{0xFFFFFFFFU};
    uint64_t pending_bits_{0};
    OutCacheString out_;

    ArithmeticEncoder16() = default;

    void reset(bool reset_output = true) {
        low_ = 0;
        high_ = 0xFFFFFFFFU;
        pending_bits_ = 0;
        if (reset_output) out_.clear();
    }

    // one symbol with the 17-entry CDF c (c[16] read as 65536 for the last symbol, as encode_chunk)
    inline void encode_one(const cdf_t* c, int s) {
        const uint64_t span = static_cast<uint64_t>(high_) - static_cast<uint64_t>(low_) + 1;
        const uint32_t c_low = static_cast<uint32_t>(c[s]);
        const uint32_t c_high = (s == kMaxSym) ? kFull : static_cast<uint32_t>(c[s + 1]);
        high_ = (low_ - 1) + ((span * static_cast<uint64_t>(c_high)) >> kPrecision);
        low_ = (low_) + ((span * static_cast<uint64_t>(c_low)) >> kPrecision);
        while (true) {
            if (high_ < 0x80000000U) {
                out_.append_bit_and_pending(0, pending_bits_);
                low_ <<= 1;
                high_ = (high_ << 1) | 1U;
            } else if (low_ >= 0x80000000U) {
                out_.append_bit_and_pending(1, pending_bits_);
                low_ <<= 1;
                high_ = (high_ << 1) | 1U;
            } else if (low_ >= 0x40000000U && high_ < 0xC0000000U) {
                pending_bits_++;
                low_ = (low_ << 1) & 0x7FFFFFFFU;
                high_ = (high_ << 1) | 0x80000001U;
            } else {
                break;
            }
        }
    }

    void encode_chunk(const torch::Tensor& cdf, const torch::Tensor& sym) {
        check_cdf_16(cdf);
        check_sym_1d(sym);
        TORCH_CHECK(sym.size(0) == cdf.size(0), "sym length must match cdf.size(0)");
        const int64_t N = cdf.size(0);
        const auto* cdf_ptr = reinterpret_cast<const cdf_t*>(cdf.data_ptr<int16_t>());
        auto sym_acc = sym.accessor<int16_t, 1>();
        for (int64_t i = 0; i < N; ++i) {
            const int16_t s = sym_acc[i];
            TORCH_CHECK(0 <= s && s <= kMaxSym, "sym out of range at i=", i, " (got ", (int)s, ")");
            encode_one(cdf_ptr + i * kLp, s);
        }
    }

    py::bytes finish(bool reset_after = true, bool clear_output_after = true) {
        uint64_t pending = pending_bits_ + 1;
        if (low_ < 0x40000000U) out_.append_bit_and_pending(0, pending);
        else out_.append_bit_and_pending(1, pending);
        out_.flush_to_byte_boundary();
        py::bytes res(out_.out);
        if (reset_after) reset(clear_output_after);
        return res;
    }

    py::bytes get_buffer_bytes() const { return py::bytes(out_.out); }

    int buffered_bitcount() const { return static_cast<int>(out_.count); }
};

// ------------------------- Decoder (upstream; one-symbol entry added) -------------------------

class ArithmeticDecoder16 {
public:
    uint32_t low_{0};
    uint32_t high_{0xFFFFFFFFU};
    uint32_t value_{0};

    std::string in_storage_{};
    InCacheString in_cache_{};

    bool initialized_{false};

    ArithmeticDecoder16() = default;

    void reset(const py::bytes& bitstream) {
        in_storage_ = std::string(bitstream);
        in_cache_.reset(&in_storage_);
        low_ = 0;
        high_ = 0xFFFFFFFFU;
        value_ = 0;
        initialized_ = false;
    }

    inline int decode_one(const cdf_t* c) {
        if (!initialized_) {
            in_cache_.initialize(value_);
            initialized_ = true;
        }
        const uint64_t span = static_cast<uint64_t>(high_) - static_cast<uint64_t>(low_) + 1;
        const uint16_t count =
            static_cast<uint16_t>(((static_cast<uint64_t>(value_) - static_cast<uint64_t>(low_) + 1) * kFull - 1) / span);
        const cdf_t s = binsearch16(c, static_cast<cdf_t>(count), 0);
        const uint32_t c_low = static_cast<uint32_t>(c[s]);
        const uint32_t c_high = (s == kMaxSym) ? kFull : static_cast<uint32_t>(c[s + 1]);
        high_ = (low_ - 1) + ((span * static_cast<uint64_t>(c_high)) >> kPrecision);
        low_ = (low_) + ((span * static_cast<uint64_t>(c_low)) >> kPrecision);
        while (true) {
            if (low_ >= 0x80000000U || high_ < 0x80000000U) {
                low_ <<= 1;
                high_ = (high_ << 1) | 1U;
                in_cache_.get(value_);
            } else if (low_ >= 0x40000000U && high_ < 0xC0000000U) {
                low_ = (low_ << 1) & 0x7FFFFFFFU;
                high_ = (high_ << 1) | 0x80000001U;
                value_ -= 0x40000000U;
                in_cache_.get(value_);
            } else {
                break;
            }
        }
        return static_cast<int>(s);
    }

    torch::Tensor decode_chunk(const torch::Tensor& cdf) {
        check_cdf_16(cdf);
        TORCH_CHECK(!in_storage_.empty() || in_cache_.in_ptr == 0,
                    "decoder stream is empty; did you call reset(bitstream)?");
        const int64_t N = cdf.size(0);
        const auto* cdf_ptr = reinterpret_cast<const cdf_t*>(cdf.data_ptr<int16_t>());
        auto out = torch::empty({N}, torch::TensorOptions().dtype(torch::kInt16).device(torch::kCPU));
        auto out_acc = out.accessor<int16_t, 1>();
        for (int64_t i = 0; i < N; ++i) out_acc[i] = static_cast<int16_t>(decode_one(cdf_ptr + i * kLp));
        return out;
    }

    int64_t bytes_consumed() const { return static_cast<int64_t>(in_cache_.in_ptr); }

    int64_t bytes_remaining() const {
        const size_t consumed = in_cache_.in_ptr;
        const size_t total = in_storage_.size();
        if (consumed >= total) return 0;
        return static_cast<int64_t>(total - consumed);
    }
};

// ------------------------- step classes (pcc.lattice.codec) -------------------------

// cdf_from_counts: (16,) counts >= 1 -> 17-entry CDF, c = cum * 65520 // total + k, c[16] = 65536 (read as such)
static inline void cdf_from_counts(const int64_t* cnt, cdf_t* c, double* w_out = nullptr, int sym = -1) {
    int64_t cum[17];
    cum[0] = 0;
    for (int k = 0; k < 16; ++k) cum[k + 1] = cum[k] + cnt[k];
    const int64_t tot = cum[16];
    int64_t full[17];
    for (int k = 0; k < 17; ++k) full[k] = (cum[k] * (65536 - 16)) / tot + k;
    full[16] = 65536;
    for (int k = 0; k < 17; ++k) c[k] = static_cast<cdf_t>(full[k] & 0xFFFF);
    if (w_out && sym >= 0) *w_out = static_cast<double>(full[sym + 1] - full[sym]);
}

static inline void adapt(int64_t* c, int s) {
    c[s] += 24;
    int64_t tot = 0;
    for (int k = 0; k < 16; ++k) tot += c[k];
    if (tot > 60000)
        for (int k = 0; k < 16; ++k) c[k] = std::max<int64_t>(c[k] / 2, 1);
}

// Both directions behind one interface: code(cdf, sym) encodes sym (encoder) or returns the decoded symbol; bits
// accumulates the estimate -log2 p as Enc.code (16 - log2 of the CDF width).
struct StepIO {
    ArithmeticEncoder16* enc{nullptr};
    ArithmeticDecoder16* dec{nullptr};
    double bits{0.0};

    inline int code(const cdf_t* c, int sym) {
        if (enc) {
            const int64_t lo = c[sym];
            const int64_t hi = (sym == kMaxSym) ? 65536 : (c[sym + 1] == 0 ? 65536 : c[sym + 1]);
            bits += 16.0 - std::log2(static_cast<double>(hi - lo));
            enc->encode_one(c, sym);
            return sym;
        }
        return dec->decode_one(c);
    }

    // a count-based symbol: CDF from cnt, code, adapt
    inline int code_counts(int64_t* cnt, int sym) {
        cdf_t c[17];
        cdf_from_counts(cnt, c);
        const int s = code(c, sym);
        adapt(cnt, s);
        return s;
    }

    // code_uint for one value: (number of hex digits - 1) then the digits, all uniform
    inline int64_t code_uint(int64_t v) {
        static cdf_t U[17];
        static bool init = false;
        if (!init) {
            for (int k = 0; k < 17; ++k) U[k] = static_cast<cdf_t>((4096 * k) & 0xFFFF);
            init = true;
        }
        int nd = 0;
        if (enc)
            while ((v >> (4 * (nd + 1))) != 0) nd++;
        nd = code(U, nd);
        int64_t out = 0;
        for (int k = 0; k <= nd; ++k) {
            const int dg = enc ? static_cast<int>((v >> (4 * k)) & 15) : 0;
            out += static_cast<int64_t>(code(U, dg)) << (4 * k);
        }
        return out;
    }

    // one step n >= 1: the 16-ary class min(n, 16) - 1 from cnt (escape: n - 16 as code_uint)
    inline int64_t code_step(int64_t* cnt, int64_t n_true) {
        const int s_true = enc ? static_cast<int>(std::min<int64_t>(n_true, 16) - 1) : 0;
        cdf_t c[17];
        cdf_from_counts(cnt, c);
        const int s = code(c, s_true);
        int64_t n;
        if (s == 15) n = 16 + code_uint(enc ? n_true - 16 : 0);
        else n = s + 1;
        adapt(cnt, s);
        return n;
    }
};

// LAT2 (code_steps): context (units since the last odd step, previous odd-step interval)
static std::vector<std::vector<int64_t>> steps_lat2(StepIO& io, const std::vector<std::vector<int64_t>>* u_list,
                                                    const std::vector<int64_t>& counts) {
    std::vector<int64_t> cnt(16 * 16 * 16, 1);
    std::vector<std::vector<int64_t>> out;
    for (size_t k = 0; k < counts.size(); ++k) {
        const int64_t n_k = counts[k];
        std::vector<int64_t> u(std::max<int64_t>(n_k, 0), 0);
        int64_t since = 0, period = 0, pos = 0, last_odd = -1;
        bool has_odd = false;
        for (int64_t j = 1; j < n_k; ++j) {
            const int64_t n_true = u_list ? (*u_list)[k][j] - (*u_list)[k][j - 1] : 0;
            int64_t* c = &cnt[(std::min<int64_t>(since, 15) * 16 + period) * 16];
            const int64_t n_j = io.code_step(c, n_true);
            u[j] = u[j - 1] + n_j;
            pos += n_j;
            if (n_j % 2 == 1) {
                if (has_odd) period = std::min<int64_t>(pos - last_odd, 15);
                last_odd = pos;
                has_odd = true;
                since = 0;
            } else {
                since += n_j;
            }
        }
        out.push_back(std::move(u));
    }
    return out;
}

// LAT3 (code_steps_xl): the aligner of a reference laser's odd-step events (integer arithmetic, as _Aligner)
struct Aligner {
    const std::vector<int64_t>* E;
    int W;
    std::optional<int64_t> dlt, pred;
    std::vector<int> hits;

    Aligner(const std::vector<int64_t>* e, int w) : E(e), W(w) {}

    int score(const std::vector<int64_t>& A, size_t from, int64_t d) const {
        int sc = 0;
        for (size_t t = from; t < A.size(); ++t)
            if (std::binary_search(E->begin(), E->end(), A[t] - d)) sc++;
        return sc;
    }

    void update(const std::vector<int64_t>& A) {
        const int64_t ev = A.back();
        if (pred) hits.push_back(ev == *pred ? 1 : 0);
        pred.reset();
        if (A.size() < 3) return;
        const size_t from = A.size() > static_cast<size_t>(W) ? A.size() - W : 0;
        const auto lo = std::lower_bound(E->begin(), E->end(), ev - 80);
        const auto hi = std::lower_bound(E->begin(), E->end(), ev + 81);
        std::vector<int64_t> cands;
        for (auto it = lo; it != hi; ++it) cands.push_back(ev - *it);
        std::sort(cands.begin(), cands.end(), [](int64_t a, int64_t b) {
            const int64_t aa = a < 0 ? -a : a, bb = b < 0 ? -b : b;
            return aa != bb ? aa < bb : a < b;
        });
        cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
        std::optional<int64_t> best_d;
        int best_s = -1;
        for (int64_t d : cands) {
            const int sc = score(A, from, d);
            if (sc > best_s) {
                best_d = d;
                best_s = sc;
            }
        }
        if (dlt && score(A, from, *dlt) >= best_s - 1) best_d = dlt;
        dlt = best_d;
        if (best_d) {
            const auto nx = std::upper_bound(E->begin(), E->end(), ev - *best_d);
            if (nx != E->end()) pred = *nx + *best_d;
        }
    }

    int conf() const {
        int s = 0;
        for (size_t t = hits.size() > 4 ? hits.size() - 4 : 0; t < hits.size(); ++t) s += hits[t];
        return s;
    }

    int hits8() const {
        int s = 0;
        for (size_t t = hits.size() > 8 ? hits.size() - 8 : 0; t < hits.size(); ++t) s += hits[t];
        return s;
    }
};

static std::vector<std::vector<int64_t>> steps_lat3(StepIO& io, const std::vector<std::vector<int64_t>>* u_list,
                                                    const std::vector<int64_t>& counts, const std::vector<int64_t>& a0,
                                                    int R) {
    std::vector<int64_t> cnt_l(16 * 16 * 16, 1);
    std::vector<int64_t> cnt_x(23 * 5 * 16, 1);
    std::vector<std::vector<int64_t>> evs;
    std::vector<std::vector<int64_t>> out;
    evs.reserve(counts.size());
    for (size_t k = 0; k < counts.size(); ++k) {
        const int64_t n_k = counts[k];
        std::vector<int64_t> u(std::max<int64_t>(n_k, 0), 0);
        std::vector<Aligner> refs;
        for (int r = 1; r <= R; ++r) {
            const int64_t kr = static_cast<int64_t>(k) - r;
            if (kr >= 0 && evs[kr].size() > 3) refs.emplace_back(&evs[kr], 24);
        }
        std::vector<int64_t> A;
        int64_t since = 0, period = 0, pos = 0, last_odd = -1;
        bool has_odd = false;
        for (int64_t j = 1; j < n_k; ++j) {
            const int64_t here = a0[k] + u[j - 1];
            Aligner* best = nullptr;
            int bk1 = 0, bk2 = 0;
            for (auto& al : refs) {
                if (al.pred) {
                    const int k1 = al.hits8(), k2 = al.conf();
                    if (best == nullptr || k1 > bk1 || (k1 == bk1 && k2 > bk2)) {
                        best = &al;
                        bk1 = k1;
                        bk2 = k2;
                    }
                }
            }
            int64_t* c;
            if (best != nullptr && best->conf() >= 2) {
                const int64_t x = std::min<int64_t>(std::max<int64_t>(*best->pred - here, -2), 20) + 2;
                c = &cnt_x[(x * 5 + best->conf()) * 16];
            } else {
                c = &cnt_l[(std::min<int64_t>(since, 15) * 16 + period) * 16];
            }
            const int64_t n_true = u_list ? (*u_list)[k][j] - (*u_list)[k][j - 1] : 0;
            const int64_t n_j = io.code_step(c, n_true);
            u[j] = u[j - 1] + n_j;
            pos += n_j;
            if (n_j % 2 == 1) {
                if (has_odd) period = std::min<int64_t>(pos - last_odd, 15);
                last_odd = pos;
                has_odd = true;
                since = 0;
                A.push_back(a0[k] + (n_j == 1 ? u[j] : u[j - 1] + 1));
                for (auto& al : refs) al.update(A);
            } else {
                since += n_j;
            }
        }
        evs.push_back(A);
        out.push_back(std::move(u));
    }
    return out;
}

// HB-208 (2026-12-21): the previous sweep's return masks (stream LATM, a 20 Hz nuScenes stream): per laser its f0 and
// its bits, and the firing shift between the sweeps; aux of kind "maskt" = f0 (K) | shift | f0_prev (K) | len (K) | bits
struct PrevMasks {
    std::vector<int64_t> f0;
    std::vector<int64_t> start;   // offset of each laser's bits in `bits`
    std::vector<int64_t> len;
    std::vector<int64_t> bits;
    int64_t shift{0};
    inline int at(size_t k, int64_t ix) const {
        if (k >= len.size() || ix < 0 || ix >= len[k]) return 2;
        return static_cast<int>(bits[start[k] + ix]);
    }
};

// LATN (code_steps_mask): the return mask over each laser's firings; context (p1, p2, the laser above's bit at the
// same firing and the next one - aligned by f0 - and the laser group); LATM (prev != nullptr): and the previous
// sweep's bits at the same firing and the next one (aligned by the two sweeps' f0 and the shift)
static std::vector<std::vector<int64_t>> steps_mask(StepIO& io, const std::vector<std::vector<int64_t>>* u_list,
                                                    const std::vector<int64_t>& counts, const std::vector<int64_t>& f0,
                                                    const PrevMasks* prev = nullptr) {
    const int nt = prev ? 9 : 1;
    std::vector<int64_t> cnt(2 * 2 * 3 * 3 * 4 * nt * 16, 1);
    for (size_t t = 0; t < cnt.size(); t += 16) cnt[t] = cnt[t + 1] = 32;
    std::vector<std::vector<int64_t>> out;
    std::vector<std::vector<int64_t>> masks;      // bits per laser (empty: none)
    std::vector<int64_t> mf0;
    std::vector<bool> has;
    for (size_t k = 0; k < counts.size(); ++k) {
        const int64_t n_k = counts[k];
        if (n_k == 0) {
            out.emplace_back();
            masks.emplace_back();
            mf0.push_back(0);
            has.push_back(false);
            continue;
        }
        std::vector<int64_t> bt;
        if (u_list) {
            bt.assign((*u_list)[k].back() + 1, 0);
            for (int64_t x : (*u_list)[k]) bt[x] = 1;
        }
        std::vector<int64_t> bits{1};
        int64_t ones = 1, j = 0;
        const bool up_ok = k > 0 && has[k - 1];
        const std::vector<int64_t>* up = up_ok ? &masks[k - 1] : nullptr;
        const int64_t up_f0 = up_ok ? mf0[k - 1] : 0;
        const int grp = static_cast<int>(std::min<size_t>(k / 8, 3));
        while (ones < n_k) {
            j += 1;
            const int p1 = static_cast<int>(bits[j - 1]);
            const int p2 = j >= 2 ? static_cast<int>(bits[j - 2]) : 1;
            int uu = 2, un = 2;
            if (up) {
                const int64_t idx = f0[k] + j - up_f0;
                const int64_t L = static_cast<int64_t>(up->size());
                uu = (0 <= idx && idx < L) ? static_cast<int>((*up)[idx]) : 2;
                un = (0 <= idx + 1 && idx + 1 < L) ? static_cast<int>((*up)[idx + 1]) : 2;
            }
            int64_t ci = (((p1 * 2 + p2) * 3 + uu) * 3 + un) * 4 + grp;
            if (prev) {
                const int64_t ix = f0[k] + j - prev->shift - (k < prev->f0.size() ? prev->f0[k] : 0);
                ci = ci * 9 + prev->at(k, ix) * 3 + prev->at(k, ix + 1);
            }
            int64_t* c = &cnt[ci * 16];
            const int sym_true = u_list ? static_cast<int>(bt[j]) : 0;
            const int sym = io.code_counts(c, sym_true);
            bits.push_back(sym);
            ones += sym;
        }
        std::vector<int64_t> u;
        for (int64_t t = 0; t < static_cast<int64_t>(bits.size()); ++t)
            if (bits[t]) u.push_back(t);
        out.push_back(std::move(u));
        masks.push_back(std::move(bits));
        mf0.push_back(f0[k]);
        has.push_back(true);
    }
    return out;
}

static PrevMasks unpack_prev(const std::vector<int64_t>& aux, size_t K, std::vector<int64_t>& f0) {
    TORCH_CHECK(aux.size() >= 3 * K + 1, "maskt: aux = f0 (K) | shift | f0_prev (K) | len (K) | bits");
    f0.assign(aux.begin(), aux.begin() + K);
    PrevMasks pm;
    pm.shift = aux[K];
    pm.f0.assign(aux.begin() + K + 1, aux.begin() + 2 * K + 1);
    pm.len.assign(aux.begin() + 2 * K + 1, aux.begin() + 3 * K + 1);
    int64_t o = 0;
    for (size_t k = 0; k < K; ++k) {
        pm.start.push_back(o);
        o += pm.len[k];
    }
    TORCH_CHECK(static_cast<int64_t>(aux.size()) == static_cast<int64_t>(3 * K + 1) + o, "maskt: bits length");
    pm.bits.assign(aux.begin() + 3 * K + 1, aux.end());
    return pm;
}

static std::vector<std::vector<int64_t>> as_lists(const std::vector<torch::Tensor>& u_list) {
    std::vector<std::vector<int64_t>> out;
    for (const auto& t : u_list) {
        auto tc = t.to(torch::kInt64).contiguous();
        const int64_t* p = tc.data_ptr<int64_t>();
        out.emplace_back(p, p + tc.numel());
    }
    return out;
}

static std::vector<torch::Tensor> as_tensors(const std::vector<std::vector<int64_t>>& v) {
    std::vector<torch::Tensor> out;
    for (const auto& x : v) {
        auto t = torch::empty({static_cast<int64_t>(x.size())}, torch::TensorOptions().dtype(torch::kInt64));
        std::copy(x.begin(), x.end(), t.data_ptr<int64_t>());
        out.push_back(t);
    }
    return out;
}

// entry points: encode_* return the estimated bits, decode_* the per-laser u arrays
static double encode_steps(ArithmeticEncoder16& enc, const std::string& kind, const std::vector<torch::Tensor>& u_list,
                           const std::vector<int64_t>& counts, const std::vector<int64_t>& aux, int R) {
    StepIO io;
    io.enc = &enc;
    const auto u = as_lists(u_list);
    if (kind == "lat2") steps_lat2(io, &u, counts);
    else if (kind == "lat3") steps_lat3(io, &u, counts, aux, R);
    else if (kind == "mask") steps_mask(io, &u, counts, aux);
    else if (kind == "maskt") {
        std::vector<int64_t> f0;
        const PrevMasks pm = unpack_prev(aux, counts.size(), f0);
        steps_mask(io, &u, counts, f0, &pm);
    }
    else TORCH_CHECK(false, "unknown step coder ", kind);
    return io.bits;
}

static std::vector<torch::Tensor> decode_steps(ArithmeticDecoder16& dec, const std::string& kind,
                                               const std::vector<int64_t>& counts, const std::vector<int64_t>& aux,
                                               int R) {
    StepIO io;
    io.dec = &dec;
    std::vector<std::vector<int64_t>> u;
    if (kind == "lat2") u = steps_lat2(io, nullptr, counts);
    else if (kind == "lat3") u = steps_lat3(io, nullptr, counts, aux, R);
    else if (kind == "mask") u = steps_mask(io, nullptr, counts, aux);
    else if (kind == "maskt") {
        std::vector<int64_t> f0;
        const PrevMasks pm = unpack_prev(aux, counts.size(), f0);
        u = steps_mask(io, nullptr, counts, f0, &pm);
    }
    else TORCH_CHECK(false, "unknown step coder ", kind);
    return as_tensors(u);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<ArithmeticEncoder16>(m, "ArithmeticEncoder16")
        .def(py::init<>())
        .def("reset", &ArithmeticEncoder16::reset, py::arg("reset_output") = true)
        .def("encode_chunk", &ArithmeticEncoder16::encode_chunk, py::arg("cdf"), py::arg("sym"))
        .def("finish", &ArithmeticEncoder16::finish, py::arg("reset_after") = true,
             py::arg("clear_output_after") = true)
        .def("get_buffer_bytes", &ArithmeticEncoder16::get_buffer_bytes)
        .def("buffered_bitcount", &ArithmeticEncoder16::buffered_bitcount);

    py::class_<ArithmeticDecoder16>(m, "ArithmeticDecoder16")
        .def(py::init<>())
        .def("reset", &ArithmeticDecoder16::reset, py::arg("bitstream"))
        .def("decode_chunk", &ArithmeticDecoder16::decode_chunk, py::arg("cdf"))
        .def("bytes_consumed", &ArithmeticDecoder16::bytes_consumed)
        .def("bytes_remaining", &ArithmeticDecoder16::bytes_remaining);

    m.def("encode_steps", &encode_steps, "step classes (lat2 / lat3 / mask / maskt) into the encoder; returns estimated bits",
          py::arg("enc"), py::arg("kind"), py::arg("u_list"), py::arg("counts"), py::arg("aux"), py::arg("R") = 6);
    m.def("decode_steps", &decode_steps, "step classes (lat2 / lat3 / mask / maskt) from the decoder; per-laser u arrays",
          py::arg("dec"), py::arg("kind"), py::arg("counts"), py::arg("aux"), py::arg("R") = 6);
}
