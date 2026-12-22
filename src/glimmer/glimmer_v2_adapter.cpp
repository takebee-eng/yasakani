// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Unified v2 control-plane adapter for yskn::EngineGlimmer.
// Auto-registers "glimmer" with yskn::register_v2_engine_factory so yskn_glimmer
// exposes all yskn_v2_* exports. Text only: vision is added later (stage 4b).

#include "core/iengine.hpp"
#include "core/utf8_path.hpp"
#include "format.hpp"
#include "glimmer/engine_glimmer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string to_lower_ascii(std::string s) {
  for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

struct V2StatusError : public std::runtime_error {
  int32_t code;
  V2StatusError(int32_t status_code, const std::string& msg)
      : std::runtime_error(msg), code(status_code) {}
};

class EngineGlimmerAdapter final : public yskn::IEngine {
 public:
  EngineGlimmerAdapter(std::unique_ptr<yskn::EngineGlimmer> eng, int dev_id, int32_t hidden_size,
                       int32_t num_layers)
      : eng_(std::move(eng)), dev_id_(dev_id), hidden_size_(hidden_size), num_layers_(num_layers) {}

  yskn::EngineInfo info() const noexcept override {
    yskn::EngineInfo out{};
    out.arch = "glimmer";
    out.kv_format = "bf16-ring";
    out.vocab_size = static_cast<int32_t>(eng_->vocab());
    out.hidden_size = hidden_size_;
    out.num_layers = num_layers_;
    out.max_ctx = static_cast<int32_t>(eng_->max_ctx());
    out.tp_size = 1;
    out.caps = capabilities();
    return out;
  }

  uint64_t capabilities() const noexcept override {
    uint64_t c = YSKN_CAP_VERIFY_COMMIT | YSKN_CAP_TRUNCATE | YSKN_CAP_SUPPRESS |
                 YSKN_CAP_MID_PREFILL_CANCEL | YSKN_CAP_PACKED_DENSE | YSKN_CAP_EXACT_SUM;
    return c & YSKN_CAP_KNOWN_MASK;
  }

  int device_id() const noexcept override { return dev_id_; }
  int32_t position() const noexcept override { return static_cast<int32_t>(eng_->position()); }
  void request_cancel() noexcept override { eng_->request_cancel(); }
  void clear_cancel() noexcept override { eng_->clear_cancel(); }

  void reset() override {
    eng_->reset();
    seq_.clear();
    front_tok_ = -1;
    pending_verify_.clear();
    pending_argmax_.clear();
  }

  int32_t prefill(const int32_t* ids, int32_t n) override {
    if (!ids || n < 1) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "prefill: ids must be non-null and n >= 1");
    }
    eng_->clear_cancel();
    if (eng_->position() == 0) {
      seq_.clear();
      front_tok_ = -1;
    } else if (static_cast<int>(seq_.size()) != eng_->position()) {
      seq_.clear();
      front_tok_ = -1;
    }
    const bool track_seq = (static_cast<int>(seq_.size()) == eng_->position());
    pending_verify_.clear();
    pending_argmax_.clear();
    const int32_t first = static_cast<int32_t>(eng_->prefill(ids, n));
    if (track_seq) {
      seq_.insert(seq_.end(), ids, ids + n);
      front_tok_ = first;
    }
    return first;
  }

  int32_t step(int32_t token_id, float* out_logits_opt) override {
    const int pos0 = eng_->position();
    if (pos0 == 0) {
      seq_.clear();
      front_tok_ = -1;
    }
    const bool track_seq = (static_cast<int>(seq_.size()) == pos0);
    int32_t next_tok = 0;
    eng_->verify(&token_id, 1, /*use_graph=*/1, &next_tok, nullptr, nullptr);
    if (out_logits_opt) {
      eng_->logits(out_logits_opt);
    }
    eng_->commit(0);
    pending_verify_.clear();
    pending_argmax_.clear();
    if (track_seq && static_cast<int>(seq_.size()) + 1 == eng_->position()) {
      seq_.push_back(token_id);
      front_tok_ = next_tok;
    } else {
      seq_.clear();
      front_tok_ = -1;
    }
    return next_tok;
  }

  void verify(const int32_t* ids, const int32_t* targets_opt, int32_t M, bool use_graph,
              yskn::VerifyResult& out) override {
    if (!ids || M < 1) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "verify: ids must be non-null and M >= 1");
    }
    pending_argmax_.resize(static_cast<size_t>(M));
    int32_t* am_dst = out.argmax ? out.argmax : pending_argmax_.data();
    eng_->verify(ids, M, use_graph ? 1 : 0, am_dst, out.top_ids, out.top_vals, targets_opt,
                 out.nll);
    pending_verify_.assign(ids, ids + M);
    if (out.argmax) {
      std::memcpy(pending_argmax_.data(), out.argmax, static_cast<size_t>(M) * sizeof(int32_t));
    }
  }

  void commit(int32_t n_accept) override {
    const int pos0 = eng_->position();
    eng_->commit(n_accept);
    if (static_cast<int>(seq_.size()) == pos0 &&
        n_accept >= 0 && n_accept < static_cast<int32_t>(pending_verify_.size())) {
      seq_.insert(seq_.end(), pending_verify_.begin(), pending_verify_.begin() + (n_accept + 1));
      front_tok_ = (n_accept < static_cast<int32_t>(pending_argmax_.size()))
                       ? pending_argmax_[static_cast<size_t>(n_accept)]
                       : -1;
    } else {
      seq_.clear();
      front_tok_ = -1;
    }
    pending_verify_.clear();
    pending_argmax_.clear();
  }

  void truncate(int32_t new_pos) override {
    const int32_t cur = static_cast<int32_t>(eng_->position());
    if (new_pos < 0 || new_pos > cur) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "truncate: new_pos out of range");
    }
    pending_verify_.clear();
    pending_argmax_.clear();
    if (new_pos == cur) return;
    if (new_pos == 0) {
      reset();
      return;
    }
    if (static_cast<int32_t>(seq_.size()) >= new_pos) {
      std::vector<int32_t> prefix(seq_.begin(), seq_.begin() + new_pos);
      eng_->reset();
      const int32_t next_tok = static_cast<int32_t>(eng_->prefill(prefix.data(), new_pos));
      seq_ = std::move(prefix);
      front_tok_ = next_tok;
      return;
    }
    throw V2StatusError(
        YSKN_V2_ERR_UNSUPPORTED_CAP,
        "truncate: glimmer has no tracked token history for new_pos");
  }

  void copy_logits(int32_t row0, int32_t n_rows, float* out) override {
    if (!out || row0 < 0 || n_rows < 1) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "logits: invalid row range or null output");
    }
    eng_->logits_rows(row0, n_rows, out);
  }

  void set_suppress(const int32_t* ids, int32_t n) override {
    if (n < 0 || (n > 0 && !ids)) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "set_suppress: invalid token list");
    }
    eng_->set_suppress(ids, n);
  }

  int set_opt(int32_t key, int32_t value) override {
    eng_->set_opt(key, value);
    return YSKN_V2_OK;
  }

  int state_hash(uint64_t* out, int32_t max_out) override {
    if (!out || max_out < 1) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "state_hash: invalid output buffer");
    }
    return eng_->state_hash(out, max_out);
  }

 private:
  std::unique_ptr<yskn::EngineGlimmer> eng_;
  int dev_id_ = 0;
  int32_t hidden_size_ = 0;
  int32_t num_layers_ = 0;
  std::vector<int32_t> seq_;
  int32_t front_tok_ = -1;
  std::vector<int32_t> pending_verify_;
  std::vector<int32_t> pending_argmax_;
};

std::unique_ptr<yskn::IEngine> open_glimmer_v2(const yskn::V2OpenRequest& req) {
  if (!req.model_path || !req.model_path[0]) return nullptr;
  // Peek the header: only accept .yskn containers whose model.arch is "glimmer".
  // Any other architecture returns nullptr so other factories keep their turn.
  try {
    yskn::Container c;
    c.open(req.model_path);
    if (c.model.arch != "glimmer") return nullptr;
  } catch (...) {
    return nullptr;
  }
  if (req.backend && req.backend[0]) {
    const std::string be = to_lower_ascii(req.backend);
    if (be != "auto" && be != "cuda") {
      throw std::runtime_error("glimmer: backend '" + be + "' is not supported by this CUDA build");
    }
  }
  if (req.n_tp_devs > 1) {
    throw std::runtime_error("glimmer: TP=2 is not supported");
  }
  const int dev = (req.n_tp_devs == 1 && req.tp_devs) ? req.tp_devs[0] : (req.device >= 0 ? req.device : 0);
  const cudaError_t ce = cudaSetDevice(dev);
  if (ce != cudaSuccess) {
    throw std::runtime_error(std::string("glimmer: cudaSetDevice failed: ") + cudaGetErrorString(ce));
  }
  const int max_ctx = (req.max_ctx > 0) ? static_cast<int>(req.max_ctx) : 8192;
  const int flags = static_cast<int>(req.flags);
  yskn::Container c;
  c.open(req.model_path);
  auto eng = std::make_unique<yskn::EngineGlimmer>(req.model_path, max_ctx, flags);
  return std::make_unique<EngineGlimmerAdapter>(std::move(eng), dev, c.model.hidden, c.model.layers);
}

const bool g_glimmer_v2_registered = []() {
  yskn::register_v2_engine_factory("glimmer", open_glimmer_v2);
  return true;
}();

}  // namespace
