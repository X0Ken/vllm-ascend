// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include <ATen/ATen.h>
#include <acl/acl.h>
#include <torch/custom_class.h>
#include <array>

// The operator accepts an owner, never a caller-supplied device address table.
// Keep imports alive for the lifetime of the captured graphs on this TP group.
class TpWindow final : public torch::CustomClassHolder {
  static constexpr size_t Ranks = 8, Bytes = 2 << 20, KeySize = 128;
  using Key = std::array<char, KeySize>;
  int64_t rank_;
  void* local_ = nullptr;
  Key key_{};
  std::vector<Key> imports_;
  at::Tensor table_;
  static void check(aclError rc) { TORCH_CHECK(rc == ACL_SUCCESS, "TP window ACL failure ", rc); }

 public:
  explicit TpWindow(int64_t rank) : rank_(rank) { TORCH_CHECK(rank >= 0 && rank < Ranks); }
  int64_t localPid() {
    int32_t pid = 0, device = -1;
    check(aclrtGetDevice(&device));
    if (device != rank_) return -1;
    for (int i = 0; i < Ranks; i++) {
      if (i == rank_) continue;
      uint64_t topology = 0;
      if (aclrtGetDevicesTopo(rank_, i, &topology) != ACL_SUCCESS || !(topology & 1)) return -1;
    }
    check(aclrtDeviceGetBareTgid(&pid));
    return pid;
  }
  at::Tensor exportKey(std::vector<int64_t> peers) {
    TORCH_CHECK(!local_ && peers.size() == Ranks - 1);
    std::vector<int32_t> ids(peers.begin(), peers.end());
    check(aclrtMalloc(&local_, Bytes, ACL_MEM_MALLOC_HUGE_FIRST_P2P));
    check(aclrtMemset(local_, Bytes, 0, Bytes));
    check(aclrtIpcMemGetExportKey(local_, Bytes, key_.data(), KeySize, 0));
    check(aclrtIpcMemSetImportPid(key_.data(), ids.data(), ids.size()));
    return at::from_blob(key_.data(), {KeySize}, at::kByte).clone();
  }
  void connect(std::vector<at::Tensor> keys) {
    TORCH_CHECK(local_ && keys.size() == Ranks && imports_.empty());
    auto addresses = at::empty({Ranks + 1}, at::TensorOptions().device(at::kCPU).dtype(at::kLong));
    auto ptr = addresses.data_ptr<int64_t>();
    for (int i = 0; i < Ranks; i++) {
      void* addr = local_;
      if (i != rank_) {
        auto& t = keys[i];
        TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == at::kByte && t.numel() == KeySize && t.is_contiguous());
        Key k{};
        std::memcpy(k.data(), t.data_ptr(), KeySize);
        TORCH_CHECK(k.back() == 0);
        check(aclrtIpcMemImportByKey(&addr, k.data(), 1));
        imports_.push_back(k);
      }
      ptr[i] = reinterpret_cast<int64_t>(addr);
    }
    ptr[Ranks] = rank_;
    table_ = addresses.to(at::Device(at::kPrivateUse1, rank_));
  }
  const at::Tensor& table() const {
    TORCH_CHECK(table_.defined() && imports_.size() == Ranks - 1);
    return table_;
  }
  void disconnect() {
    table_.reset();
    while (!imports_.empty()) {
      check(aclrtIpcMemClose(imports_.back().data()));
      imports_.pop_back();
    }
  }
  void close() {
    TORCH_CHECK(imports_.empty());
    if (local_) {
      check(aclrtIpcMemClose(key_.data()));
      check(aclrtFree(local_));
      local_ = nullptr;
    }
  }
  ~TpWindow() override {
    for (auto& k : imports_) aclrtIpcMemClose(k.data());
    if (local_) {
      aclrtIpcMemClose(key_.data());
      aclrtFree(local_);
    }
  }
};
