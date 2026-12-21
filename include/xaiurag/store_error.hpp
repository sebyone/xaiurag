// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// store_error.hpp — the exception type thrown by the binary-store primitives.
//
// This header belongs to the `xaiurag_store` static library (the curl-free
// knowledge-file primitives) and has no other xaiurag dependency, so the store
// library stands alone. The core library's `xaiurag::Error` derives from
// `StoreError`, so catching `Error` still catches store-level failures and the
// Python binding maps both to `XaiuragError`.

#ifndef XAIURAG_STORE_ERROR_HPP
#define XAIURAG_STORE_ERROR_HPP

#include <stdexcept>
#include <string>

namespace xaiurag {

// Base error for xaiurag. Thrown directly by the binary store; the core API's
// `Error` (xaiurag.hpp) derives from it.
class StoreError : public std::runtime_error {
 public:
  explicit StoreError(const std::string& what) : std::runtime_error(what) {}
};

}  // namespace xaiurag

#endif  // XAIURAG_STORE_ERROR_HPP
