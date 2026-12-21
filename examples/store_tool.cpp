// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// store_tool.cpp — a tiny CLI for maintaining a xaiurag knowledge file.
//
// It links ONLY the `xaiurag_store` static library: the binary-store
// primitives, with NO core API and NO libcurl. That is the point of the
// library split — a standalone tool can inspect and maintain the knowledge file
// without pulling in embeddings, HTTP, or the vector index. (If this ever fails
// to link against curl/core symbols, the split has leaked.)
//
// Subcommands (operate purely on store-level records):
//   stats  <db>          sizes, live record counts, reclaimable bytes
//   vacuum <db>          compact in place (drop tombstoned/overwritten records)
//   reset  <db>          empty everything (truncate the file to its header)
//   backup <db> <dest>   write a compacted native snapshot to <dest>
//
// Note: JSONL export/import are CORE-level (they involve the embedder/JSON
// layer in the xaiurag core library), so they are intentionally NOT here — use
// the Client API (C++ or Python) for those. `backup` is the store-level,
// curl-free equivalent for a native snapshot.

#include "xaiurag/binary_store.hpp"
#include "xaiurag/store_error.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using namespace xaiurag;

namespace {

int usage(const char* argv0) {
  std::fprintf(stderr,
      "usage: %s <command> <db> [args]\n"
      "commands:\n"
      "  stats  <db>          sizes, live counts, reclaimable bytes\n"
      "  vacuum <db>          compact in place (drop dead records)\n"
      "  reset  <db>          empty everything (truncate to header)\n"
      "  backup <db> <dest>   write a compacted native snapshot to <dest>\n",
      argv0);
  return 2;
}

void print_stats(const BinaryStore& s) {
  const int64_t fb = s.file_bytes();
  const int64_t cb = s.compacted_bytes();
  const int64_t reclaim = (fb > cb) ? (fb - cb) : 0;
  std::printf("path:              %s\n", s.path().c_str());
  std::printf("file_backed:       %s\n", s.file_backed() ? "yes" : "no");
  std::printf("file_bytes:        %lld\n", (long long)fb);
  std::printf("stores:            %d\n", s.store_count());
  std::printf("files:             %d\n", s.file_count());
  std::printf("chunks:            %lld\n", (long long)s.chunk_count());
  std::printf("batches:           %d\n", s.batch_count());
  std::printf("reclaimable_bytes: %lld\n", (long long)reclaim);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) return usage(argv[0]);
  const std::string cmd = argv[1];
  const std::string db = argv[2];

  try {
    if (cmd == "stats") {
      BinaryStore s(db);
      print_stats(s);
    } else if (cmd == "vacuum") {
      BinaryStore s(db);
      int64_t before = s.file_bytes();
      s.compact();
      std::printf("vacuumed %s: %lld -> %lld bytes\n", db.c_str(),
                  (long long)before, (long long)s.file_bytes());
    } else if (cmd == "reset") {
      BinaryStore s(db);
      s.reset();
      std::printf("reset %s: now %lld bytes (header only)\n", db.c_str(),
                  (long long)s.file_bytes());
    } else if (cmd == "backup") {
      if (argc < 4) return usage(argv[0]);
      const std::string dest = argv[3];
      BinaryStore s(db);
      s.save_to(dest);
      std::printf("backed up %s -> %s (%lld bytes)\n", db.c_str(), dest.c_str(),
                  (long long)s.compacted_bytes());
    } else {
      return usage(argv[0]);
    }
  } catch (const StoreError& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
