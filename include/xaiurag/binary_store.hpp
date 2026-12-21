// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// binary_store.hpp — xaiurag's own append-only binary persistence layer.
//
// This replaces the embedded SQLite storage engine entirely: there is no SQL
// anywhere in xaiurag. The store is a single file holding length-prefixed,
// tagged records (stores, files, chunks, batches, and tombstones). All data is
// written append-only; deletes append a tombstone. On open the file is scanned
// once to rebuild in-memory indexes (id -> record), so lookups are O(1) and
// relations (store->files, file->chunks, batch->files) are precomputed.
//
// The format is deliberately simple and self-contained:
//
//   Header: magic "XAIURAG1" (8) | uint32 format_version | uint32 reserved
//   Record: uint8 tag | uint32 payload_len | payload[payload_len]
//
// Payloads are little-endian; strings are uint32 length + bytes; maps are
// uint32 count + (key,value) string pairs; float vectors are uint32 count +
// raw float32[]. Integers in payloads are fixed-width little-endian.
//
// Durability: writes are buffered by the OS; call flush() (also done on each
// mutating API in xaiurag) to fsync. A torn tail record on crash is detected
// on the next open (length/bounds check) and ignored — earlier records remain
// valid because the format is append-only.

#ifndef XAIURAG_BINARY_STORE_HPP
#define XAIURAG_BINARY_STORE_HPP

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace xaiurag {

using KeyValues = std::map<std::string, std::string>;

// Persisted record shapes (mirror the public DTOs, storage-side).
struct StoreRec {
  std::string id;
  std::string name;
  std::string embedding_model;
  int32_t dimension = 0;
  int64_t created_at = 0;
  KeyValues metadata;
};

struct FileRec {
  std::string id;
  std::string store_id;
  std::string filename;
  std::string status;        // "in_progress" | "completed" | "failed" | ...
  int64_t created_at = 0;
  int32_t chunk_count = 0;
  std::string last_error;
  KeyValues metadata;
  std::string batch_id;      // "" if not part of a batch
};

struct ChunkRec {
  int64_t id = 0;            // store-assigned, monotonically increasing
  std::string file_id;
  std::string store_id;
  int32_t chunk_index = 0;
  std::string content;
  std::vector<float> embedding;
};

struct BatchRec {
  std::string id;
  std::string store_id;
  std::string status;
  int64_t created_at = 0;
  int32_t total = 0;
  int32_t completed = 0;
  int32_t failed = 0;
};

// A single-file, append-only record store with in-memory indexes. Not
// thread-safe (one per Client, matching xaiurag's contract). An empty path or
// ":memory:" keeps everything in RAM with no file backing.
class BinaryStore {
 public:
  explicit BinaryStore(const std::string& path);
  ~BinaryStore();

  BinaryStore(const BinaryStore&) = delete;
  BinaryStore& operator=(const BinaryStore&) = delete;

  // --- stores ---
  void put_store(const StoreRec& s);                 // insert or replace
  const StoreRec* get_store(const std::string& id) const;
  std::vector<const StoreRec*> all_stores() const;   // unordered
  void delete_store(const std::string& id);          // cascades (files/chunks/batches)

  // --- files ---
  void put_file(const FileRec& f);
  const FileRec* get_file(const std::string& id) const;
  std::vector<const FileRec*> files_of_store(const std::string& store_id) const;
  std::vector<const FileRec*> files_of_batch(const std::string& batch_id) const;
  int count_completed_files(const std::string& store_id) const;
  void delete_file(const std::string& id);           // removes its chunks too

  // --- chunks ---
  int64_t next_chunk_id();                            // allocate a fresh id
  void put_chunk(const ChunkRec& c);
  const ChunkRec* get_chunk(int64_t id) const;
  std::vector<const ChunkRec*> chunks_of_store(const std::string& store_id) const;

  // --- batches ---
  void put_batch(const BatchRec& b);
  const BatchRec* get_batch(const std::string& id) const;

  // Flush buffered writes to disk (fsync when file-backed).
  void flush();

  // Rewrite the file dropping tombstoned/overwritten records. Optional.
  void compact();

  // Drop ALL records (stores, files, chunks, batches) and reset the chunk-id
  // sequence. File-backed: the backing file is truncated to just its 16-byte
  // header and the append stream stays usable. In-memory: clears RAM. This is
  // irreversible — back up or export first if the data matters.
  void reset();

  // Write a compacted snapshot (header + only live records) to dest_path, in
  // the same binary format, without touching this store's own file. Works for
  // an in-memory store too. Overwrites dest_path.
  void save_to(const std::string& dest_path) const;

  // Current on-disk size of this store's file (0 when in-memory or absent).
  int64_t file_bytes() const;

  // Size a freshly compacted file would occupy (header + live records only).
  // file_bytes() - compacted_bytes() is what compact() would reclaim.
  int64_t compacted_bytes() const;

  // Live (non-tombstoned) record counts. (all_stores()/chunks_of_store() above
  // give the records themselves for export.)
  int store_count() const;
  int file_count() const;
  int64_t chunk_count() const;
  int batch_count() const;

  bool file_backed() const;
  std::string format_version() const;
  const std::string& path() const;  // "" or ":memory:" when not file-backed

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xaiurag

#endif  // XAIURAG_BINARY_STORE_HPP
