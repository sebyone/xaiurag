// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// binary_store.cpp — append-only binary persistence for xaiurag (no SQL).

#include "xaiurag/binary_store.hpp"

#include "xaiurag/store_error.hpp"  // StoreError (no core-header/curl dependency)

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <unordered_set>

namespace xaiurag {

namespace {

constexpr char kMagic[8] = {'X', 'A', 'I', 'U', 'R', 'A', 'G', '1'};
constexpr uint32_t kFormatVersion = 1;

enum Tag : uint8_t {
  kTagStore = 1,
  kTagFile = 2,
  kTagChunk = 3,
  kTagBatch = 4,
  kTagDeleteStore = 5,
  kTagDeleteFile = 6,
  kTagDeleteChunk = 7,
};

// ---- little-endian serialization into/from a byte buffer -----------------
struct Writer {
  std::string buf;
  void u8(uint8_t v) { buf.push_back((char)v); }
  void u32(uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back((char)((v >> (8 * i)) & 0xFF));
  }
  void i32(int32_t v) { u32((uint32_t)v); }
  void i64(int64_t v) {
    uint64_t u = (uint64_t)v;
    for (int i = 0; i < 8; ++i) buf.push_back((char)((u >> (8 * i)) & 0xFF));
  }
  void str(const std::string& s) {
    u32((uint32_t)s.size());
    buf.append(s);
  }
  void kv(const KeyValues& m) {
    u32((uint32_t)m.size());
    for (const auto& [k, v] : m) { str(k); str(v); }
  }
  void vec(const std::vector<float>& v) {
    u32((uint32_t)v.size());
    buf.append(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
  }
};

struct Reader {
  const char* p;
  const char* end;
  bool ok = true;
  Reader(const char* data, size_t n) : p(data), end(data + n) {}
  bool avail(size_t n) const { return (size_t)(end - p) >= n; }
  uint8_t u8() { if (!avail(1)) { ok = false; return 0; } return (uint8_t)*p++; }
  uint32_t u32() {
    if (!avail(4)) { ok = false; return 0; }
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= (uint32_t)(uint8_t)p[i] << (8 * i);
    p += 4;
    return v;
  }
  int32_t i32() { return (int32_t)u32(); }
  int64_t i64() {
    if (!avail(8)) { ok = false; return 0; }
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t)(uint8_t)p[i] << (8 * i);
    p += 8;
    return (int64_t)v;
  }
  std::string str() {
    uint32_t n = u32();
    if (!ok || !avail(n)) { ok = false; return {}; }
    std::string s(p, n);
    p += n;
    return s;
  }
  KeyValues kv() {
    KeyValues m;
    uint32_t n = u32();
    for (uint32_t i = 0; i < n && ok; ++i) {
      std::string k = str();
      std::string v = str();
      if (ok) m[k] = v;
    }
    return m;
  }
  std::vector<float> vec() {
    uint32_t n = u32();
    std::vector<float> v;
    if (!ok || !avail((size_t)n * sizeof(float))) { ok = false; return v; }
    v.resize(n);
    std::memcpy(v.data(), p, (size_t)n * sizeof(float));
    p += (size_t)n * sizeof(float);
    return v;
  }
};

// ---- per-record payload codecs ------------------------------------------
std::string enc_store(const StoreRec& s) {
  Writer w;
  w.str(s.id); w.str(s.name); w.str(s.embedding_model);
  w.i32(s.dimension); w.i64(s.created_at); w.kv(s.metadata);
  return w.buf;
}
StoreRec dec_store(Reader& r) {
  StoreRec s;
  s.id = r.str(); s.name = r.str(); s.embedding_model = r.str();
  s.dimension = r.i32(); s.created_at = r.i64(); s.metadata = r.kv();
  return s;
}
std::string enc_file(const FileRec& f) {
  Writer w;
  w.str(f.id); w.str(f.store_id); w.str(f.filename); w.str(f.status);
  w.i64(f.created_at); w.i32(f.chunk_count); w.str(f.last_error);
  w.kv(f.metadata); w.str(f.batch_id);
  return w.buf;
}
FileRec dec_file(Reader& r) {
  FileRec f;
  f.id = r.str(); f.store_id = r.str(); f.filename = r.str(); f.status = r.str();
  f.created_at = r.i64(); f.chunk_count = r.i32(); f.last_error = r.str();
  f.metadata = r.kv(); f.batch_id = r.str();
  return f;
}
std::string enc_chunk(const ChunkRec& c) {
  Writer w;
  w.i64(c.id); w.str(c.file_id); w.str(c.store_id); w.i32(c.chunk_index);
  w.str(c.content); w.vec(c.embedding);
  return w.buf;
}
ChunkRec dec_chunk(Reader& r) {
  ChunkRec c;
  c.id = r.i64(); c.file_id = r.str(); c.store_id = r.str();
  c.chunk_index = r.i32(); c.content = r.str(); c.embedding = r.vec();
  return c;
}
std::string enc_batch(const BatchRec& b) {
  Writer w;
  w.str(b.id); w.str(b.store_id); w.str(b.status); w.i64(b.created_at);
  w.i32(b.total); w.i32(b.completed); w.i32(b.failed);
  return w.buf;
}
BatchRec dec_batch(Reader& r) {
  BatchRec b;
  b.id = r.str(); b.store_id = r.str(); b.status = r.str(); b.created_at = r.i64();
  b.total = r.i32(); b.completed = r.i32(); b.failed = r.i32();
  return b;
}

}  // namespace

// ===========================================================================
// Impl
// ===========================================================================
struct BinaryStore::Impl {
  std::string path;
  bool backed = false;
  std::ofstream out;             // append stream (file-backed only)
  int64_t chunk_seq = 0;         // next chunk id

  std::unordered_map<std::string, StoreRec> stores;
  std::unordered_map<std::string, FileRec> files;
  std::unordered_map<int64_t, ChunkRec> chunks;
  std::unordered_map<std::string, BatchRec> batches;

  // Append one tagged record to the file (no-op when in-memory).
  void append(uint8_t tag, const std::string& payload) {
    if (!backed) return;
    char hdr[5];
    hdr[0] = (char)tag;
    uint32_t n = (uint32_t)payload.size();
    for (int i = 0; i < 4; ++i) hdr[1 + i] = (char)((n >> (8 * i)) & 0xFF);
    out.write(hdr, 5);
    out.write(payload.data(), payload.size());
  }

  // Serialize a compacted snapshot (header + only live records) to a stream,
  // in the on-disk binary format. Shared by compact() and save_to(). The byte
  // count written equals the size of a freshly compacted file.
  int64_t write_snapshot(std::ostream& o) const {
    int64_t n_bytes = 16;  // header: magic(8) + version(4) + reserved(4)
    o.write(kMagic, 8);
    char v[8] = {0}; v[0] = (char)(kFormatVersion & 0xFF);
    o.write(v, 8);
    auto emit = [&](uint8_t tag, const std::string& payload) {
      char hdr[5]; hdr[0] = (char)tag;
      uint32_t n = (uint32_t)payload.size();
      for (int i = 0; i < 4; ++i) hdr[1 + i] = (char)((n >> (8 * i)) & 0xFF);
      o.write(hdr, 5); o.write(payload.data(), payload.size());
      n_bytes += 5 + (int64_t)payload.size();
    };
    for (const auto& [_, s] : stores)  emit(kTagStore, enc_store(s));
    for (const auto& [_, f] : files)   emit(kTagFile,  enc_file(f));
    for (const auto& [_, b] : batches) emit(kTagBatch, enc_batch(b));
    for (const auto& [_, c] : chunks)  emit(kTagChunk, enc_chunk(c));
    return n_bytes;
  }

  void open_and_load() {
    if (path.empty() || path == ":memory:") { backed = false; return; }
    backed = true;

    // Read existing file (if any) and rebuild indexes.
    std::ifstream in(path, std::ios::binary);
    if (in.good()) {
      std::string all((std::istreambuf_iterator<char>(in)),
                      std::istreambuf_iterator<char>());
      in.close();
      if (all.size() >= 16 && std::memcmp(all.data(), kMagic, 8) == 0) {
        size_t pos = 16;  // skip header (magic 8 + version 4 + reserved 4)
        while (pos + 5 <= all.size()) {
          uint8_t tag = (uint8_t)all[pos];
          uint32_t len = 0;
          for (int i = 0; i < 4; ++i)
            len |= (uint32_t)(uint8_t)all[pos + 1 + i] << (8 * i);
          size_t body = pos + 5;
          if (body + len > all.size()) break;  // torn tail: stop
          Reader r(all.data() + body, len);
          apply(tag, r);
          pos = body + len;
        }
      } else if (!all.empty()) {
        throw StoreError("binary store: bad magic in " + path);
      }
    }

    // Open for append, writing the header if the file is new/empty.
    bool need_header = true;
    {
      std::ifstream chk(path, std::ios::binary | std::ios::ate);
      if (chk.good() && chk.tellg() >= 16) need_header = false;
    }
    out.open(path, std::ios::binary | std::ios::app);
    if (!out.is_open()) throw StoreError("binary store: cannot open " + path);
    if (need_header) {
      out.write(kMagic, 8);
      char v[8] = {0};
      v[0] = (char)(kFormatVersion & 0xFF);
      out.write(v, 8);  // version (4) + reserved (4)
      out.flush();
    }
  }

  // Apply a decoded record to the in-memory state (used during load).
  void apply(uint8_t tag, Reader& r) {
    switch (tag) {
      case kTagStore: { StoreRec s = dec_store(r); if (r.ok) stores[s.id] = s; break; }
      case kTagFile:  { FileRec f = dec_file(r);  if (r.ok) files[f.id] = f; break; }
      case kTagChunk: {
        ChunkRec c = dec_chunk(r);
        if (r.ok) { chunks[c.id] = c; if (c.id >= chunk_seq) chunk_seq = c.id + 1; }
        break;
      }
      case kTagBatch: { BatchRec b = dec_batch(r); if (r.ok) batches[b.id] = b; break; }
      case kTagDeleteStore: { std::string id = r.str(); if (r.ok) cascade_delete_store(id); break; }
      case kTagDeleteFile:  { std::string id = r.str(); if (r.ok) remove_file(id); break; }
      case kTagDeleteChunk: { int64_t id = r.i64(); if (r.ok) chunks.erase(id); break; }
      default: break;  // unknown tag: ignore (forward-compat)
    }
  }

  void remove_file(const std::string& file_id) {
    // Drop the file and all its chunks from memory.
    for (auto it = chunks.begin(); it != chunks.end();) {
      if (it->second.file_id == file_id) it = chunks.erase(it);
      else ++it;
    }
    files.erase(file_id);
  }

  void cascade_delete_store(const std::string& store_id) {
    for (auto it = chunks.begin(); it != chunks.end();) {
      if (it->second.store_id == store_id) it = chunks.erase(it);
      else ++it;
    }
    for (auto it = files.begin(); it != files.end();) {
      if (it->second.store_id == store_id) it = files.erase(it);
      else ++it;
    }
    for (auto it = batches.begin(); it != batches.end();) {
      if (it->second.store_id == store_id) it = batches.erase(it);
      else ++it;
    }
    stores.erase(store_id);
  }
};

// ===========================================================================
// BinaryStore
// ===========================================================================
BinaryStore::BinaryStore(const std::string& path)
    : impl_(std::make_unique<Impl>()) {
  impl_->path = path;
  impl_->open_and_load();
}
BinaryStore::~BinaryStore() { if (impl_->out.is_open()) impl_->out.flush(); }

bool BinaryStore::file_backed() const { return impl_->backed; }
const std::string& BinaryStore::path() const { return impl_->path; }
std::string BinaryStore::format_version() const {
  return "xaiurag-binary-v" + std::to_string(kFormatVersion);
}

void BinaryStore::flush() {
  if (impl_->out.is_open()) impl_->out.flush();
}

// --- stores ---
void BinaryStore::put_store(const StoreRec& s) {
  impl_->append(kTagStore, enc_store(s));
  impl_->stores[s.id] = s;
}
const StoreRec* BinaryStore::get_store(const std::string& id) const {
  auto it = impl_->stores.find(id);
  return it == impl_->stores.end() ? nullptr : &it->second;
}
std::vector<const StoreRec*> BinaryStore::all_stores() const {
  std::vector<const StoreRec*> v;
  v.reserve(impl_->stores.size());
  for (const auto& [_, s] : impl_->stores) v.push_back(&s);
  return v;
}
void BinaryStore::delete_store(const std::string& id) {
  Writer w; w.str(id);
  impl_->append(kTagDeleteStore, w.buf);
  impl_->cascade_delete_store(id);
}

// --- files ---
void BinaryStore::put_file(const FileRec& f) {
  impl_->append(kTagFile, enc_file(f));
  impl_->files[f.id] = f;
}
const FileRec* BinaryStore::get_file(const std::string& id) const {
  auto it = impl_->files.find(id);
  return it == impl_->files.end() ? nullptr : &it->second;
}
std::vector<const FileRec*> BinaryStore::files_of_store(
    const std::string& store_id) const {
  std::vector<const FileRec*> v;
  for (const auto& [_, f] : impl_->files)
    if (f.store_id == store_id) v.push_back(&f);
  return v;
}
std::vector<const FileRec*> BinaryStore::files_of_batch(
    const std::string& batch_id) const {
  std::vector<const FileRec*> v;
  for (const auto& [_, f] : impl_->files)
    if (f.batch_id == batch_id) v.push_back(&f);
  return v;
}
int BinaryStore::count_completed_files(const std::string& store_id) const {
  int n = 0;
  for (const auto& [_, f] : impl_->files)
    if (f.store_id == store_id && f.status == "completed") ++n;
  return n;
}
void BinaryStore::delete_file(const std::string& id) {
  Writer w; w.str(id);
  impl_->append(kTagDeleteFile, w.buf);
  impl_->remove_file(id);
}

// --- chunks ---
int64_t BinaryStore::next_chunk_id() { return impl_->chunk_seq++; }
void BinaryStore::put_chunk(const ChunkRec& c) {
  impl_->append(kTagChunk, enc_chunk(c));
  impl_->chunks[c.id] = c;
  if (c.id >= impl_->chunk_seq) impl_->chunk_seq = c.id + 1;
}
const ChunkRec* BinaryStore::get_chunk(int64_t id) const {
  auto it = impl_->chunks.find(id);
  return it == impl_->chunks.end() ? nullptr : &it->second;
}
std::vector<const ChunkRec*> BinaryStore::chunks_of_store(
    const std::string& store_id) const {
  std::vector<const ChunkRec*> v;
  for (const auto& [_, c] : impl_->chunks)
    if (c.store_id == store_id) v.push_back(&c);
  return v;
}

// --- batches ---
void BinaryStore::put_batch(const BatchRec& b) {
  impl_->append(kTagBatch, enc_batch(b));
  impl_->batches[b.id] = b;
}
const BatchRec* BinaryStore::get_batch(const std::string& id) const {
  auto it = impl_->batches.find(id);
  return it == impl_->batches.end() ? nullptr : &it->second;
}

// --- compaction: rewrite the file with only live records ------------------
void BinaryStore::compact() {
  if (!impl_->backed) return;
  std::string tmp = impl_->path + ".compact";
  {
    std::ofstream o(tmp, std::ios::binary | std::ios::trunc);
    if (!o.is_open()) throw StoreError("compact: cannot open " + tmp);
    impl_->write_snapshot(o);
    o.flush();
  }
  impl_->out.close();
  std::remove(impl_->path.c_str());
  if (std::rename(tmp.c_str(), impl_->path.c_str()) != 0)
    throw StoreError("compact: rename failed for " + impl_->path);
  impl_->out.open(impl_->path, std::ios::binary | std::ios::app);
}

// --- total reset: drop everything, keep only the header -------------------
void BinaryStore::reset() {
  // Clear all in-memory state.
  impl_->stores.clear();
  impl_->files.clear();
  impl_->chunks.clear();
  impl_->batches.clear();
  impl_->chunk_seq = 0;
  if (!impl_->backed) return;  // in-memory: nothing on disk to truncate

  // Truncate the file to a fresh header and keep the append stream usable.
  impl_->out.close();
  {
    std::ofstream o(impl_->path, std::ios::binary | std::ios::trunc);
    if (!o.is_open()) throw StoreError("reset: cannot open " + impl_->path);
    o.write(kMagic, 8);
    char v[8] = {0};
    v[0] = (char)(kFormatVersion & 0xFF);
    o.write(v, 8);  // version (4) + reserved (4)
    o.flush();
    if (!o.good()) throw StoreError("reset: write failed for " + impl_->path);
  }
  impl_->out.open(impl_->path, std::ios::binary | std::ios::app);
  if (!impl_->out.is_open())
    throw StoreError("reset: cannot reopen " + impl_->path);
}

// --- snapshot / backup to an arbitrary path -------------------------------
void BinaryStore::save_to(const std::string& dest_path) const {
  std::ofstream o(dest_path, std::ios::binary | std::ios::trunc);
  if (!o.is_open()) throw StoreError("save_to: cannot open " + dest_path);
  impl_->write_snapshot(o);
  o.flush();
  if (!o.good()) throw StoreError("save_to: write failed for " + dest_path);
}

// --- sizes and counts -----------------------------------------------------
int64_t BinaryStore::file_bytes() const {
  if (!impl_->backed) return 0;
  std::ifstream in(impl_->path, std::ios::binary | std::ios::ate);
  if (!in.good()) return 0;
  return (int64_t)in.tellg();
}

int64_t BinaryStore::compacted_bytes() const {
  // Count without writing: header + per-record (5-byte tag/len + payload).
  int64_t n = 16;
  for (const auto& [_, s] : impl_->stores)  n += 5 + (int64_t)enc_store(s).size();
  for (const auto& [_, f] : impl_->files)   n += 5 + (int64_t)enc_file(f).size();
  for (const auto& [_, b] : impl_->batches) n += 5 + (int64_t)enc_batch(b).size();
  for (const auto& [_, c] : impl_->chunks)  n += 5 + (int64_t)enc_chunk(c).size();
  return n;
}

int BinaryStore::store_count() const { return (int)impl_->stores.size(); }
int BinaryStore::file_count()  const { return (int)impl_->files.size(); }
int64_t BinaryStore::chunk_count() const { return (int64_t)impl_->chunks.size(); }
int BinaryStore::batch_count() const { return (int)impl_->batches.size(); }

}  // namespace xaiurag
