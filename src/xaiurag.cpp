// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// xaiurag.cpp — synchronous implementation over xaiurag's own binary store.
//
// There is NO SQL in xaiurag. Persistence is a single append-only binary file
// (see binary_store.{hpp,cpp}); on open it is scanned once to rebuild in-memory
// indexes. Data goes in and out exclusively through the xaiurag API below.
//
// Vector similarity search does not use any database feature: each chunk's
// embedding is persisted as a raw float vector; the embeddings are loaded into
// an in-memory VectorIndex (brute force by default, or a pgvector-style HNSW
// graph), which answers search(). See vector_index.{hpp,cpp}.

#include "xaiurag/xaiurag.hpp"

#include "xaiurag/binary_store.hpp"
#include "xaiurag/providers.hpp"   // RerankClient, for the optional in-engine rerank
#include "xaiurag/vector_index.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <sstream>
#include <unordered_map>

namespace xaiurag {

namespace {
Metric to_metric(DistanceMetric m) {
  switch (m) {
    case DistanceMetric::kL2:               return Metric::kL2;
    case DistanceMetric::kInnerProduct:     return Metric::kInnerProduct;
    case DistanceMetric::kCosineNormalized: return Metric::kCosineNormalized;
    case DistanceMetric::kCosine:
    default:                                return Metric::kCosine;
  }
}

// L2-normalize a vector in place. Used on ingest/query for kCosineNormalized so
// the cheap (1 - dot) distance is always correct, even for custom embedders.
void l2_normalize(std::vector<float>& v) {
  double n = 0;
  for (float x : v) n += (double)x * x;
  n = std::sqrt(n);
  if (n > 0) for (float& x : v) x = (float)(x / n);
}

// ---------------------------------------------------------------------------
// Minimal JSON for the JSONL export/import format. Self-contained (no JSON
// dependency, in keeping with xaiurag's no-vendored-source rule). It only has
// to round-trip the fixed export schema below, not arbitrary JSON.
// ---------------------------------------------------------------------------
namespace json {

// Escape a UTF-8 string into a JSON string body (without the surrounding quotes).
std::string esc(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':  o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n";  break;
      case '\r': o += "\\r";  break;
      case '\t': o += "\\t";  break;
      case '\b': o += "\\b";  break;
      case '\f': o += "\\f";  break;
      default:
        if (c < 0x20) {  // other control chars -> \u00XX
          static const char* hex = "0123456789abcdef";
          o += "\\u00";
          o += hex[(c >> 4) & 0xF];
          o += hex[c & 0xF];
        } else {
          o += (char)c;
        }
    }
  }
  return o;
}

// Format a float losslessly (round-trippable) using the shortest form that
// parses back exactly. We use max precision; parsing uses std::strtof.
std::string num(float f) {
  std::ostringstream os;
  os.precision(9);  // 9 significant digits round-trips any float32
  os << f;
  return os.str();
}

// --- tiny scanning parser over one JSON object (one export line) ----------
struct Parser {
  const char* p;
  const char* end;
  bool ok = true;
  explicit Parser(const std::string& s) : p(s.data()), end(s.data() + s.size()) {}

  void skip_ws() { while (p < end && (*p==' '||*p=='\t'||*p=='\r'||*p=='\n')) ++p; }
  bool eat(char c) { skip_ws(); if (p < end && *p == c) { ++p; return true; } ok = false; return false; }
  char peek() { skip_ws(); return p < end ? *p : '\0'; }

  std::string str() {  // expects a JSON string; returns its decoded value
    std::string out;
    skip_ws();
    if (p >= end || *p != '"') { ok = false; return out; }
    ++p;
    while (p < end && *p != '"') {
      char c = *p++;
      if (c == '\\' && p < end) {
        char e = *p++;
        switch (e) {
          case '"':  out += '"';  break;
          case '\\': out += '\\'; break;
          case '/':  out += '/';  break;
          case 'n':  out += '\n'; break;
          case 'r':  out += '\r'; break;
          case 't':  out += '\t'; break;
          case 'b':  out += '\b'; break;
          case 'f':  out += '\f'; break;
          case 'u': {
            if (end - p < 4) { ok = false; return out; }
            int cp = 0;
            for (int i = 0; i < 4; ++i) {
              char h = *p++;
              cp <<= 4;
              if (h >= '0' && h <= '9') cp |= h - '0';
              else if (h >= 'a' && h <= 'f') cp |= h - 'a' + 10;
              else if (h >= 'A' && h <= 'F') cp |= h - 'A' + 10;
              else { ok = false; return out; }
            }
            // Encode the (BMP) code point as UTF-8. The exporter only emits
            // \u00XX for control chars, so a simple encoder suffices.
            if (cp < 0x80) out += (char)cp;
            else if (cp < 0x800) {
              out += (char)(0xC0 | (cp >> 6));
              out += (char)(0x80 | (cp & 0x3F));
            } else {
              out += (char)(0xE0 | (cp >> 12));
              out += (char)(0x80 | ((cp >> 6) & 0x3F));
              out += (char)(0x80 | (cp & 0x3F));
            }
            break;
          }
          default: ok = false; return out;
        }
      } else {
        out += c;
      }
    }
    if (p < end && *p == '"') ++p; else ok = false;
    return out;
  }

  int64_t integer() {
    skip_ws();
    const char* s = p;
    while (p < end && (*p=='-'||*p=='+'||(*p>='0'&&*p<='9'))) ++p;
    if (s == p) { ok = false; return 0; }
    return std::strtoll(std::string(s, p).c_str(), nullptr, 10);
  }

  // Parse a JSON array of numbers into a float vector.
  std::vector<float> float_array() {
    std::vector<float> v;
    if (!eat('[')) return v;
    skip_ws();
    if (peek() == ']') { ++p; return v; }
    while (ok) {
      skip_ws();
      const char* s = p;
      while (p < end && (*p=='-'||*p=='+'||*p=='.'||*p=='e'||*p=='E'||(*p>='0'&&*p<='9'))) ++p;
      if (s == p) { ok = false; break; }
      v.push_back(std::strtof(std::string(s, p).c_str(), nullptr));
      skip_ws();
      if (p < end && *p == ',') { ++p; continue; }
      if (p < end && *p == ']') { ++p; break; }
      ok = false; break;
    }
    return v;
  }

  // Parse a JSON object of string->string into a KeyValues map.
  Metadata string_map() {
    Metadata m;
    if (!eat('{')) return m;
    skip_ws();
    if (peek() == '}') { ++p; return m; }
    while (ok) {
      std::string k = str();
      if (!eat(':')) break;
      std::string val = str();
      if (ok) m[k] = val;
      skip_ws();
      if (p < end && *p == ',') { ++p; continue; }
      if (p < end && *p == '}') { ++p; break; }
      ok = false; break;
    }
    return m;
  }

  // Advance to the value of a given top-level key in the current object. The
  // export lines are flat objects, so a linear scan for "key": is enough.
  // Leaves p just after the ':' of that key. Returns false if not found.
  bool seek_key(const std::string& key) {
    std::string needle = "\"" + key + "\"";
    std::string hay(p, end);
    size_t pos = hay.find(needle);
    if (pos == std::string::npos) return false;
    const char* kp = p + pos + needle.size();
    // skip whitespace then ':'
    while (kp < end && (*kp==' '||*kp=='\t')) ++kp;
    if (kp >= end || *kp != ':') return false;
    p = kp + 1;
    return true;
  }
};

// Emit one JSON key:"string" pair into a stream buffer.
void kv_str(std::string& o, const char* k, const std::string& v, bool first=false) {
  if (!first) o += ',';
  o += '"'; o += k; o += "\":\""; o += esc(v); o += '"';
}
void kv_int(std::string& o, const char* k, int64_t v) {
  o += ",\""; o += k; o += "\":"; o += std::to_string(v);
}
void kv_map(std::string& o, const char* k, const Metadata& m) {
  o += ",\""; o += k; o += "\":{";
  bool first = true;
  for (const auto& [mk, mv] : m) {
    if (!first) o += ',';
    o += '"'; o += esc(mk); o += "\":\""; o += esc(mv); o += '"';
    first = false;
  }
  o += '}';
}
void kv_vec(std::string& o, const char* k, const std::vector<float>& v) {
  o += ",\""; o += k; o += "\":[";
  for (size_t i = 0; i < v.size(); ++i) { if (i) o += ','; o += num(v[i]); }
  o += ']';
}

}  // namespace json
}  // namespace

// ===========================================================================
// Small helpers
// ===========================================================================

std::string to_string(FileStatus s) {
  switch (s) {
    case FileStatus::kInProgress: return "in_progress";
    case FileStatus::kCompleted:  return "completed";
    case FileStatus::kFailed:     return "failed";
    case FileStatus::kCancelled:  return "cancelled";
  }
  return "unknown";
}

static FileStatus status_from(const std::string& s) {
  if (s == "completed") return FileStatus::kCompleted;
  if (s == "failed")    return FileStatus::kFailed;
  if (s == "cancelled") return FileStatus::kCancelled;
  return FileStatus::kInProgress;
}

static int64_t now_seconds() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

static std::string gen_id(const char* prefix) {
  static thread_local std::mt19937_64 rng{std::random_device{}()};
  static const char* kHex = "0123456789abcdef";
  std::string s = prefix;
  uint64_t a = rng(), b = rng();
  for (int i = 0; i < 16; ++i) { s += kHex[a & 0xF]; a >>= 4; }
  for (int i = 0; i < 8;  ++i) { s += kHex[b & 0xF]; b >>= 4; }
  return s;
}

// ===========================================================================
// LocalEmbedder
// ===========================================================================

static uint64_t fnv1a(const std::string& s) {
  uint64_t h = 1469598103934665603ULL;
  for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
  return h;
}

std::vector<std::vector<float>> LocalEmbedder::embed(
    const std::vector<std::string>& texts) {
  std::vector<std::vector<float>> out;
  out.reserve(texts.size());
  for (const auto& text : texts) {
    std::vector<float> v(dim_, 0.0f);
    std::string tok;
    auto flush = [&] {
      if (tok.empty()) return;
      uint64_t h = fnv1a(tok);
      int idx = (int)(h % (uint64_t)dim_);
      float sign = (h & (1ULL << 63)) ? -1.0f : 1.0f;
      v[idx] += sign;
      tok.clear();
    };
    for (char c : text) {
      if (std::isalnum((unsigned char)c)) {
        tok += (char)std::tolower((unsigned char)c);
      } else {
        flush();
      }
    }
    flush();
    double norm = 0.0;
    for (float x : v) norm += (double)x * x;
    norm = std::sqrt(norm);
    if (norm > 0) for (float& x : v) x = (float)(x / norm);
    out.push_back(std::move(v));
  }
  return out;
}

// ===========================================================================
// Chunking
// ===========================================================================

static std::vector<std::string> chunk_text(const std::string& text,
                                            int size, int overlap) {
  std::vector<std::string> out;
  if (size <= 0) size = 800;
  if (overlap < 0) overlap = 0;
  if (overlap >= size) overlap = size / 4;
  if (text.empty()) return out;
  size_t pos = 0;
  const int step = size - overlap;
  while (pos < text.size()) {
    size_t end = std::min(text.size(), pos + (size_t)size);
    if (end < text.size()) {
      size_t sp = text.rfind(' ', end);
      if (sp != std::string::npos && sp > pos + (size_t)size / 2) end = sp;
    }
    out.push_back(text.substr(pos, end - pos));
    if (end >= text.size()) break;
    pos += (size_t)step;
  }
  return out;
}

// ===========================================================================
// Conversions between storage records and public DTOs
// ===========================================================================
namespace {

VectorStore to_dto(const StoreRec& s, int file_count) {
  VectorStore vs;
  vs.id = s.id;
  vs.name = s.name;
  vs.embedding_model = s.embedding_model;
  vs.dimension = s.dimension;
  vs.created_at = s.created_at;
  vs.metadata = s.metadata;
  vs.file_count = file_count;
  return vs;
}

VectorStoreFile to_dto(const FileRec& f) {
  VectorStoreFile d;
  d.id = f.id;
  d.vector_store_id = f.store_id;
  d.filename = f.filename;
  d.status = status_from(f.status);
  d.created_at = f.created_at;
  d.chunk_count = f.chunk_count;
  d.last_error = f.last_error;
  d.metadata = f.metadata;
  return d;
}

FileBatch to_dto(const BatchRec& b) {
  FileBatch d;
  d.id = b.id;
  d.vector_store_id = b.store_id;
  d.status = status_from(b.status);
  d.created_at = b.created_at;
  d.total = b.total;
  d.completed = b.completed;
  d.failed = b.failed;
  return d;
}

// Newest-first comparator matching the old SQL "ORDER BY created_at DESC, id DESC".
template <class Rec>
bool newer(const Rec* a, const Rec* b) {
  if (a->created_at != b->created_at) return a->created_at > b->created_at;
  return a->id > b->id;
}

}  // namespace

// ===========================================================================
// Client::Impl
// ===========================================================================

struct Client::Impl {
  std::unique_ptr<BinaryStore> store;
  std::shared_ptr<Embedder> embedder;
  std::shared_ptr<RerankClient> reranker;  // optional; null => no rerank in search()
  ClientOptions options;

  // One in-memory vector index per store, built from persisted embeddings.
  std::unordered_map<std::string, std::unique_ptr<VectorIndex>> indexes;

  std::unique_ptr<VectorIndex> make_index() const {
    int dim = embedder->dimension();
    Metric m = to_metric(options.metric);
    if (options.index == IndexType::kHnsw) {
      HnswParams hp;
      hp.M = options.hnsw_M;
      hp.ef_construction = options.hnsw_ef_construction;
      hp.ef_search = options.hnsw_ef_search;
      return std::make_unique<HnswIndex>(dim, m, hp);
    }
    return std::make_unique<BruteForceIndex>(dim, m);
  }

  // Lazily build + load the index for a store from persisted embeddings.
  VectorIndex* index_for(const std::string& store_id) {
    auto it = indexes.find(store_id);
    if (it != indexes.end()) return it->second.get();
    auto idx = make_index();
    const int dim = embedder->dimension();
    for (const ChunkRec* c : store->chunks_of_store(store_id)) {
      const FileRec* f = store->get_file(c->file_id);
      if (!f || f->status != "completed") continue;
      if ((int)c->embedding.size() == dim)
        idx->add(c->id, c->embedding.data());
    }
    VectorIndex* raw = idx.get();
    indexes[store_id] = std::move(idx);
    return raw;
  }

  void drop_index(const std::string& store_id) { indexes.erase(store_id); }

  void ensure_store(const std::string& id) {
    if (!store->get_store(id)) throw NotFound("vector store not found: " + id);
  }

  VectorStore read_store(const std::string& id) {
    const StoreRec* s = store->get_store(id);
    if (!s) throw NotFound("vector store not found: " + id);
    return to_dto(*s, store->count_completed_files(id));
  }

  VectorStoreFile read_file(const std::string& store_id,
                            const std::string& file_id) {
    const FileRec* f = store->get_file(file_id);
    if (!f || f->store_id != store_id)
      throw NotFound("file not found: " + file_id);
    return to_dto(*f);
  }

  // Ingest one file (chunk, embed, index). Never throws for a bad file: it
  // records status=failed with last_error and returns it.
  VectorStoreFile ingest(const std::string& store_id,
                         const AddFileOptions& opts,
                         const std::string& batch_id);
};

// ===========================================================================
// Client
// ===========================================================================

Client::Client(const std::string& db_path, std::shared_ptr<Embedder> embedder,
               const ClientOptions& options)
    : impl_(std::make_unique<Impl>()) {
  impl_->store = std::make_unique<BinaryStore>(db_path);
  impl_->embedder = embedder ? embedder : std::make_shared<LocalEmbedder>(256);
  impl_->options = options;
}

Client::~Client() = default;

void Client::set_reranker(std::shared_ptr<RerankClient> reranker) {
  impl_->reranker = std::move(reranker);
}

bool Client::has_reranker() const { return impl_->reranker != nullptr; }

std::string Client::backend_version() {
  const char* idx = (impl_->options.index == IndexType::kHnsw)
                        ? "hnsw(pgvector-style)" : "brute-force";
  return impl_->store->format_version() + " (append-only binary store) / index: " +
         idx;
}

// ---------------------------------------------------------------------------
// Knowledge-file management: stats, vacuum, backup, export/import
// ---------------------------------------------------------------------------

StoreStats Client::stats() const {
  StoreStats s;
  s.file_backed = impl_->store->file_backed();
  s.path = impl_->store->path();
  s.file_bytes = impl_->store->file_bytes();
  s.store_count = impl_->store->store_count();
  s.file_count = impl_->store->file_count();
  s.chunk_count = impl_->store->chunk_count();
  s.batch_count = impl_->store->batch_count();
  if (s.file_backed) {
    int64_t reclaim = s.file_bytes - impl_->store->compacted_bytes();
    s.reclaimable_bytes = reclaim > 0 ? reclaim : 0;
  }
  return s;
}

void Client::vacuum() { impl_->store->compact(); }

void Client::reset() {
  impl_->indexes.clear();   // drop every cached vector index
  impl_->store->reset();    // empty the store (truncate file to header / clear RAM)
}

void Client::backup(const std::string& dest_path) {
  impl_->store->save_to(dest_path);
}

// The JSONL schema (one object per line):
//   {"type":"store","id":...,"name":...,"embedding_model":...,"dimension":N,
//    "created_at":T,"metadata":{...}}
//   {"type":"file","id":...,"filename":...,"status":...,"created_at":T,
//    "chunk_count":N,"last_error":...,"metadata":{...}}
//   {"type":"chunk","file_id":...,"chunk_index":N,"content":...,
//    "embedding":[...]}
// The header "store" line comes first, then each file followed by its chunks.
std::string Client::export_jsonl(const std::string& store_id) {
  const StoreRec* s = impl_->store->get_store(store_id);
  if (!s) throw NotFound("vector store not found: " + store_id);

  std::string out;
  // store header
  {
    std::string o = "{";
    json::kv_str(o, "type", "store", /*first=*/true);
    json::kv_str(o, "id", s->id);
    json::kv_str(o, "name", s->name);
    json::kv_str(o, "embedding_model", s->embedding_model);
    json::kv_int(o, "dimension", s->dimension);
    json::kv_int(o, "created_at", s->created_at);
    json::kv_map(o, "metadata", s->metadata);
    o += "}\n";
    out += o;
  }
  // group chunks by file for stable, file-then-chunks ordering
  std::unordered_map<std::string, std::vector<const ChunkRec*>> by_file;
  for (const ChunkRec* c : impl_->store->chunks_of_store(store_id))
    by_file[c->file_id].push_back(c);
  for (auto& [_, v] : by_file)
    std::sort(v.begin(), v.end(),
              [](const ChunkRec* a, const ChunkRec* b) {
                return a->chunk_index < b->chunk_index;
              });

  for (const FileRec* f : impl_->store->files_of_store(store_id)) {
    std::string o = "{";
    json::kv_str(o, "type", "file", /*first=*/true);
    json::kv_str(o, "id", f->id);
    json::kv_str(o, "filename", f->filename);
    json::kv_str(o, "status", f->status);
    json::kv_int(o, "created_at", f->created_at);
    json::kv_int(o, "chunk_count", f->chunk_count);
    json::kv_str(o, "last_error", f->last_error);
    json::kv_map(o, "metadata", f->metadata);
    o += "}\n";
    out += o;

    auto it = by_file.find(f->id);
    if (it == by_file.end()) continue;
    for (const ChunkRec* c : it->second) {
      std::string co = "{";
      json::kv_str(co, "type", "chunk", /*first=*/true);
      json::kv_str(co, "file_id", f->id);
      json::kv_int(co, "chunk_index", c->chunk_index);
      json::kv_str(co, "content", c->content);
      json::kv_vec(co, "embedding", c->embedding);
      co += "}\n";
      out += co;
    }
  }
  return out;
}

std::string Client::import_jsonl(const std::string& jsonl,
                                 const std::string& into_store_id) {
  // First pass over the header line to learn the source store, so we can
  // create or validate the destination before importing files/chunks.
  std::istringstream in(jsonl);
  std::string line;

  std::string dest_id = into_store_id;
  int src_dimension = -1;

  // Map from source file id -> freshly created destination file id, so chunks
  // (which reference file_id) land under the right new file.
  std::unordered_map<std::string, std::string> file_id_map;

  while (std::getline(in, line)) {
    if (line.empty()) continue;
    json::Parser hp(line);
    if (!hp.seek_key("type")) continue;
    std::string type = hp.str();
    if (!hp.ok) throw Error("import_jsonl: malformed line (type)");

    if (type == "store") {
      json::Parser p(line);
      std::string name, model, meta_src;
      Metadata metadata;
      int dimension = 0;
      if (p.seek_key("name")) name = p.str();
      if (p.seek_key("embedding_model")) model = p.str();
      { json::Parser pp(line); if (pp.seek_key("dimension")) dimension = (int)pp.integer(); }
      { json::Parser pp(line); if (pp.seek_key("metadata")) metadata = pp.string_map(); }
      src_dimension = dimension;

      if (dest_id.empty()) {
        // Create a new store mirroring the export's identity.
        StoreRec s;
        s.id = gen_id("vs_");
        s.name = name;
        s.embedding_model = model.empty() ? impl_->embedder->model() : model;
        s.dimension = dimension ? dimension : impl_->embedder->dimension();
        s.created_at = now_seconds();
        s.metadata = metadata;
        impl_->store->put_store(s);
        dest_id = s.id;
      } else {
        const StoreRec* d = impl_->store->get_store(dest_id);
        if (!d) throw NotFound("import target store not found: " + dest_id);
        if (dimension && d->dimension && dimension != d->dimension)
          throw Error("import_jsonl: dimension mismatch (export " +
                      std::to_string(dimension) + " vs store " +
                      std::to_string(d->dimension) + ")");
      }
    } else if (type == "file") {
      if (dest_id.empty())
        throw Error("import_jsonl: file line before store header");
      json::Parser p(line);
      FileRec f;
      std::string src_id;
      { json::Parser pp(line); if (pp.seek_key("id")) src_id = pp.str(); }
      f.id = gen_id("file_");
      f.store_id = dest_id;
      { json::Parser pp(line); if (pp.seek_key("filename")) f.filename = pp.str(); }
      { json::Parser pp(line); if (pp.seek_key("status")) f.status = pp.str(); }
      { json::Parser pp(line); if (pp.seek_key("created_at")) f.created_at = pp.integer(); }
      { json::Parser pp(line); if (pp.seek_key("chunk_count")) f.chunk_count = (int)pp.integer(); }
      { json::Parser pp(line); if (pp.seek_key("last_error")) f.last_error = pp.str(); }
      { json::Parser pp(line); if (pp.seek_key("metadata")) f.metadata = pp.string_map(); }
      if (f.created_at == 0) f.created_at = now_seconds();
      impl_->store->put_file(f);
      if (!src_id.empty()) file_id_map[src_id] = f.id;
    } else if (type == "chunk") {
      if (dest_id.empty())
        throw Error("import_jsonl: chunk line before store header");
      std::string src_file_id;
      { json::Parser pp(line); if (pp.seek_key("file_id")) src_file_id = pp.str(); }
      auto it = file_id_map.find(src_file_id);
      if (it == file_id_map.end()) continue;  // orphan chunk: skip
      ChunkRec c;
      c.id = impl_->store->next_chunk_id();
      c.file_id = it->second;
      c.store_id = dest_id;
      { json::Parser pp(line); if (pp.seek_key("chunk_index")) c.chunk_index = (int)pp.integer(); }
      { json::Parser pp(line); if (pp.seek_key("content")) c.content = pp.str(); }
      { json::Parser pp(line); if (pp.seek_key("embedding")) c.embedding = pp.float_array(); }
      impl_->store->put_chunk(c);
    }
    // unknown types are ignored (forward-compat)
  }

  if (dest_id.empty())
    throw Error("import_jsonl: no store header found in input");

  // Drop any cached index for the destination so search() rebuilds it with the
  // imported chunks included.
  impl_->drop_index(dest_id);
  impl_->store->flush();
  return dest_id;
}

VectorStore Client::create_store(const CreateStoreOptions& opts) {
  StoreRec s;
  s.id = gen_id("vs_");
  s.name = opts.name;
  s.embedding_model = impl_->embedder->model();
  s.dimension = impl_->embedder->dimension();
  s.created_at = now_seconds();
  s.metadata = opts.metadata;
  impl_->store->put_store(s);
  impl_->store->flush();
  return to_dto(s, 0);
}

VectorStore Client::retrieve_store(const std::string& store_id) {
  return impl_->read_store(store_id);
}

VectorStore Client::modify_store(const std::string& store_id,
                                 const std::optional<std::string>& name,
                                 const std::optional<Metadata>& metadata) {
  const StoreRec* cur = impl_->store->get_store(store_id);
  if (!cur) throw NotFound("vector store not found: " + store_id);
  StoreRec s = *cur;  // copy
  if (name) s.name = *name;
  if (metadata) s.metadata = *metadata;
  impl_->store->put_store(s);
  impl_->store->flush();
  return impl_->read_store(store_id);
}

std::vector<VectorStore> Client::list_stores(const ListParams& params) {
  int limit = std::clamp(params.limit, 1, 100);
  auto recs = impl_->store->all_stores();
  std::sort(recs.begin(), recs.end(), newer<StoreRec>);
  std::vector<VectorStore> out;
  bool after_seen = params.after.empty();
  for (const StoreRec* s : recs) {
    if (!after_seen) { if (s->id == params.after) after_seen = true; continue; }
    out.push_back(to_dto(*s, impl_->store->count_completed_files(s->id)));
    if ((int)out.size() >= limit) break;
  }
  return out;
}

void Client::delete_store(const std::string& store_id) {
  impl_->ensure_store(store_id);
  impl_->drop_index(store_id);
  impl_->store->delete_store(store_id);
  impl_->store->flush();
}

// --- internal ingest -------------------------------------------------------
VectorStoreFile Client::Impl::ingest(const std::string& store_id,
                                     const AddFileOptions& opts,
                                     const std::string& batch_id) {
  FileRec f;
  f.id = gen_id("file_");
  f.store_id = store_id;
  f.filename = opts.filename;
  f.status = "in_progress";
  f.created_at = now_seconds();
  f.chunk_count = 0;
  f.metadata = opts.metadata;
  f.batch_id = batch_id;

  try {
    auto chunks = chunk_text(opts.content, opts.chunk_size, opts.chunk_overlap);
    if (!chunks.empty()) {
      auto vectors = embedder->embed(chunks);
      if (vectors.size() != chunks.size())
        throw Error("embedder returned wrong batch size");
      const bool normalize =
          options.metric == DistanceMetric::kCosineNormalized;
      auto idx_it = indexes.find(store_id);
      VectorIndex* idx = (idx_it != indexes.end()) ? idx_it->second.get()
                                                   : nullptr;
      for (size_t i = 0; i < chunks.size(); ++i) {
        if ((int)vectors[i].size() != embedder->dimension())
          throw Error("embedder returned wrong dimension");
        if (normalize) l2_normalize(vectors[i]);
        ChunkRec c;
        c.id = store->next_chunk_id();
        c.file_id = f.id;
        c.store_id = store_id;
        c.chunk_index = (int)i;
        c.content = chunks[i];
        c.embedding = vectors[i];
        store->put_chunk(c);
        if (idx) idx->add(c.id, c.embedding.data());
      }
    }
    f.chunk_count = (int)chunks.size();
    f.status = "completed";
  } catch (const std::exception& e) {
    f.status = "failed";
    f.last_error = e.what();
  }
  store->put_file(f);
  return to_dto(f);
}

VectorStoreFile Client::add_file(const std::string& store_id,
                                 const AddFileOptions& opts) {
  impl_->ensure_store(store_id);
  VectorStoreFile f = impl_->ingest(store_id, opts, "");
  impl_->store->flush();
  // A failed file must not leave half its vectors in the live index.
  if (f.status == FileStatus::kFailed) impl_->drop_index(store_id);
  return f;
}

VectorStoreFile Client::retrieve_file(const std::string& store_id,
                                      const std::string& file_id) {
  return impl_->read_file(store_id, file_id);
}

std::vector<VectorStoreFile> Client::list_files(const std::string& store_id,
                                                const ListParams& params) {
  impl_->ensure_store(store_id);
  int limit = std::clamp(params.limit, 1, 100);
  auto recs = impl_->store->files_of_store(store_id);
  std::sort(recs.begin(), recs.end(), newer<FileRec>);
  std::vector<VectorStoreFile> out;
  bool after_seen = params.after.empty();
  for (const FileRec* f : recs) {
    if (!after_seen) { if (f->id == params.after) after_seen = true; continue; }
    out.push_back(to_dto(*f));
    if ((int)out.size() >= limit) break;
  }
  return out;
}

void Client::delete_file(const std::string& store_id,
                         const std::string& file_id) {
  impl_->read_file(store_id, file_id);  // throws NotFound if absent

  // Collect chunk ids to remove from the live index.
  std::vector<int64_t> chunk_ids;
  for (const ChunkRec* c : impl_->store->chunks_of_store(store_id))
    if (c->file_id == file_id) chunk_ids.push_back(c->id);

  impl_->store->delete_file(file_id);
  impl_->store->flush();

  auto it = impl_->indexes.find(store_id);
  if (it != impl_->indexes.end())
    for (int64_t cid : chunk_ids) it->second->remove(cid);
}

// --- Batches ---------------------------------------------------------------

FileBatch Client::create_file_batch(const std::string& store_id,
                                    const std::vector<AddFileOptions>& files) {
  impl_->ensure_store(store_id);

  BatchRec b;
  b.id = gen_id("batch_");
  b.store_id = store_id;
  b.status = "in_progress";
  b.created_at = now_seconds();
  b.total = (int)files.size();
  b.completed = 0;
  b.failed = 0;
  impl_->store->put_batch(b);

  for (const auto& opts : files) {
    VectorStoreFile f = impl_->ingest(store_id, opts, b.id);
    if (f.status == FileStatus::kCompleted) ++b.completed; else ++b.failed;
  }
  b.status = (b.failed == 0) ? "completed" : "failed";
  impl_->store->put_batch(b);
  impl_->store->flush();
  if (b.failed > 0) impl_->drop_index(store_id);  // keep index consistent
  return to_dto(b);
}

FileBatch Client::retrieve_file_batch(const std::string& store_id,
                                      const std::string& batch_id) {
  const BatchRec* b = impl_->store->get_batch(batch_id);
  if (!b || b->store_id != store_id)
    throw NotFound("file batch not found: " + batch_id);
  return to_dto(*b);
}

std::vector<VectorStoreFile> Client::list_batch_files(
    const std::string& store_id, const std::string& batch_id,
    const ListParams& params) {
  retrieve_file_batch(store_id, batch_id);  // validates existence
  int limit = std::clamp(params.limit, 1, 100);
  auto recs = impl_->store->files_of_batch(batch_id);
  std::sort(recs.begin(), recs.end(), newer<FileRec>);
  std::vector<VectorStoreFile> out;
  for (const FileRec* f : recs) {
    out.push_back(to_dto(*f));
    if ((int)out.size() >= limit) break;
  }
  return out;
}

// --- Search ----------------------------------------------------------------

std::vector<SearchResult> Client::search(const std::string& store_id,
                                         const SearchOptions& opts) {
  impl_->ensure_store(store_id);
  int k = std::clamp(opts.max_results, 1, 1000);

  auto qv = impl_->embedder->embed({opts.query});
  if (qv.empty()) return {};
  if (impl_->options.metric == DistanceMetric::kCosineNormalized)
    l2_normalize(qv[0]);

  VectorIndex* idx = impl_->index_for(store_id);
  Metric metric = to_metric(impl_->options.metric);
  int fetch = std::min(k * 5 + 20, 2000);
  std::vector<Neighbor> neighbors = idx->search(qv[0].data(), fetch);
  if (neighbors.empty()) return {};

  // With a reranker attached, keep a wider candidate set (up to `fetch`) and let
  // the reranker pick the final top-k; without one, stop at k in vector order.
  const bool rerank = impl_->reranker != nullptr;
  const int want = rerank ? (int)neighbors.size() : k;

  std::vector<SearchResult> out;
  out.reserve(want);
  for (const Neighbor& nb : neighbors) {
    const ChunkRec* c = impl_->store->get_chunk(nb.id);
    if (!c) continue;  // chunk deleted; skip
    const FileRec* f = impl_->store->get_file(c->file_id);
    if (!f) continue;
    SearchResult r;
    r.file_id = c->file_id;
    r.chunk_index = c->chunk_index;
    r.content = c->content;
    r.filename = f->filename;
    r.metadata = f->metadata;
    r.score = distance_to_score(metric, nb.distance);

    bool ok = true;
    for (const auto& [key, val] : opts.metadata_filter) {
      auto it = r.metadata.find(key);
      if (it == r.metadata.end() || it->second != val) { ok = false; break; }
    }
    if (!ok) continue;
    if (opts.score_threshold && r.score < *opts.score_threshold) continue;

    out.push_back(std::move(r));
    if ((int)out.size() >= want) break;
  }

  // Optional in-engine rerank: re-order the candidate set by (query, content)
  // relevance and keep the top-k. If the reranker fails, fall back to vector
  // order (a rerank is a refinement, not a gate). This is the ONLY place rerank
  // lives — callers get already-reranked results from search(), nothing above
  // the store re-ranks.
  if (rerank && !out.empty()) {
    try {
      std::vector<std::string> docs;
      docs.reserve(out.size());
      for (const SearchResult& r : out) docs.push_back(r.content);
      std::vector<RerankHit> hits = impl_->reranker->rerank(opts.query, docs, k);
      std::vector<SearchResult> reordered;
      reordered.reserve(std::min<int>(k, (int)hits.size()));
      for (const RerankHit& h : hits) {
        if (h.index < 0 || h.index >= (int)out.size()) continue;
        SearchResult r = out[h.index];
        r.score = h.score;  // expose the rerank score to the caller
        reordered.push_back(std::move(r));
        if ((int)reordered.size() >= k) break;
      }
      if (!reordered.empty()) return reordered;
    } catch (const std::exception&) {
      // keep vector order below
    }
  }

  if ((int)out.size() > k) out.resize(k);
  return out;
}

}  // namespace xaiurag
