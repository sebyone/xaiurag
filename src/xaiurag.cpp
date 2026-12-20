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
