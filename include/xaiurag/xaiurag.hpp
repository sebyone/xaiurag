// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// xaiurag.hpp — Public synchronous C++ API for xaiurag.
//
// xaiurag is a self-contained embedded vector store — a custom append-only
// binary file-store plus standalone brute-force / HNSW indexes — behind an API
// shaped after OpenAI's Vector Stores resource:
//   https://developers.openai.com/api/reference/go/resources/vector_stores
//
// Everything here is synchronous: each call blocks until the operation
// completes against the underlying binary store. There are no callbacks,
// futures, or background threads in the public surface. There is no SQL layer.
//
// Error handling: methods throw xaiurag::Error (derived from std::runtime_error)
// on failure. IDs returned to the caller are opaque strings ("vs_...", "file_...",
// "batch_..."). All timestamps are Unix seconds (int64).

#ifndef XAIURAG_XAIURAG_HPP
#define XAIURAG_XAIURAG_HPP

#include "xaiurag/store_error.hpp"  // StoreError: the base of Error below

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace xaiurag {

// Declared in providers.hpp. A Client may hold one to re-rank search() results
// in-engine; forward-declared here so callers don't have to include providers.hpp
// unless they build one.
class RerankClient;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

// Core API error. Derives from StoreError (the binary store's own error type),
// so catching Error also catches store-level failures and the Python binding
// maps the whole hierarchy to XaiuragError.
class Error : public StoreError {
 public:
  explicit Error(const std::string& what) : StoreError(what) {}
};

// Thrown when a requested object id does not exist.
class NotFound : public Error {
 public:
  explicit NotFound(const std::string& what) : Error(what) {}
};

// ---------------------------------------------------------------------------
// Embeddings
// ---------------------------------------------------------------------------

// An Embedder turns text into a fixed-dimension float vector. Implement this
// to plug in a real provider (e.g. an HTTP embeddings API). The default
// LocalEmbedder is deterministic and offline, suitable for tests.
class Embedder {
 public:
  virtual ~Embedder() = default;
  // Dimension of every vector this embedder produces. Must be > 0 and stable.
  virtual int dimension() const = 0;
  // Embed a batch of texts. Returned outer vector has texts.size() entries,
  // each of length dimension(). Must be deterministic for a given input unless
  // the implementation documents otherwise.
  virtual std::vector<std::vector<float>> embed(
      const std::vector<std::string>& texts) = 0;
  // Human-readable model identifier, stored on each vector store.
  virtual std::string model() const = 0;
};

// Deterministic, dependency-free embedder for tests and offline use.
// Uses feature hashing over whitespace tokens into a fixed-dim vector, then
// L2-normalizes. Same text -> same vector, always.
class LocalEmbedder : public Embedder {
 public:
  explicit LocalEmbedder(int dim = 256) : dim_(dim) {}
  int dimension() const override { return dim_; }
  std::vector<std::vector<float>> embed(
      const std::vector<std::string>& texts) override;
  std::string model() const override { return "xaiurag-local-hash-v1"; }

 private:
  int dim_;
};

// ---------------------------------------------------------------------------
// Data transfer objects (mirror the OpenAI Vector Stores shapes)
// ---------------------------------------------------------------------------

using Metadata = std::map<std::string, std::string>;

// Convenience: read a metadata value from a const map, "" if absent.
inline std::string meta_get(const Metadata& m, const std::string& key) {
  auto it = m.find(key);
  return it == m.end() ? std::string() : it->second;
}

enum class FileStatus { kInProgress, kCompleted, kFailed, kCancelled };

std::string to_string(FileStatus s);

struct VectorStore {
  std::string id;            // "vs_..."
  std::string name;
  std::string embedding_model;
  int dimension = 0;
  int64_t created_at = 0;
  int file_count = 0;        // files with status == completed
  Metadata metadata;
};

struct VectorStoreFile {
  std::string id;            // "file_..."
  std::string vector_store_id;
  std::string filename;
  FileStatus status = FileStatus::kInProgress;
  int64_t created_at = 0;
  int chunk_count = 0;       // number of embedded chunks
  std::string last_error;    // empty unless status == failed
  Metadata metadata;
};

struct FileBatch {
  std::string id;            // "batch_..."
  std::string vector_store_id;
  FileStatus status = FileStatus::kInProgress;
  int64_t created_at = 0;
  int total = 0;
  int completed = 0;
  int failed = 0;
};

// Storage statistics for the knowledge file behind a Client. Use these to
// decide WHEN maintenance is worth it: vacuum() when reclaimable_bytes is a
// large fraction of file_bytes (deletes/overwrites have accumulated), back up
// or export before risky changes. All counts are of live (non-tombstoned)
// records currently in memory.
struct StoreStats {
  bool file_backed = false;   // false for a ":memory:" client (no file on disk)
  std::string path;           // the knowledge file path ("" when in-memory)
  int64_t file_bytes = 0;     // current on-disk size of the knowledge file
  int store_count = 0;        // live vector stores
  int file_count = 0;         // live files across all stores
  int64_t chunk_count = 0;    // live embedded chunks across all stores
  int batch_count = 0;        // live file batches
  // Bytes a vacuum() would drop: the append-only file minus the size a freshly
  // compacted file would occupy. 0 when in-memory or already compact.
  int64_t reclaimable_bytes = 0;
};

// A single search hit.
struct SearchResult {
  std::string file_id;
  std::string filename;
  int chunk_index = 0;
  std::string content;   // the matched chunk text
  float score = 0.0f;    // cosine similarity in [-1, 1]; higher is closer
  Metadata metadata;     // file metadata
};

// ---------------------------------------------------------------------------
// Request option structs
// ---------------------------------------------------------------------------

struct CreateStoreOptions {
  std::string name;
  Metadata metadata;
};

struct AddFileOptions {
  std::string filename;      // display name
  std::string content;       // UTF-8 text to ingest and embed
  Metadata metadata;
  int chunk_size = 800;      // characters per chunk (approximate)
  int chunk_overlap = 100;   // overlap between consecutive chunks
};

struct SearchOptions {
  std::string query;
  int max_results = 10;
  // Only return hits whose file metadata contains every key/value pair here.
  Metadata metadata_filter;
  // Minimum cosine similarity to include a hit. Default includes all.
  std::optional<float> score_threshold;
};

struct ListParams {
  int limit = 20;            // 1..100
  std::string after;         // pagination cursor (an id); return items after it
};

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

// Vector search strategy for a Client. The raw vectors are always persisted;
// this only selects the in-memory index used to answer search().
//   kBruteForce : exact full scan (default). No parameters, exact results.
//   kHnsw       : approximate HNSW graph (pgvector-style). Faster at scale.
enum class IndexType { kBruteForce, kHnsw };

// Distance metric for vector similarity (mirrors pgvector).
//   kCosine           : full cosine, safe for any vector magnitude.
//   kL2               : Euclidean distance.
//   kInnerProduct     : dot product.
//   kCosineNormalized : cosine assuming unit-length vectors (1 - dot), ~3x
//                       cheaper. The store L2-normalizes vectors on ingest and
//                       queries when this metric is selected, so it is always
//                       correct even with a custom embedder.
enum class DistanceMetric { kCosine, kL2, kInnerProduct, kCosineNormalized };

struct ClientOptions {
  IndexType index = IndexType::kBruteForce;
  DistanceMetric metric = DistanceMetric::kCosine;
  // HNSW tuning (ignored for brute force).
  int hnsw_M = 16;
  int hnsw_ef_construction = 64;
  int hnsw_ef_search = 40;
};

// The main synchronous entry point. One Client owns one storage file
// (or ":memory:"). Persistence and retrieval happen ONLY through this API;
// the underlying append-only binary store is an internal implementation detail
// and is never exposed as an SQL interface. It is NOT thread-safe; use one
// Client per thread or serialize access externally.
class Client {
 public:
  // Open (creating if needed) the store at db_path using the given embedder.
  // If embedder is null, a LocalEmbedder(256) is used. The embedder is shared
  // and must outlive the Client when provided by the caller; when null, the
  // Client owns an internal one.
  explicit Client(const std::string& db_path,
                  std::shared_ptr<Embedder> embedder = nullptr,
                  const ClientOptions& options = {});
  ~Client();

  Client(const Client&) = delete;
  Client& operator=(const Client&) = delete;

  // --- Vector stores (CRUD) ---
  VectorStore create_store(const CreateStoreOptions& opts);
  VectorStore retrieve_store(const std::string& store_id);
  VectorStore modify_store(const std::string& store_id,
                           const std::optional<std::string>& name,
                           const std::optional<Metadata>& metadata);
  std::vector<VectorStore> list_stores(const ListParams& params = {});
  void delete_store(const std::string& store_id);  // cascades to files/chunks

  // --- Files ---
  // Synchronously chunk, embed, and index the content. Returns when done
  // (status completed) or throws on failure.
  VectorStoreFile add_file(const std::string& store_id,
                           const AddFileOptions& opts);
  VectorStoreFile retrieve_file(const std::string& store_id,
                                const std::string& file_id);
  std::vector<VectorStoreFile> list_files(const std::string& store_id,
                                          const ListParams& params = {});
  void delete_file(const std::string& store_id, const std::string& file_id);

  // --- File batches ---
  // Adds every file; the returned batch reflects completed/failed counts.
  FileBatch create_file_batch(const std::string& store_id,
                              const std::vector<AddFileOptions>& files);
  FileBatch retrieve_file_batch(const std::string& store_id,
                                const std::string& batch_id);
  std::vector<VectorStoreFile> list_batch_files(const std::string& store_id,
                                                const std::string& batch_id,
                                                const ListParams& params = {});

  // --- Reranking (optional) ---
  // Attach a reranker so search() re-orders its vector hits in-engine, the same
  // way an external cross-encoder would. The reranker is OFF by default: with
  // none set, search() returns pure vector order (unchanged behaviour). Pass
  // nullptr to detach. The reranker is shared and must outlive the Client while
  // set. Config::make_rerank_client() builds one from the [rerank] profile.
  void set_reranker(std::shared_ptr<RerankClient> reranker);

  // Whether a reranker is currently attached (search() will re-order).
  bool has_reranker() const;

  // --- Search ---
  // When a reranker is attached, search() fetches a wider candidate set, asks the
  // reranker to re-order it by (query, content) relevance, and returns the top
  // max_results in that order (score becomes the rerank score). Without one, it
  // returns vector-similarity order. Metadata filter and score_threshold apply to
  // the vector stage in both cases.
  std::vector<SearchResult> search(const std::string& store_id,
                                   const SearchOptions& opts);

  // Returns the backend / index version string for diagnostics.
  std::string backend_version();

  // --- Knowledge-file management ------------------------------------------
  // Tools for maintaining the single append-only knowledge file this Client
  // owns. None of them reach for SQL; they operate on the binary store.

  // Report storage statistics (sizes, live record counts, reclaimable space).
  // Cheap: reads in-memory indexes plus one stat() of the file.
  StoreStats stats() const;

  // Compact the knowledge file in place: rewrite it dropping tombstoned and
  // overwritten records, so it occupies only what live data needs. Safe to
  // call any time; a no-op for a ":memory:" client. This is the "vacuum".
  void vacuum();

  // Empty EVERYTHING: delete all stores, files, chunks and batches, drop every
  // in-memory index, and truncate the knowledge file to its header. This is a
  // total reset — irreversible. Back up or export first if the data matters.
  // Use this to start from a clean file; use vacuum() to reclaim space while
  // keeping data, or delete_store() to drop a single store.
  void reset();

  // Write a compacted, native-format snapshot of the whole knowledge file to
  // dest_path (a self-contained backup that reopens as a Client). Works for a
  // ":memory:" client too (serializes RAM state). Overwrites dest_path.
  void backup(const std::string& dest_path);

  // Export one store — its metadata, files, chunks and embeddings — as JSON
  // Lines (one record per line: a header line, then file and chunk lines).
  // Portable and human-readable, suitable for moving knowledge between
  // machines or xaiurag versions. Throws NotFound if store_id is unknown.
  std::string export_jsonl(const std::string& store_id);

  // Import a JSONL export produced by export_jsonl(). Records are added with
  // freshly generated IDs (no collisions): when into_store_id is empty a new
  // store is created from the export's header and its id returned; otherwise
  // the files/chunks are merged into that existing store and its id returned.
  // The destination store's embedding dimension must match the export's.
  std::string import_jsonl(const std::string& jsonl,
                           const std::string& into_store_id = "");

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xaiurag

#endif  // XAIURAG_XAIURAG_HPP
