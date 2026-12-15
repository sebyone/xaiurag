// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// vector_index.hpp — standalone vector indexes for xaiurag.
//
// Two index strategies, both pure C++ with no external dependencies and no
// SQL. They operate on in-memory float vectors; persistence of the raw vectors
// and their ids is handled by the storage layer (SQLite amalgamation, used
// privately). The index is rebuilt/loaded from stored vectors.
//
//   BruteForceIndex : exact nearest neighbour by full scan. Default. Exact,
//                     no parameters, great up to ~1e5 vectors.
//   HnswIndex       : approximate nearest neighbour via a Hierarchical
//                     Navigable Small World graph. The algorithm and its
//                     defaults (M=16, ef_construction=64, ef_search=40, the
//                     -log(u)*mL level rule) follow pgvector's HNSW, made
//                     standalone (no PostgreSQL access-method machinery).
//
// Distance metrics mirror pgvector: cosine, L2, inner product.

#ifndef XAIURAG_VECTOR_INDEX_HPP
#define XAIURAG_VECTOR_INDEX_HPP

#include <cstdint>
#include <memory>
#include <vector>

namespace xaiurag {

// How we measure closeness. "score" returned by the store is always a
// similarity where higher = closer, derived from the chosen metric.
//
// kCosine            : full cosine distance, 1 - dot(a,b)/(|a||b|). Safe for
//                      vectors of any magnitude; computes three dot products.
// kCosineNormalized  : assumes BOTH operands are L2-normalized (|a|=|b|=1), so
//                      cosine distance = 1 - dot(a,b). One dot product; ~3x
//                      cheaper. Results are wrong if the vectors are not unit
//                      length, so the caller must guarantee normalization.
enum class Metric { kCosine, kL2, kInnerProduct, kCosineNormalized };

// A candidate returned by an index query.
struct Neighbor {
  int64_t id = 0;     // caller-assigned vector id (e.g. chunk rowid)
  float distance = 0; // metric distance; smaller = closer
};

// Common interface so the store can switch strategies at runtime.
class VectorIndex {
 public:
  virtual ~VectorIndex() = default;

  // Add one vector with its id. data points to `dim` floats (copied).
  virtual void add(int64_t id, const float* data) = 0;

  // Remove a vector by id (no-op if absent). For brute force this is exact;
  // for HNSW the node is tombstoned and skipped in results.
  virtual void remove(int64_t id) = 0;

  // k nearest neighbours of `query` (dim floats), nearest first.
  virtual std::vector<Neighbor> search(const float* query, int k) const = 0;

  virtual int dimension() const = 0;
  virtual size_t size() const = 0;   // live (non-tombstoned) vectors
  virtual Metric metric() const = 0;
};

// True when the AVX2+FMA distance kernels are active on this CPU/build.
bool simd_enabled();

// Distance primitives (public so the store can convert distance->similarity).
float distance(Metric m, const float* a, const float* b, int dim);
// Convert a metric distance to a similarity score in a consistent sense
// (higher = closer). For cosine on normalized vectors this is 1 - d^2/2.
float distance_to_score(Metric m, float dist);

// --- Brute force ---------------------------------------------------------
class BruteForceIndex : public VectorIndex {
 public:
  BruteForceIndex(int dim, Metric metric);
  ~BruteForceIndex() override;
  void add(int64_t id, const float* data) override;
  void remove(int64_t id) override;
  std::vector<Neighbor> search(const float* query, int k) const override;
  int dimension() const override { return dim_; }
  size_t size() const override;
  Metric metric() const override { return metric_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  int dim_;
  Metric metric_;
};

// --- HNSW (pgvector-style, standalone) -----------------------------------
struct HnswParams {
  int M = 16;                  // max neighbours per node per layer (>0 layer)
  int ef_construction = 64;    // candidate list size while building
  int ef_search = 40;          // candidate list size while querying
  unsigned seed = 0x9E3779B9;  // RNG seed for reproducible level assignment
};

class HnswIndex : public VectorIndex {
 public:
  HnswIndex(int dim, Metric metric, HnswParams params = {});
  ~HnswIndex() override;
  void add(int64_t id, const float* data) override;
  void remove(int64_t id) override;
  std::vector<Neighbor> search(const float* query, int k) const override;
  int dimension() const override { return dim_; }
  size_t size() const override;
  Metric metric() const override { return metric_; }

  // Override ef_search per query (0 => use the configured default).
  std::vector<Neighbor> search(const float* query, int k, int ef) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  int dim_;
  Metric metric_;
};

}  // namespace xaiurag

#endif  // XAIURAG_VECTOR_INDEX_HPP
