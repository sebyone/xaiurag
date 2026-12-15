// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// vector_index.cpp — brute-force and HNSW vector indexes (standalone).
//
// The HNSW implementation follows the algorithm of pgvector's HNSW
// (Malkov & Yashunin), including its default parameters and its level
// assignment rule `level = -log(u) * mL` with `mL = 1/log(M)`. It is a
// clean-room C++ port of the *algorithm*, independent of PostgreSQL: there is
// no page/buffer manager, no Datum/Relation machinery, and no SQL — xaiurag
// owns the vectors in memory and persists them via its storage layer.

#include "xaiurag/vector_index.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// AVX2/FMA kernels are only emitted on x86-64 with GCC/Clang. Everywhere else
// (MSVC, ARM, …) the portable scalar path is used.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define XAIURAG_X86_SIMD 1
#include <immintrin.h>
#else
#define XAIURAG_X86_SIMD 0
#endif

namespace xaiurag {

// ===========================================================================
// Distances
//
// Each metric is reduced to two primitives — inner product (dot) and squared
// L2 — computed over a pair of float arrays. We provide a portable scalar
// implementation and, on x86-64, an AVX2+FMA implementation selected once at
// runtime via a function pointer (so the binary stays portable and no global
// -mavx2 is needed).
// ===========================================================================

namespace {

// ---- Scalar primitives (always available) -------------------------------
float dot_scalar(const float* a, const float* b, int n) {
  float s = 0.0f;
  for (int i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}
float l2sq_scalar(const float* a, const float* b, int n) {
  float s = 0.0f;
  for (int i = 0; i < n; ++i) {
    float d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

#if XAIURAG_X86_SIMD
// ---- AVX2 + FMA primitives ----------------------------------------------
// Horizontal sum of an __m256 into a scalar float.
__attribute__((target("avx2,fma")))
static inline float hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);                    // 4 partial sums
  __m128 shuf = _mm_movehdup_ps(lo);
  __m128 sums = _mm_add_ps(lo, shuf);
  shuf = _mm_movehl_ps(shuf, sums);
  sums = _mm_add_ss(sums, shuf);
  return _mm_cvtss_f32(sums);
}

__attribute__((target("avx2,fma")))
float dot_avx2(const float* a, const float* b, int n) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  int i = 0;
  // Two accumulators (16 floats/iter) to hide FMA latency.
  for (; i + 16 <= n; i += 16) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
  }
  for (; i + 8 <= n; i += 8)
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
  float s = hsum256(_mm256_add_ps(acc0, acc1));
  for (; i < n; ++i) s += a[i] * b[i];  // tail
  return s;
}

__attribute__((target("avx2,fma")))
float l2sq_avx2(const float* a, const float* b, int n) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i));
    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
    acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    acc1 = _mm256_fmadd_ps(d1, d1, acc1);
  }
  for (; i + 8 <= n; i += 8) {
    __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    acc0 = _mm256_fmadd_ps(d, d, acc0);
  }
  float s = hsum256(_mm256_add_ps(acc0, acc1));
  for (; i < n; ++i) { float d = a[i] - b[i]; s += d * d; }  // tail
  return s;
}
#endif  // XAIURAG_X86_SIMD

// ---- Runtime dispatch: pick the best kernel once ------------------------
using DotFn = float (*)(const float*, const float*, int);
using L2Fn  = float (*)(const float*, const float*, int);

DotFn resolve_dot() {
#if XAIURAG_X86_SIMD
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
    return &dot_avx2;
#endif
  return &dot_scalar;
}
L2Fn resolve_l2sq() {
#if XAIURAG_X86_SIMD
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
    return &l2sq_avx2;
#endif
  return &l2sq_scalar;
}

// Initialized once at first use; thread-safe via static init.
const DotFn g_dot  = resolve_dot();
const L2Fn  g_l2sq = resolve_l2sq();

inline float dot(const float* a, const float* b, int n)   { return g_dot(a, b, n); }
inline float l2sq(const float* a, const float* b, int n)  { return g_l2sq(a, b, n); }

}  // namespace

// True if the SIMD kernels are active (for diagnostics/tests).
bool simd_enabled() {
#if XAIURAG_X86_SIMD
  return g_dot == &dot_avx2;
#else
  return false;
#endif
}

float distance(Metric m, const float* a, const float* b, int dim) {
  switch (m) {
    case Metric::kL2:
      return std::sqrt(l2sq(a, b, dim));
    case Metric::kInnerProduct:
      // Negative inner product so that "smaller distance = closer".
      return -dot(a, b, dim);
    case Metric::kCosineNormalized:
      // Assumes |a| = |b| = 1, so cosine distance = 1 - dot. One dot product.
      return 1.0f - dot(a, b, dim);
    case Metric::kCosine:
    default: {
      float ab = dot(a, b, dim);
      float na = std::sqrt(dot(a, a, dim));
      float nb = std::sqrt(dot(b, b, dim));
      if (na == 0.0f || nb == 0.0f) return 1.0f;  // maximal cosine distance
      float cos = ab / (na * nb);
      if (cos > 1.0f) cos = 1.0f;
      if (cos < -1.0f) cos = -1.0f;
      return 1.0f - cos;  // cosine distance in [0, 2]
    }
  }
}

float distance_to_score(Metric m, float dist) {
  switch (m) {
    case Metric::kL2:
      // Map [0, inf) -> (0, 1], monotonically decreasing.
      return 1.0f / (1.0f + dist);
    case Metric::kInnerProduct:
      return -dist;  // dist was -dot; score = dot
    case Metric::kCosineNormalized:
    case Metric::kCosine:
    default:
      return 1.0f - dist;  // cosine similarity in [-1, 1]
  }
}

// ===========================================================================
// BruteForceIndex
// ===========================================================================

struct BruteForceIndex::Impl {
  std::vector<float> data;                       // row-major, dim per entry
  std::vector<int64_t> ids;                      // parallel to rows
  std::unordered_map<int64_t, size_t> pos;       // id -> row index
};

BruteForceIndex::BruteForceIndex(int dim, Metric metric)
    : impl_(std::make_unique<Impl>()), dim_(dim), metric_(metric) {}
BruteForceIndex::~BruteForceIndex() = default;

void BruteForceIndex::add(int64_t id, const float* v) {
  auto it = impl_->pos.find(id);
  if (it != impl_->pos.end()) {
    std::memcpy(&impl_->data[it->second * dim_], v, dim_ * sizeof(float));
    return;
  }
  size_t row = impl_->ids.size();
  impl_->ids.push_back(id);
  impl_->data.insert(impl_->data.end(), v, v + dim_);
  impl_->pos[id] = row;
}

void BruteForceIndex::remove(int64_t id) {
  auto it = impl_->pos.find(id);
  if (it == impl_->pos.end()) return;
  size_t row = it->second;
  size_t last = impl_->ids.size() - 1;
  if (row != last) {
    // swap-remove
    impl_->ids[row] = impl_->ids[last];
    std::memcpy(&impl_->data[row * dim_], &impl_->data[last * dim_],
                dim_ * sizeof(float));
    impl_->pos[impl_->ids[row]] = row;
  }
  impl_->ids.pop_back();
  impl_->data.resize(impl_->ids.size() * dim_);
  impl_->pos.erase(it);
}

size_t BruteForceIndex::size() const { return impl_->ids.size(); }

std::vector<Neighbor> BruteForceIndex::search(const float* q, int k) const {
  const size_t n = impl_->ids.size();
  if (k <= 0 || n == 0) return {};
  // Max-heap of size k keyed by distance (largest on top to evict).
  std::priority_queue<std::pair<float, int64_t>> heap;
  for (size_t i = 0; i < n; ++i) {
    float d = distance(metric_, q, &impl_->data[i * dim_], dim_);
    if ((int)heap.size() < k) {
      heap.emplace(d, impl_->ids[i]);
    } else if (d < heap.top().first) {
      heap.pop();
      heap.emplace(d, impl_->ids[i]);
    }
  }
  std::vector<Neighbor> out;
  out.reserve(heap.size());
  while (!heap.empty()) {
    out.push_back({heap.top().second, heap.top().first});
    heap.pop();
  }
  std::reverse(out.begin(), out.end());  // nearest first
  return out;
}

// ===========================================================================
// HnswIndex
// ===========================================================================
//
// Node storage is a flat array; each node keeps its vector and, per layer, a
// list of neighbour node indices. Deletions are tombstones (skipped in search
// and never returned, but kept as graph waypoints).

struct HnswNode {
  int64_t id;
  bool deleted = false;
  std::vector<float> vec;                     // dim floats
  std::vector<std::vector<uint32_t>> links;   // links[layer] = neighbours
};

struct HnswIndex::Impl {
  int dim;
  Metric metric;
  HnswParams p;
  double mL;                                  // 1 / log(M)
  std::vector<HnswNode> nodes;
  std::unordered_map<int64_t, uint32_t> id_to_node;
  int entry = -1;                             // entry point node index
  int max_level = -1;
  mutable std::mt19937 rng;
  size_t live = 0;

  // Epoch-stamped visited set: visited_[n] == cur_epoch_ means "seen this
  // search". Avoids allocating/hashing an unordered_set per search_layer call.
  mutable std::vector<uint32_t> visited_;
  mutable uint32_t cur_epoch_ = 0;

  explicit Impl(int d, Metric m, HnswParams params)
      : dim(d), metric(m), p(params), rng(params.seed) {
    mL = 1.0 / std::log((double)std::max(2, p.M));
  }

  float dist(const float* a, const float* b) const {
    return distance(metric, a, b, dim);
  }

  int random_level() {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double u = uni(rng);
    if (u <= 0.0) u = std::numeric_limits<double>::min();
    // pgvector: level = (int)(-log(uniform) * mL)
    return (int)(-std::log(u) * mL);
  }

  // Greedy descent at a single upper layer: return the closest node found.
  uint32_t greedy(const float* q, uint32_t start, int layer) const {
    uint32_t cur = start;
    float cur_d = dist(q, nodes[cur].vec.data());
    bool improved = true;
    while (improved) {
      improved = false;
      const auto& nbrs = nodes[cur].links[layer];
      for (uint32_t nb : nbrs) {
        float d = dist(q, nodes[nb].vec.data());
        if (d < cur_d) {
          cur_d = d;
          cur = nb;
          improved = true;
        }
      }
    }
    return cur;
  }

  // Layer search returning up to ef closest candidates (node indices + dist).
  // Standard HNSW SEARCH-LAYER with a visited set and two heaps.
  std::vector<std::pair<float, uint32_t>> search_layer(
      const float* q, uint32_t entry_pt, int ef, int layer) const {
    // Start a new visited epoch (O(1); grows the stamp array as nodes are added).
    if (visited_.size() < nodes.size()) visited_.resize(nodes.size(), 0);
    if (++cur_epoch_ == 0) {  // wrapped: clear and restart
      std::fill(visited_.begin(), visited_.end(), 0);
      cur_epoch_ = 1;
    }
    const uint32_t epoch = cur_epoch_;
    auto seen = [&](uint32_t n) { return visited_[n] == epoch; };
    auto mark = [&](uint32_t n) { visited_[n] = epoch; };

    // candidates: min-heap by distance (closest first)
    std::priority_queue<std::pair<float, uint32_t>,
                        std::vector<std::pair<float, uint32_t>>,
                        std::greater<>> cand;
    // result: max-heap by distance (farthest on top to evict)
    std::priority_queue<std::pair<float, uint32_t>> result;

    float d0 = dist(q, nodes[entry_pt].vec.data());
    cand.emplace(d0, entry_pt);
    result.emplace(d0, entry_pt);
    mark(entry_pt);

    while (!cand.empty()) {
      auto [cd, c] = cand.top();
      cand.pop();
      if (!result.empty() && cd > result.top().first) break;
      for (uint32_t nb : nodes[c].links[layer]) {
        if (seen(nb)) continue;
        mark(nb);
        float d = dist(q, nodes[nb].vec.data());
        if ((int)result.size() < ef || d < result.top().first) {
          cand.emplace(d, nb);
          result.emplace(d, nb);
          if ((int)result.size() > ef) result.pop();
        }
      }
    }
    std::vector<std::pair<float, uint32_t>> out;
    out.reserve(result.size());
    while (!result.empty()) { out.push_back(result.top()); result.pop(); }
    std::sort(out.begin(), out.end());  // ascending distance
    return out;
  }

  // Heuristic neighbour selection (pgvector/HNSW): keep the M closest that are
  // closer to the query than to any already-selected neighbour.
  std::vector<uint32_t> select_neighbors(
      std::vector<std::pair<float, uint32_t>> cands, int M) const {
    std::sort(cands.begin(), cands.end());  // nearest first
    std::vector<uint32_t> chosen;
    for (auto& [d, e] : cands) {
      if ((int)chosen.size() >= M) break;
      bool ok = true;
      for (uint32_t s : chosen) {
        float ds = dist(nodes[e].vec.data(), nodes[s].vec.data());
        if (ds < d) { ok = false; break; }  // closer to a chosen than to query
      }
      if (ok) chosen.push_back(e);
    }
    // If the heuristic pruned too hard, top up with nearest remaining.
    if ((int)chosen.size() < M) {
      for (auto& [d, e] : cands) {
        if ((int)chosen.size() >= M) break;
        if (std::find(chosen.begin(), chosen.end(), e) == chosen.end())
          chosen.push_back(e);
      }
    }
    return chosen;
  }

  void connect(uint32_t a, uint32_t b, int layer) {
    nodes[a].links[layer].push_back(b);
    nodes[b].links[layer].push_back(a);
  }

  // Trim node's neighbour list at `layer` to at most maxM using the heuristic.
  void prune(uint32_t node, int layer, int maxM) {
    auto& links = nodes[node].links[layer];
    if ((int)links.size() <= maxM) return;
    std::vector<std::pair<float, uint32_t>> cands;
    cands.reserve(links.size());
    for (uint32_t nb : links)
      cands.emplace_back(dist(nodes[node].vec.data(), nodes[nb].vec.data()), nb);
    links = select_neighbors(cands, maxM);
  }
};

HnswIndex::HnswIndex(int dim, Metric metric, HnswParams params)
    : impl_(std::make_unique<Impl>(dim, metric, params)),
      dim_(dim),
      metric_(metric) {}
HnswIndex::~HnswIndex() = default;

size_t HnswIndex::size() const { return impl_->live; }

void HnswIndex::add(int64_t id, const float* v) {
  Impl& s = *impl_;
  // Update in place if the id already exists.
  auto found = s.id_to_node.find(id);
  if (found != s.id_to_node.end()) {
    uint32_t idx = found->second;
    std::memcpy(s.nodes[idx].vec.data(), v, dim_ * sizeof(float));
    if (s.nodes[idx].deleted) { s.nodes[idx].deleted = false; ++s.live; }
    return;
  }

  int level = s.random_level();
  uint32_t idx = (uint32_t)s.nodes.size();
  HnswNode node;
  node.id = id;
  node.vec.assign(v, v + dim_);
  node.links.resize(level + 1);
  s.nodes.push_back(std::move(node));
  s.id_to_node[id] = idx;
  ++s.live;

  if (s.entry == -1) {
    s.entry = (int)idx;
    s.max_level = level;
    return;
  }

  uint32_t ep = (uint32_t)s.entry;
  int L = s.max_level;

  // Descend from the top layer down to level+1 using greedy search.
  for (int lc = L; lc > level; --lc) ep = s.greedy(v, ep, lc);

  // From min(L, level) down to 0, search and connect. Per the HNSW paper,
  // layer 0 keeps up to M0 = 2*M neighbours, upper layers up to M.
  int maxM0 = s.p.M * 2;
  for (int lc = std::min(L, level); lc >= 0; --lc) {
    int maxM = (lc == 0) ? maxM0 : s.p.M;
    auto cands = s.search_layer(v, ep, s.p.ef_construction, lc);
    auto chosen = s.select_neighbors(cands, maxM);
    for (uint32_t nb : chosen) {
      s.connect(idx, nb, lc);
      s.prune(nb, lc, maxM);  // trim the neighbour's list to its layer cap
    }
    // Continue the descent from the whole candidate set, not a single node:
    // use the nearest found at this layer as the entry for the next one.
    if (!cands.empty()) ep = cands.front().second;
  }

  if (level > s.max_level) {
    s.max_level = level;
    s.entry = (int)idx;
  }
}

void HnswIndex::remove(int64_t id) {
  auto it = impl_->id_to_node.find(id);
  if (it == impl_->id_to_node.end()) return;
  HnswNode& n = impl_->nodes[it->second];
  if (!n.deleted) { n.deleted = true; --impl_->live; }
  // Entry point stays as a waypoint even if tombstoned; search skips deleted.
}

std::vector<Neighbor> HnswIndex::search(const float* q, int k) const {
  return search(q, k, 0);
}

std::vector<Neighbor> HnswIndex::search(const float* q, int k, int ef) const {
  const Impl& s = *impl_;
  if (k <= 0 || s.entry == -1 || s.live == 0) return {};
  if (ef <= 0) ef = s.p.ef_search;
  if (ef < k) ef = k;

  uint32_t ep = (uint32_t)s.entry;
  for (int lc = s.max_level; lc > 0; --lc) ep = s.greedy(q, ep, lc);

  auto cands = s.search_layer(q, ep, ef, 0);  // ascending distance
  std::vector<Neighbor> out;
  out.reserve(k);
  for (auto& [d, idx] : cands) {
    if (s.nodes[idx].deleted) continue;
    out.push_back({s.nodes[idx].id, d});
    if ((int)out.size() >= k) break;
  }
  return out;
}

}  // namespace xaiurag
