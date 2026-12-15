// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// benchmark.cpp — brute-force vs HNSW on a larger synthetic dataset.
//
// Measures, at the VectorIndex level (no network, no SQLite overhead so the
// index itself is what's timed):
//   - build time + throughput (vectors/sec)
//   - query latency (mean / p50 / p95) and QPS
//   - recall@k of HNSW vs the exact brute-force ground truth
//
// Vectors are synthetic: clustered Gaussians (so neighbourhoods are
// meaningful, like real embeddings) then L2-normalised (cosine metric).
//
// Usage:
//   ./benchmark [N] [dim] [queries] [k] [metric] [ef_construction]
// Defaults: N=50000 dim=256 queries=1000 k=10 metric=cosine ef_construction=64
//   metric: cosine | ncosine  (ncosine = assume-normalized, 1 - dot)

#include "xaiurag/vector_index.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <unordered_set>
#include <vector>

using namespace xaiurag;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Build `clusters` random cluster centers of dimension `dim`.
static std::vector<float> make_centers(int clusters, int dim, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::vector<float> centers((size_t)clusters * dim);
  for (float& c : centers) c = gauss(rng);
  return centers;
}

// Generate N clustered, L2-normalised vectors around the given centers.
// Queries and data share the same centers so queries lie on the data manifold
// (as real query embeddings do relative to the indexed corpus).
static std::vector<float> make_dataset(int N, int dim,
                                       const std::vector<float>& centers,
                                       unsigned seed) {
  const int clusters = (int)(centers.size() / dim);
  std::mt19937 rng(seed);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::vector<float> data((size_t)N * dim);
  std::uniform_int_distribution<int> pick(0, clusters - 1);
  for (int i = 0; i < N; ++i) {
    int c = pick(rng);
    float* v = &data[(size_t)i * dim];
    double norm = 0;
    for (int d = 0; d < dim; ++d) {
      v[d] = centers[(size_t)c * dim + d] + 0.35f * gauss(rng);
      norm += (double)v[d] * v[d];
    }
    norm = std::sqrt(norm);
    if (norm > 0) for (int d = 0; d < dim; ++d) v[d] = (float)(v[d] / norm);
  }
  return data;
}

static void fill_index(VectorIndex& idx, const std::vector<float>& data,
                       int N, int dim) {
  for (int i = 0; i < N; ++i) idx.add(i, &data[(size_t)i * dim]);
}

struct QueryStats {
  double mean_ms = 0, p50_ms = 0, p95_ms = 0, qps = 0;
};

static QueryStats time_queries(const VectorIndex& idx,
                               const std::vector<float>& queries, int Q,
                               int dim, int k,
                               std::vector<std::vector<int64_t>>* out_ids) {
  std::vector<double> lat;
  lat.reserve(Q);
  if (out_ids) out_ids->assign(Q, {});
  auto t0 = Clock::now();
  for (int q = 0; q < Q; ++q) {
    auto qt = Clock::now();
    auto res = idx.search(&queries[(size_t)q * dim], k);
    lat.push_back(ms_since(qt));
    if (out_ids) {
      auto& ids = (*out_ids)[q];
      ids.reserve(res.size());
      for (auto& n : res) ids.push_back(n.id);
    }
  }
  double total = ms_since(t0);
  std::sort(lat.begin(), lat.end());
  QueryStats s;
  double sum = 0;
  for (double x : lat) sum += x;
  s.mean_ms = sum / std::max<size_t>(1, lat.size());
  s.p50_ms = lat[lat.size() / 2];
  s.p95_ms = lat[(size_t)(lat.size() * 0.95)];
  s.qps = total > 0 ? (Q * 1000.0 / total) : 0;
  return s;
}

// recall@k: fraction of the true top-k (per query) found by the approx index.
static double recall_at_k(const std::vector<std::vector<int64_t>>& truth,
                          const std::vector<std::vector<int64_t>>& approx,
                          int k) {
  double hit = 0, tot = 0;
  for (size_t q = 0; q < truth.size(); ++q) {
    std::unordered_set<int64_t> t(truth[q].begin(), truth[q].end());
    int take = std::min((int)approx[q].size(), k);
    for (int i = 0; i < take; ++i) if (t.count(approx[q][i])) hit += 1;
    tot += std::min((int)truth[q].size(), k);
  }
  return tot > 0 ? hit / tot : 0;
}

int main(int argc, char** argv) {
  // Line-buffer stdout so progress is visible even when piped to a file.
  std::setvbuf(stdout, nullptr, _IOLBF, 0);

  int N = argc > 1 ? std::atoi(argv[1]) : 50000;
  int dim = argc > 2 ? std::atoi(argv[2]) : 256;
  int Q = argc > 3 ? std::atoi(argv[3]) : 1000;
  int k = argc > 4 ? std::atoi(argv[4]) : 10;
  // Optional 5th arg: metric. "cosine" (default) or "ncosine"/"cosine_normalized"
  // for the assume-normalized path. The synthetic vectors are unit-length, so
  // both give identical results; this shows the cost difference.
  std::string metric_name = argc > 5 ? argv[5] : "cosine";
  Metric metric = Metric::kCosine;
  if (metric_name == "ncosine" || metric_name == "cosine_normalized")
    metric = Metric::kCosineNormalized;
  // Optional 6th arg: HNSW ef_construction (default 64).
  int ef_construction = argc > 6 ? std::atoi(argv[6]) : 64;
  const int clusters = std::max(8, N / 500);

  std::printf("xaiurag index benchmark\n");
  std::printf("  dataset: N=%d  dim=%d  clusters=%d  metric=%s\n", N, dim,
              clusters,
              metric == Metric::kCosineNormalized ? "cosine_normalized"
                                                  : "cosine");
  std::printf("  queries: Q=%d  k=%d\n", Q, k);
  std::printf("  distance kernel: %s\n\n",
              simd_enabled() ? "AVX2+FMA (SIMD)" : "scalar");

  std::printf("generating dataset...\n");
  auto centers = make_centers(clusters, dim, /*seed=*/7);
  auto data = make_dataset(N, dim, centers, /*seed=*/12345);
  auto queries = make_dataset(Q, dim, centers, /*seed=*/999);  // same manifold

  // --- Brute force (also the ground truth for recall) ---
  BruteForceIndex bf(dim, metric);
  auto t0 = Clock::now();
  fill_index(bf, data, N, dim);
  double bf_build = ms_since(t0);
  std::printf("[brute-force] build: %.0f ms  (%.0f vec/s)\n", bf_build,
              N * 1000.0 / bf_build);

  std::vector<std::vector<int64_t>> truth;
  auto bf_q = time_queries(bf, queries, Q, dim, k, &truth);
  std::printf("[brute-force] query: mean=%.3f ms  p50=%.3f  p95=%.3f  "
              "QPS=%.0f\n\n", bf_q.mean_ms, bf_q.p50_ms, bf_q.p95_ms, bf_q.qps);

  // --- HNSW across a few ef_search settings ---
  std::printf("[hnsw] M=16 ef_construction=%d\n", ef_construction);
  HnswParams hp;
  hp.M = 16;
  hp.ef_construction = ef_construction;
  HnswIndex hnsw(dim, metric, hp);
  t0 = Clock::now();
  fill_index(hnsw, data, N, dim);
  double hnsw_build = ms_since(t0);
  std::printf("[hnsw] build: %.0f ms  (%.0f vec/s)\n\n", hnsw_build,
              N * 1000.0 / hnsw_build);

  std::printf("%-10s %-12s %-10s %-10s %-10s %-8s\n", "ef_search", "recall@k",
              "mean_ms", "p95_ms", "QPS", "speedup");
  for (int ef : {10, 20, 40, 80, 160}) {
    if (ef < k) continue;
    std::vector<std::vector<int64_t>> approx(Q);
    std::vector<double> lat;
    lat.reserve(Q);
    auto tall = Clock::now();
    for (int q = 0; q < Q; ++q) {
      auto qt = Clock::now();
      auto res = hnsw.search(&queries[(size_t)q * dim], k, ef);
      lat.push_back(ms_since(qt));
      approx[q].reserve(res.size());
      for (auto& n : res) approx[q].push_back(n.id);
    }
    double total = ms_since(tall);
    std::sort(lat.begin(), lat.end());
    double mean = 0;
    for (double x : lat) mean += x;
    mean /= Q;
    double p95 = lat[(size_t)(Q * 0.95)];
    double qps = Q * 1000.0 / total;
    double recall = recall_at_k(truth, approx, k);
    std::printf("%-10d %-12.4f %-10.4f %-10.4f %-10.0f %-8.1fx\n", ef, recall,
                mean, p95, qps, bf_q.mean_ms / mean);
  }

  std::printf("\nnotes:\n");
  std::printf("  - speedup is HNSW mean latency vs brute-force mean latency.\n");
  std::printf("  - recall@%d is measured against exact brute-force results.\n", k);
  std::printf("  - higher ef_search trades latency for recall.\n");
  return 0;
}
