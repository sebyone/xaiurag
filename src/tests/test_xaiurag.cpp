// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// Minimal self-contained test harness (no external framework).
// Exercises the full synchronous API against an in-memory database.

#include "xaiurag/xaiurag.hpp"
#include "xaiurag/vector_index.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond)                                                      \
  do {                                                                   \
    ++g_checks;                                                          \
    if (!(cond)) {                                                       \
      ++g_failures;                                                      \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    }                                                                    \
  } while (0)

#define CHECK_EQ(a, b)                                                     \
  do {                                                                     \
    ++g_checks;                                                            \
    auto _a = (a); auto _b = (b);                                         \
    if (!(_a == _b)) {                                                    \
      ++g_failures;                                                        \
      std::fprintf(stderr, "FAIL %s:%d: %s == %s\n", __FILE__, __LINE__,   \
                   #a, #b);                                                \
    }                                                                     \
  } while (0)

using namespace xaiurag;

int main() {
  // Use a fresh in-memory DB for a clean run every time.
  Client client(":memory:");
  std::fprintf(stderr, "backend: %s\n", client.backend_version().c_str());

  // --- create / retrieve / modify store ---
  CreateStoreOptions cs;
  cs.name = "docs";
  cs.metadata = {{"team", "research"}};
  VectorStore vs = client.create_store(cs);
  CHECK(vs.id.rfind("vs_", 0) == 0);
  CHECK_EQ(vs.name, std::string("docs"));
  CHECK(vs.dimension > 0);
  CHECK_EQ(vs.metadata["team"], std::string("research"));

  VectorStore got = client.retrieve_store(vs.id);
  CHECK_EQ(got.id, vs.id);

  VectorStore mod = client.modify_store(vs.id, std::string("documents"),
                                        Metadata{{"team", "ml"}});
  CHECK_EQ(mod.name, std::string("documents"));
  CHECK_EQ(mod.metadata["team"], std::string("ml"));

  // retrieve of missing store throws NotFound
  bool threw = false;
  try { client.retrieve_store("vs_missing"); }
  catch (const NotFound&) { threw = true; }
  CHECK(threw);

  // --- add files ---
  AddFileOptions f1;
  f1.filename = "cats.txt";
  f1.content =
      "Cats are small domesticated felines. A cat purrs and hunts mice. "
      "Felines are carnivores that sleep most of the day.";
  f1.metadata = {{"topic", "animals"}};
  VectorStoreFile file1 = client.add_file(vs.id, f1);
  CHECK_EQ(to_string(file1.status), std::string("completed"));
  CHECK(file1.chunk_count >= 1);

  AddFileOptions f2;
  f2.filename = "rockets.txt";
  f2.content =
      "A rocket engine produces thrust by expelling exhaust. Orbital launch "
      "vehicles carry satellites into space. Rocketry is applied physics.";
  f2.metadata = {{"topic", "space"}};
  VectorStoreFile file2 = client.add_file(vs.id, f2);
  CHECK_EQ(to_string(file2.status), std::string("completed"));

  // store now reports 2 completed files
  VectorStore after = client.retrieve_store(vs.id);
  CHECK_EQ(after.file_count, 2);

  // list files
  auto files = client.list_files(vs.id);
  CHECK_EQ((int)files.size(), 2);

  // --- search: query about cats should rank the cats file first ---
  SearchOptions so;
  so.query = "domesticated feline that purrs and hunts mice";
  so.max_results = 5;
  auto hits = client.search(vs.id, so);
  CHECK(!hits.empty());
  CHECK_EQ(hits.front().filename, std::string("cats.txt"));
  CHECK(hits.front().score > 0.0f);

  // --- search with metadata filter: restrict to space topic ---
  SearchOptions so2;
  so2.query = "feline purrs";          // semantically about cats
  so2.metadata_filter = {{"topic", "space"}};
  auto hits2 = client.search(vs.id, so2);
  for (const auto& h : hits2) CHECK_EQ(meta_get(h.metadata, "topic"), std::string("space"));

  // --- delete a file ---
  client.delete_file(vs.id, file1.id);
  threw = false;
  try { client.retrieve_file(vs.id, file1.id); }
  catch (const NotFound&) { threw = true; }
  CHECK(threw);
  CHECK_EQ(client.retrieve_store(vs.id).file_count, 1);

  // --- batch ---
  std::vector<AddFileOptions> batch;
  for (int i = 0; i < 3; ++i) {
    AddFileOptions a;
    a.filename = "doc" + std::to_string(i) + ".txt";
    a.content = "Document number " + std::to_string(i) +
                " about gardening, plants, soil and water.";
    a.metadata = {{"batchno", std::to_string(i)}};
    batch.push_back(a);
  }
  FileBatch fb = client.create_file_batch(vs.id, batch);
  CHECK_EQ(fb.total, 3);
  CHECK_EQ(fb.completed, 3);
  CHECK_EQ(fb.failed, 0);
  CHECK_EQ(to_string(fb.status), std::string("completed"));

  FileBatch fb2 = client.retrieve_file_batch(vs.id, fb.id);
  CHECK_EQ(fb2.id, fb.id);
  auto bfiles = client.list_batch_files(vs.id, fb.id);
  CHECK_EQ((int)bfiles.size(), 3);

  // --- list stores + delete store ---
  auto stores = client.list_stores();
  CHECK(!stores.empty());
  client.delete_store(vs.id);
  threw = false;
  try { client.retrieve_store(vs.id); }
  catch (const NotFound&) { threw = true; }
  CHECK(threw);

  // --- persistence across restarts: index rebuilds from stored vectors ---
  {
    const std::string path = "test_persist.db";
    std::remove(path.c_str());
    std::string vsid;
    {
      Client c1(path);
      VectorStore v = c1.create_store({});
      vsid = v.id;
      AddFileOptions a; a.filename = "p.txt";
      a.content = "persistent felines purr softly in the afternoon sun";
      c1.add_file(v.id, a);
    }  // c1 closed; nothing kept in memory
    {
      Client c2(path);  // fresh client; must rebuild index from blobs
      SearchOptions so; so.query = "cats purring"; so.max_results = 3;
      auto h = c2.search(vsid, so);
      CHECK(!h.empty());
      CHECK_EQ(h.front().filename, std::string("p.txt"));
      c2.delete_store(vsid);
    }
    std::remove(path.c_str());
  }

  // --- HNSW index returns the same top hit as brute force ---
  {
    ClientOptions opt;
    opt.index = IndexType::kHnsw;
    opt.metric = DistanceMetric::kCosine;
    Client ch(":memory:", nullptr, opt);
    VectorStore v = ch.create_store({});
    const char* topics[] = {"coffee espresso crema barista",
                            "rocket orbit thrust satellite",
                            "glacier ice snow mountain",
                            "neural network weights backprop"};
    for (int i = 0; i < 4; ++i) {
      AddFileOptions a; a.filename = std::string("h") + std::to_string(i) + ".txt";
      a.content = topics[i];
      ch.add_file(v.id, a);
    }
    SearchOptions so; so.query = "espresso with crema from a barista"; so.max_results = 2;
    auto h = ch.search(v.id, so);
    CHECK(!h.empty());
    CHECK_EQ(h.front().filename, std::string("h0.txt"));
    ch.delete_store(v.id);
  }

  // --- kCosineNormalized agrees with full cosine on the same data ---
  {
    const char* docs[] = {"espresso coffee crema barista",
                          "rocket orbit thrust satellite",
                          "glacier ice snow mountain",
                          "neural network weights backprop",
                          "cat feline purr whiskers mice"};
    const char* query = "a feline that purrs and hunts mice";

    ClientOptions co_cos;  co_cos.metric = DistanceMetric::kCosine;
    ClientOptions co_norm; co_norm.metric = DistanceMetric::kCosineNormalized;

    auto top_file = [&](const ClientOptions& co) {
      Client c(":memory:", nullptr, co);
      VectorStore v = c.create_store({});
      for (int i = 0; i < 5; ++i) {
        AddFileOptions a; a.filename = std::string("d") + std::to_string(i);
        a.content = docs[i];
        c.add_file(v.id, a);
      }
      SearchOptions so; so.query = query; so.max_results = 1;
      auto h = c.search(v.id, so);
      return h.empty() ? std::string("<none>") : h.front().filename;
    };
    // Both metrics must pick the same top document (the cat one, d4).
    std::string a = top_file(co_cos);
    std::string b = top_file(co_norm);
    CHECK_EQ(a, b);
    CHECK_EQ(b, std::string("d4"));
  }

  // --- SIMD distance kernels match a double-precision scalar reference ---
  {
    std::fprintf(stderr, "simd distance kernel: %s\n",
                 simd_enabled() ? "AVX2+FMA" : "scalar");
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    double max_err = 0.0;
    for (int dim : {8, 16, 100, 256, 257, 1024, 1023}) {
      for (int t = 0; t < 50; ++t) {
        std::vector<float> a(dim), b(dim);
        for (float& x : a) x = uni(rng);
        for (float& x : b) x = uni(rng);
        double dot = 0, na = 0, nb = 0, l2 = 0;
        for (int i = 0; i < dim; ++i) {
          dot += (double)a[i] * b[i];
          na += (double)a[i] * a[i];
          nb += (double)b[i] * b[i];
          double df = (double)a[i] - b[i];
          l2 += df * df;
        }
        double ref_l2 = std::sqrt(l2);
        double ref_ip = -dot;
        double c = dot / (std::sqrt(na) * std::sqrt(nb));
        if (c > 1) c = 1; if (c < -1) c = -1;
        double ref_cos = 1.0 - c;
        max_err = std::max(max_err, std::fabs(
            distance(Metric::kL2, a.data(), b.data(), dim) - ref_l2));
        max_err = std::max(max_err, std::fabs(
            distance(Metric::kInnerProduct, a.data(), b.data(), dim) - ref_ip));
        max_err = std::max(max_err, std::fabs(
            distance(Metric::kCosine, a.data(), b.data(), dim) - ref_cos));
      }
    }
    CHECK(max_err < 1e-3);
  }

  // --- determinism of LocalEmbedder ---
  LocalEmbedder e(64);
  auto a = e.embed({"hello world"});
  auto b = e.embed({"hello world"});
  CHECK_EQ(a[0].size(), (size_t)64);
  bool same = true;
  for (size_t i = 0; i < a[0].size(); ++i) if (a[0][i] != b[0][i]) same = false;
  CHECK(same);

  // --- knowledge-file management: stats, vacuum, backup, export/import ---
  {
    const std::string path = "test_mgmt.db";
    std::remove(path.c_str());
    std::string vsid;
    {
      Client c(path);
      VectorStore v = c.create_store({});
      vsid = v.id;
      AddFileOptions a; a.filename = "cats.txt";
      a.content = "cats purr softly and hunt mice in the night";
      c.add_file(v.id, a);
      AddFileOptions b; b.filename = "rockets.txt";
      b.content = "rockets reach orbit with powerful thrust";
      c.add_file(v.id, b);

      // stats: file-backed, counts reflect what we added.
      StoreStats st = c.stats();
      CHECK(st.file_backed);
      CHECK_EQ(st.store_count, 1);
      CHECK_EQ(st.file_count, 2);
      CHECK(st.chunk_count >= 2);
      CHECK(st.file_bytes > 0);

      // Create garbage to reclaim: add then delete a file, so tombstones exist.
      AddFileOptions junk; junk.filename = "junk.txt"; junk.content = "temporary filler text to be removed";
      VectorStoreFile jf = c.add_file(v.id, junk);
      c.delete_file(v.id, jf.id);
      StoreStats before = c.stats();
      CHECK(before.reclaimable_bytes > 0);     // deletes left reclaimable space
      int64_t sz_before = before.file_bytes;

      // vacuum shrinks the file and clears reclaimable space.
      c.vacuum();
      StoreStats after = c.stats();
      CHECK(after.file_bytes <= sz_before);
      CHECK_EQ(after.reclaimable_bytes, (int64_t)0);
      CHECK_EQ(after.file_count, 2);           // live files survive vacuum

      // export the store to JSONL, then import into a brand-new store.
      std::string dump = c.export_jsonl(v.id);
      CHECK(dump.find("\"type\":\"store\"") != std::string::npos);
      CHECK(dump.find("cats.txt") != std::string::npos);

      std::string new_id = c.import_jsonl(dump);   // no target -> new store
      CHECK(new_id != v.id);
      CHECK(new_id.rfind("vs_", 0) == 0);
      // the imported store is searchable and returns the right top hit.
      // (LocalEmbedder hashes exact tokens, so the query shares words with the
      // target doc to rank it first.)
      SearchOptions so; so.query = "cats purr hunt mice"; so.max_results = 2;
      auto h = c.search(new_id, so);
      CHECK(!h.empty());
      CHECK_EQ(h.front().filename, std::string("cats.txt"));
      // merge-import into the same new store adds files with fresh ids.
      StoreStats pre = c.stats();
      std::string same = c.import_jsonl(dump, new_id);
      CHECK_EQ(same, new_id);
      CHECK(c.stats().file_count > pre.file_count);
    }

    // backup produces a self-contained file that reopens as a Client.
    {
      Client c(path);
      const std::string bpath = "test_mgmt_backup.db";
      std::remove(bpath.c_str());
      c.backup(bpath);
      Client restored(bpath);
      // the first store's data is present and searchable in the backup.
      SearchOptions so; so.query = "rockets to orbit"; so.max_results = 1;
      auto h = restored.search(vsid, so);
      CHECK(!h.empty());
      CHECK_EQ(h.front().filename, std::string("rockets.txt"));
      std::remove(bpath.c_str());
    }
    std::remove(path.c_str());
  }

  // --- export/import works for an in-memory client too ---
  {
    Client src(":memory:");
    VectorStore v = src.create_store({});
    AddFileOptions a; a.filename = "doc.txt"; a.content = "glaciers carve valleys over millennia";
    src.add_file(v.id, a);
    std::string dump = src.export_jsonl(v.id);

    Client dst(":memory:");
    std::string nid = dst.import_jsonl(dump);
    SearchOptions so; so.query = "glaciers carve valleys"; so.max_results = 1;
    auto h = dst.search(nid, so);
    CHECK(!h.empty());
    CHECK_EQ(h.front().filename, std::string("doc.txt"));
  }

  // --- total reset empties everything and truncates the file ---
  {
    const std::string path = "test_reset.db";
    std::remove(path.c_str());
    {
      Client c(path);
      VectorStore v = c.create_store({});
      AddFileOptions a; a.filename = "x.txt"; a.content = "some content to embed and index";
      c.add_file(v.id, a);
      CHECK(c.stats().store_count == 1);
      int64_t before = c.stats().file_bytes;

      c.reset();
      StoreStats st = c.stats();
      CHECK_EQ(st.store_count, 0);
      CHECK_EQ(st.file_count, 0);
      CHECK_EQ(st.chunk_count, (int64_t)0);
      CHECK(st.file_bytes < before);          // truncated to header
      CHECK_EQ(st.reclaimable_bytes, (int64_t)0);
      // the store is gone; the client still works for new data after reset.
      VectorStore v2 = c.create_store({});
      AddFileOptions b; b.filename = "y.txt"; b.content = "fresh content after a reset";
      c.add_file(v2.id, b);
      CHECK_EQ(c.stats().store_count, 1);
    }
    // reset persisted: reopening sees an empty-but-usable file (one store).
    {
      Client c2(path);
      CHECK_EQ(c2.stats().store_count, 1);
    }
    std::remove(path.c_str());

    // reset on an in-memory client clears RAM.
    Client m(":memory:");
    m.create_store({});
    CHECK_EQ(m.stats().store_count, 1);
    m.reset();
    CHECK_EQ(m.stats().store_count, 0);
  }

  std::fprintf(stderr, "\n%d checks, %d failures\n", g_checks, g_failures);
  if (g_failures == 0) std::fprintf(stderr, "ALL TESTS PASSED\n");
  return g_failures == 0 ? 0 : 1;
}
