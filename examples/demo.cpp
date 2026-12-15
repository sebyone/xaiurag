// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// demo.cpp — end-to-end usage of the synchronous xaiurag C++ API.
#include "xaiurag/xaiurag.hpp"

#include <cstdio>

int main() {
  using namespace xaiurag;

  Client client("xaiurag_demo.db");  // persistent file on disk
  std::printf("backend: %s\n\n", client.backend_version().c_str());

  // 1. Create a vector store.
  CreateStoreOptions cs;
  cs.name = "knowledge-base";
  cs.metadata = {{"env", "demo"}};
  VectorStore vs = client.create_store(cs);
  std::printf("created store %s (dim=%d, model=%s)\n",
              vs.id.c_str(), vs.dimension, vs.embedding_model.c_str());

  // 2. Add some documents (synchronously chunked + embedded + indexed).
  struct Doc { const char* name; const char* text; const char* topic; };
  Doc docs[] = {
    {"espresso.txt",
     "Espresso is brewed by forcing hot water through finely ground coffee. "
     "A good shot has crema on top. Baristas tune the grind and pressure.",
     "coffee"},
    {"glaciers.txt",
     "Glaciers are large masses of ice that move slowly over land. They form "
     "where snow accumulates and compresses over many years.",
     "geography"},
    {"neural.txt",
     "A neural network learns by adjusting weights through backpropagation. "
     "Deep networks stack many layers to model complex functions.",
     "ml"},
  };
  for (const auto& d : docs) {
    AddFileOptions opts;
    opts.filename = d.name;
    opts.content = d.text;
    opts.metadata = {{"topic", d.topic}};
    VectorStoreFile f = client.add_file(vs.id, opts);
    std::printf("  added %-14s status=%s chunks=%d\n",
                f.filename.c_str(), to_string(f.status).c_str(), f.chunk_count);
  }

  // 3. Semantic search.
  SearchOptions so;
  so.query = "how is coffee made under pressure with crema";
  so.max_results = 3;
  std::printf("\nsearch: \"%s\"\n", so.query.c_str());
  for (const auto& r : client.search(vs.id, so)) {
    std::printf("  [%.3f] %-14s topic=%s | %.60s...\n",
                r.score, r.filename.c_str(), meta_get(r.metadata, "topic").c_str(),
                r.content.c_str());
  }

  // 4. Filtered search.
  SearchOptions so2;
  so2.query = "learning and layers";
  so2.metadata_filter = {{"topic", "ml"}};
  std::printf("\nfiltered search (topic=ml): \"%s\"\n", so2.query.c_str());
  for (const auto& r : client.search(vs.id, so2))
    std::printf("  [%.3f] %s\n", r.score, r.filename.c_str());

  // 5. Clean up.
  client.delete_store(vs.id);
  std::printf("\ndeleted store %s\n", vs.id.c_str());
  return 0;
}
