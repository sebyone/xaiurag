// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// demochat.cpp — a Retrieval-Augmented chat loop over xaiurag, wiring the
// three network services configured in src/xaiurag.ini:
//
//   embeddings : Infinity   @ 192.168.2.232:8002  (OpenAI /embeddings)
//   reranker   : Infinity   @ 192.168.2.232:8003  (/rerank)
//   chat model : vLLM       @ 192.168.2.232:8000  (OpenAI /v1/chat/completions)
//
// Pipeline per question:
//   1. embed the question (via the store's OpenAIEmbedder) and KNN-search
//      the vector store for candidate chunks,
//   2. rerank those candidates with the reranker service,
//   3. build a context block from the top reranked chunks,
//   4. ask the chat model to answer using only that context.
//
// Usage:
//   ./demochat                 # ingest a tiny demo corpus, then interactive Q&A
//   ./demochat "your question" # single-shot question, then exit
//
// Override endpoints without recompiling via config/xaiurag.json or env vars
// (XAIURAG_EMBED_BASE_URL, XAIURAG_CHAT_BASE_URL, XAIURAG_RERANK_BASE_URL, ...).

#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "xaiurag/config.hpp"
#include "xaiurag/providers.hpp"
#include "xaiurag/xaiurag.hpp"

using namespace xaiurag;

namespace {

struct Doc { const char* name; const char* text; const char* topic; };

// A small built-in corpus so the demo works out of the box.
const Doc kCorpus[] = {
    {"wsl.txt",
     "WSL2 runs a real Linux kernel in a lightweight VM on Windows. You access "
     "Windows drives under /mnt, e.g. /mnt/e. It is ideal for building Linux "
     "native C++ and Python projects from a Windows host.",
     "tooling"},
    {"storage.txt",
     "xaiurag persists data in its own custom append-only binary file-store, "
     "written from scratch with no SQL and no SQLite. Stores, files, chunks and "
     "batches are length-prefixed records; each chunk's embedding is a raw "
     "float32 vector. On open the file is scanned once to rebuild in-RAM "
     "indexes, so state survives restarts.",
     "storage"},
    {"indexing.txt",
     "For similarity search xaiurag builds its own in-memory vector index from "
     "the stored embeddings: an exact brute-force scan by default, or a "
     "pgvector-style HNSW graph for large collections. Metrics are cosine, L2 "
     "and inner product.",
     "indexing"},
    {"xaiurag.txt",
     "xaiurag is a synchronous embedded vector store that exposes an API shaped "
     "after the OpenAI Vector Stores resource: stores, files, file batches and "
     "semantic search, in both C++ and Python. Data goes in and out only "
     "through this API.",
     "product"},
    {"infinity.txt",
     "Infinity is an inference server that exposes OpenAI-compatible endpoints "
     "for text embeddings and for reranking. xaiurag uses it to embed "
     "documents and to rerank retrieved chunks before answering.",
     "serving"},
};

void ingest_corpus(Client& client, const std::string& store_id) {
  std::vector<AddFileOptions> batch;
  for (const auto& d : kCorpus) {
    AddFileOptions o;
    o.filename = d.name;
    o.content = d.text;
    o.metadata = {{"topic", d.topic}};
    batch.push_back(o);
  }
  FileBatch fb = client.create_file_batch(store_id, batch);
  std::printf("ingested %d/%d files (failed=%d)\n", fb.completed, fb.total,
              fb.failed);
}

// Run one RAG turn and print the answer.
void answer(Client& client, const std::string& store_id, ChatClient* chat,
            RerankClient* reranker, const std::string& question) {
  // 1. Retrieve candidate chunks by vector similarity.
  SearchOptions so;
  so.query = question;
  so.max_results = 8;
  std::vector<SearchResult> hits = client.search(store_id, so);
  if (hits.empty()) {
    std::printf("No matching context found.\n");
    return;
  }

  // 2. Rerank (if a reranker is configured and reachable).
  std::vector<SearchResult> ranked = hits;
  if (reranker) {
    std::vector<std::string> docs;
    docs.reserve(hits.size());
    for (const auto& h : hits) docs.push_back(h.content);
    try {
      auto rr = reranker->rerank(question, docs, /*top_n=*/4);
      ranked.clear();
      for (const auto& r : rr)
        if (r.index >= 0 && r.index < (int)hits.size())
          ranked.push_back(hits[r.index]);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "[rerank unavailable: %s — using vector order]\n",
                   e.what());
      if (ranked.size() > 4) ranked.resize(4);
    }
  } else if (ranked.size() > 4) {
    ranked.resize(4);
  }

  // 3. Build the context block.
  std::string context;
  for (size_t i = 0; i < ranked.size(); ++i) {
    context += "[" + std::to_string(i + 1) + "] (" + ranked[i].filename + ") " +
               ranked[i].content + "\n";
  }
  std::printf("\n-- retrieved context --\n%s\n", context.c_str());

  // 4. Ask the chat model, grounded on the context.
  if (!chat) {
    std::printf("(no chat endpoint configured; showing context only)\n");
    return;
  }
  std::vector<ChatMessage> msgs = {
      {"system",
       "You are a helpful assistant. Answer the user's question using ONLY the "
       "provided context. If the context is insufficient, say so. Cite sources "
       "like [1], [2]."},
      {"user", "Context:\n" + context + "\nQuestion: " + question},
  };
  try {
    std::string reply = chat->complete(msgs);
    std::printf("-- answer --\n%s\n", reply.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[chat unavailable: %s]\n", e.what());
  }
}

}  // namespace

int main(int argc, char** argv) {
  Config cfg = Config::load();
  std::printf("config: %s\n",
              cfg.source_path.empty() ? "(built-in defaults)"
                                      : cfg.source_path.c_str());
  std::printf("embedder profile: %s\n", cfg.default_embedder.c_str());
  std::printf("chat endpoint   : %s (model=%s)\n",
              cfg.chat.base_url.c_str(), cfg.chat.model.c_str());
  std::printf("rerank endpoint : %s%s (model=%s)\n\n",
              cfg.rerank.endpoint.base_url.c_str(), cfg.rerank.path.c_str(),
              cfg.rerank.endpoint.model.c_str());

  // Open a fresh store each run (file DB so it persists between runs if reused).
  std::unique_ptr<Client> client;
  try {
    client = cfg.open_client("demochat.db");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "failed to create embedder/client: %s\n", e.what());
    return 1;
  }
  std::printf("backend: %s\n", client->backend_version().c_str());

  CreateStoreOptions cs;
  cs.name = "demochat";
  VectorStore vs = client->create_store(cs);

  // Ingest the demo corpus (will fail loudly if the embedding endpoint is down).
  try {
    ingest_corpus(*client, vs.id);
  } catch (const std::exception& e) {
    std::fprintf(stderr,
                 "\nIngestion failed — is the embeddings service reachable at "
                 "the configured base_url?\n  %s\n",
                 e.what());
    client->delete_store(vs.id);
    return 1;
  }

  // Build chat + rerank clients only if their base_url is set.
  std::shared_ptr<ChatClient> chat =
      cfg.chat.base_url.empty() ? nullptr : cfg.make_chat_client();
  std::shared_ptr<RerankClient> reranker =
      cfg.rerank.endpoint.base_url.empty() ? nullptr : cfg.make_rerank_client();

  if (argc > 1) {
    // Single-shot mode: join remaining args as the question.
    std::string q;
    for (int i = 1; i < argc; ++i) { if (i > 1) q += " "; q += argv[i]; }
    answer(*client, vs.id, chat.get(), reranker.get(), q);
  } else {
    std::printf("\nAsk a question (empty line to quit):\n");
    std::string line;
    while (true) {
      std::printf("\n> ");
      std::fflush(stdout);
      if (!std::getline(std::cin, line) || line.empty()) break;
      answer(*client, vs.id, chat.get(), reranker.get(), line);
    }
  }

  client->delete_store(vs.id);
  return 0;
}
