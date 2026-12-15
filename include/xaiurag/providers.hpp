// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// providers.hpp — network-backed providers for xaiurag.
//
// These talk to OpenAI-compatible HTTP endpoints (vLLM, Infinity, TEI in
// OpenAI mode, etc.). All calls are synchronous and blocking, matching the
// rest of the xaiurag API.
//
//   OpenAIEmbedder  -> POST {base_url}/embeddings        (implements Embedder)
//   ChatClient      -> POST {base_url}/chat/completions
//   RerankClient    -> POST {base_url}{path}             (Infinity /rerank)
//
// On transport or HTTP errors they throw xaiurag::Error.

#ifndef XAIURAG_PROVIDERS_HPP
#define XAIURAG_PROVIDERS_HPP

#include <memory>
#include <string>
#include <vector>

#include "xaiurag/xaiurag.hpp"

namespace xaiurag {

// Common connection settings for an HTTP endpoint.
struct EndpointConfig {
  std::string base_url;         // e.g. "http://192.168.2.232:8001/v1"
  std::string model;            // model name sent in the request body
  std::string api_key;          // optional bearer token ("" => no auth header)
  int timeout_seconds = 30;
};

// ---------------------------------------------------------------------------
// OpenAIEmbedder — an Embedder backed by POST {base_url}/embeddings.
// ---------------------------------------------------------------------------
//
// Request body:  {"model": "...", "input": ["t1", "t2", ...]}
// Response body: {"data": [{"embedding": [...], "index": 0}, ...]}
//
// dimension must be provided up front (it is fixed per store). If the server
// returns a different length, embed() throws.
class OpenAIEmbedder : public Embedder {
 public:
  OpenAIEmbedder(EndpointConfig cfg, int dimension);
  ~OpenAIEmbedder() override;

  int dimension() const override;
  std::vector<std::vector<float>> embed(
      const std::vector<std::string>& texts) override;
  std::string model() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// ChatClient — POST {base_url}/chat/completions (OpenAI schema).
// ---------------------------------------------------------------------------
struct ChatMessage {
  std::string role;     // "system" | "user" | "assistant"
  std::string content;
};

struct ChatParams {
  float temperature = 0.2f;
  int max_tokens = 512;
};

class ChatClient {
 public:
  explicit ChatClient(EndpointConfig cfg);
  ~ChatClient();

  // Returns the assistant message content from choices[0].
  std::string complete(const std::vector<ChatMessage>& messages,
                       const ChatParams& params = {});

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// RerankClient — POST {base_url}{path} (Infinity / Cohere-style rerank).
// ---------------------------------------------------------------------------
//
// Request body:  {"model": "...", "query": "...", "documents": ["d0", ...]}
// Response body: {"results": [{"index": i, "relevance_score": s}, ...]}
struct RerankHit {
  int index = 0;        // index into the input documents
  float score = 0.0f;   // relevance score; higher is better
};

class RerankClient {
 public:
  // cfg.base_url is the server root; `path` is appended (e.g. "/rerank").
  RerankClient(EndpointConfig cfg, std::string path = "/rerank");
  ~RerankClient();

  // Returns hits sorted by descending score. top_n <= 0 means "all".
  std::vector<RerankHit> rerank(const std::string& query,
                                const std::vector<std::string>& documents,
                                int top_n = 0);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xaiurag

#endif  // XAIURAG_PROVIDERS_HPP
