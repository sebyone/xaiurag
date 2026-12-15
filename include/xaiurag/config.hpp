// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// config.hpp — load xaiurag runtime configuration from an INI file + env.
//
// The INI file (xaiurag.ini) lives next to the component (src/). Resolution:
//   1. explicit path passed to Config::load(path)
//   2. $XAIURAG_CONFIG
//   3. ./xaiurag.ini, ./src/xaiurag.ini, ../src/xaiurag.ini
//   4. built-in defaults (local offline embedder only)
//
// Per-field environment overrides (win over the file):
//   XAIURAG_API_KEY                 -> api_key for every endpoint
//   XAIURAG_EMBED_BASE_URL          -> active embedder base_url
//   XAIURAG_EMBED_MODEL             -> active embedder model
//   XAIURAG_EMBED_DIM               -> active embedder dimension
//   XAIURAG_CHAT_BASE_URL / _MODEL
//   XAIURAG_RERANK_BASE_URL / _MODEL / _PATH
//
// Local models (self-hosted) instead of the remote services:
//   XAIURAG_USE_LOCAL=1  -> switch the active embedder to "<default>-local"
//                          (if that profile exists), and use the [rerank.local]
//                          and [chat.local] sections for reranking and chat.
//                          See extra/server/ for the local deployment.

#ifndef XAIURAG_CONFIG_HPP
#define XAIURAG_CONFIG_HPP

#include <map>
#include <memory>
#include <string>

#include "xaiurag/providers.hpp"
#include "xaiurag/xaiurag.hpp"

namespace xaiurag {

struct EmbedderProfile {
  std::string base_url;   // empty => use the offline LocalEmbedder
  std::string model;
  std::string api_key;
  int dimension = 256;
  int timeout_seconds = 30;
};

struct RerankConfig {
  EndpointConfig endpoint;
  std::string path = "/rerank";
};

class Config {
 public:
  // Load from the resolved path (see header comment). Never throws for a
  // missing file; falls back to defaults. Throws Error only on malformed JSON.
  static Config load(const std::string& explicit_path = "");

  // The embedder profiles, keyed by name, plus which one is the default.
  std::map<std::string, EmbedderProfile> embedders;
  std::string default_embedder = "local";

  EndpointConfig chat;     // chat/completions endpoint
  RerankConfig rerank;     // rerank endpoint
  ClientOptions index;     // vector index strategy + metric (from [index])

  // Which config file was actually used ("" if built-in defaults).
  std::string source_path;

  // --- factories ---

  // Build an Embedder for the named profile (or the default when name is "").
  // A profile with an empty base_url yields a LocalEmbedder(dimension).
  std::shared_ptr<Embedder> make_embedder(const std::string& name = "") const;

  // Convenience: open a Client whose embedder is the named profile and whose
  // vector index comes from the [index] section.
  std::unique_ptr<Client> open_client(const std::string& db_path,
                                      const std::string& embedder_name = "") const;

  std::shared_ptr<ChatClient> make_chat_client() const;
  std::shared_ptr<RerankClient> make_rerank_client() const;
};

}  // namespace xaiurag

#endif  // XAIURAG_CONFIG_HPP
