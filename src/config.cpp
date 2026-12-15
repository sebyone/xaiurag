// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// config.cpp — INI config loader for xaiurag.
//
// Parses xaiurag.ini: [section] headers and key = value lines, with # and ;
// comments. Embedder profiles live in [embeddings.<name>] sections; the active
// default is [embeddings] default = <name>. Other sections: [chat], [rerank],
// [index]. Environment variables override individual fields.

#include "xaiurag/config.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>

namespace xaiurag {
namespace {

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

const char* env_or_null(const char* k) {
  const char* v = std::getenv(k);
  return (v && *v) ? v : nullptr;
}

// True only for an explicitly truthy value (1/true/yes/on). A set-but-falsy
// value (0/false/no/off/empty) is treated as "off", not "present => on".
bool env_flag(const char* k) {
  const char* v = env_or_null(k);
  if (!v) return false;
  std::string s;
  for (const char* p = v; *p; ++p) s += (char)std::tolower((unsigned char)*p);
  return s == "1" || s == "true" || s == "yes" || s == "on";
}

std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace((unsigned char)s[a])) ++a;
  while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
  return s.substr(a, b - a);
}

std::string lower(std::string s) {
  for (char& c : s) c = (char)std::tolower((unsigned char)c);
  return s;
}

// Parsed INI: section -> (key -> value). Keys/sections are case-sensitive
// except we normalize section names to lower for lookups.
using Section = std::map<std::string, std::string>;
using Ini = std::map<std::string, Section>;

Ini parse_ini(const std::string& text) {
  Ini ini;
  std::string section;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    std::string t = trim(line);
    if (t.empty() || t[0] == '#' || t[0] == ';') continue;
    if (t.front() == '[' && t.back() == ']') {
      section = lower(trim(t.substr(1, t.size() - 2)));
      ini[section];  // ensure present even if empty
      continue;
    }
    size_t eq = t.find('=');
    if (eq == std::string::npos) continue;
    std::string key = trim(t.substr(0, eq));
    std::string val = trim(t.substr(eq + 1));
    ini[section][key] = val;
  }
  return ini;
}

const std::string* get(const Ini& ini, const std::string& section,
                       const std::string& key) {
  auto s = ini.find(section);
  if (s == ini.end()) return nullptr;
  auto k = s->second.find(key);
  return k == s->second.end() ? nullptr : &k->second;
}

std::string resolve_path(const std::string& explicit_path) {
  if (!explicit_path.empty()) return explicit_path;
  if (const char* e = env_or_null("XAIURAG_CONFIG")) return e;
  for (const char* p : {"xaiurag.ini", "src/xaiurag.ini", "../src/xaiurag.ini",
                        "config/xaiurag.ini"}) {
    std::ifstream f(p);
    if (f.good()) return p;
  }
  return "";
}

DistanceMetric metric_from(const std::string& s) {
  std::string m = lower(s);
  if (m == "l2" || m == "euclidean") return DistanceMetric::kL2;
  if (m == "ip" || m == "inner" || m == "dot") return DistanceMetric::kInnerProduct;
  if (m == "cosine_normalized" || m == "cosine_norm" || m == "ncosine")
    return DistanceMetric::kCosineNormalized;
  return DistanceMetric::kCosine;
}

}  // namespace

Config Config::load(const std::string& explicit_path) {
  Config cfg;
  // Built-in default: a single offline "local" profile, brute-force cosine.
  cfg.embedders["local"] = EmbedderProfile{};
  cfg.default_embedder = "local";
  cfg.chat.timeout_seconds = 120;
  cfg.rerank.path = "/rerank";
  cfg.index.index = IndexType::kBruteForce;
  cfg.index.metric = DistanceMetric::kCosine;

  std::string path = resolve_path(explicit_path);
  if (!path.empty()) {
    std::string text = read_file(path);
    if (!text.empty()) {
      Ini ini = parse_ini(text);
      cfg.source_path = path;

      // Active embedder name.
      if (const std::string* d = get(ini, "embeddings", "default"))
        cfg.default_embedder = *d;

      // Embedder profiles: every [embeddings.<name>] section.
      cfg.embedders.clear();
      for (const auto& [sec, kv] : ini) {
        const std::string prefix = "embeddings.";
        if (sec.rfind(prefix, 0) != 0) continue;
        std::string name = sec.substr(prefix.size());
        EmbedderProfile ep;
        if (auto* v = get(ini, sec, "base_url")) ep.base_url = *v;
        if (auto* v = get(ini, sec, "model")) ep.model = *v;
        if (auto* v = get(ini, sec, "api_key")) ep.api_key = *v;
        if (auto* v = get(ini, sec, "dimension")) ep.dimension = std::atoi(v->c_str());
        if (auto* v = get(ini, sec, "timeout_seconds")) ep.timeout_seconds = std::atoi(v->c_str());
        cfg.embedders[name] = ep;
      }
      if (cfg.embedders.empty()) cfg.embedders["local"] = EmbedderProfile{};

      // Chat.
      if (auto* v = get(ini, "chat", "base_url")) cfg.chat.base_url = *v;
      if (auto* v = get(ini, "chat", "model")) cfg.chat.model = *v;
      if (auto* v = get(ini, "chat", "api_key")) cfg.chat.api_key = *v;
      if (auto* v = get(ini, "chat", "timeout_seconds")) cfg.chat.timeout_seconds = std::atoi(v->c_str());

      // Rerank (remote).
      if (auto* v = get(ini, "rerank", "base_url")) cfg.rerank.endpoint.base_url = *v;
      if (auto* v = get(ini, "rerank", "model")) cfg.rerank.endpoint.model = *v;
      if (auto* v = get(ini, "rerank", "api_key")) cfg.rerank.endpoint.api_key = *v;
      if (auto* v = get(ini, "rerank", "path")) cfg.rerank.path = *v;
      if (auto* v = get(ini, "rerank", "timeout_seconds")) cfg.rerank.endpoint.timeout_seconds = std::atoi(v->c_str());

      // Optional local models. When XAIURAG_USE_LOCAL is set, prefer the
      // self-hosted profiles over the remote ones (see extra/server/):
      //   embeddings -> "<default>-local" profile if it exists
      //   rerank     -> [rerank.local] section if present
      //   chat       -> [chat.local] section if present
      // Per-field env overrides below still win over this.
      if (env_flag("XAIURAG_USE_LOCAL")) {
        std::string local_name = cfg.default_embedder + "-local";
        if (cfg.embedders.find(local_name) != cfg.embedders.end())
          cfg.default_embedder = local_name;
        if (ini.find("rerank.local") != ini.end()) {
          if (auto* v = get(ini, "rerank.local", "base_url")) cfg.rerank.endpoint.base_url = *v;
          if (auto* v = get(ini, "rerank.local", "model")) cfg.rerank.endpoint.model = *v;
          if (auto* v = get(ini, "rerank.local", "api_key")) cfg.rerank.endpoint.api_key = *v;
          if (auto* v = get(ini, "rerank.local", "path")) cfg.rerank.path = *v;
          if (auto* v = get(ini, "rerank.local", "timeout_seconds")) cfg.rerank.endpoint.timeout_seconds = std::atoi(v->c_str());
        }
        if (ini.find("chat.local") != ini.end()) {
          if (auto* v = get(ini, "chat.local", "base_url")) cfg.chat.base_url = *v;
          if (auto* v = get(ini, "chat.local", "model")) cfg.chat.model = *v;
          if (auto* v = get(ini, "chat.local", "api_key")) cfg.chat.api_key = *v;
          if (auto* v = get(ini, "chat.local", "timeout_seconds")) cfg.chat.timeout_seconds = std::atoi(v->c_str());
        }
      }

      // Index.
      if (auto* v = get(ini, "index", "type"))
        cfg.index.index = (lower(*v) == "hnsw") ? IndexType::kHnsw
                                                : IndexType::kBruteForce;
      if (auto* v = get(ini, "index", "metric")) cfg.index.metric = metric_from(*v);
      if (auto* v = get(ini, "index", "hnsw_m")) cfg.index.hnsw_M = std::atoi(v->c_str());
      if (auto* v = get(ini, "index", "hnsw_ef_construction")) cfg.index.hnsw_ef_construction = std::atoi(v->c_str());
      if (auto* v = get(ini, "index", "hnsw_ef_search")) cfg.index.hnsw_ef_search = std::atoi(v->c_str());
    }
  }

  // --- environment overrides ---
  if (const char* gk = env_or_null("XAIURAG_API_KEY")) {
    for (auto& [_, ep] : cfg.embedders) if (ep.api_key.empty()) ep.api_key = gk;
    if (cfg.chat.api_key.empty()) cfg.chat.api_key = gk;
    if (cfg.rerank.endpoint.api_key.empty()) cfg.rerank.endpoint.api_key = gk;
  }
  // Make sure the active profile exists before overriding it.
  if (cfg.embedders.find(cfg.default_embedder) == cfg.embedders.end())
    cfg.embedders[cfg.default_embedder] = EmbedderProfile{};
  EmbedderProfile& active = cfg.embedders[cfg.default_embedder];
  if (const char* v = env_or_null("XAIURAG_EMBED_BASE_URL")) active.base_url = v;
  if (const char* v = env_or_null("XAIURAG_EMBED_MODEL")) active.model = v;
  if (const char* v = env_or_null("XAIURAG_EMBED_DIM")) active.dimension = std::atoi(v);
  if (const char* v = env_or_null("XAIURAG_CHAT_BASE_URL")) cfg.chat.base_url = v;
  if (const char* v = env_or_null("XAIURAG_CHAT_MODEL")) cfg.chat.model = v;
  if (const char* v = env_or_null("XAIURAG_RERANK_BASE_URL")) cfg.rerank.endpoint.base_url = v;
  if (const char* v = env_or_null("XAIURAG_RERANK_MODEL")) cfg.rerank.endpoint.model = v;
  if (const char* v = env_or_null("XAIURAG_RERANK_PATH")) cfg.rerank.path = v;

  return cfg;
}

std::shared_ptr<Embedder> Config::make_embedder(const std::string& name) const {
  std::string key = name.empty() ? default_embedder : name;
  auto it = embedders.find(key);
  if (it == embedders.end()) throw Error("unknown embedder profile: " + key);
  const EmbedderProfile& p = it->second;
  if (p.base_url.empty()) return std::make_shared<LocalEmbedder>(p.dimension);
  EndpointConfig ec;
  ec.base_url = p.base_url;
  ec.model = p.model;
  ec.api_key = p.api_key;
  ec.timeout_seconds = p.timeout_seconds;
  return std::make_shared<OpenAIEmbedder>(ec, p.dimension);
}

std::unique_ptr<Client> Config::open_client(
    const std::string& db_path, const std::string& embedder_name) const {
  return std::make_unique<Client>(db_path, make_embedder(embedder_name), index);
}

std::shared_ptr<ChatClient> Config::make_chat_client() const {
  return std::make_shared<ChatClient>(chat);
}

std::shared_ptr<RerankClient> Config::make_rerank_client() const {
  return std::make_shared<RerankClient>(rerank.endpoint, rerank.path);
}

}  // namespace xaiurag
