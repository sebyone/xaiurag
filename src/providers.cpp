// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// providers.cpp — libcurl-backed OpenAI-compatible providers.

#include "xaiurag/providers.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>

namespace xaiurag {

// ===========================================================================
// libcurl global init (once per process)
// ===========================================================================
namespace {
std::once_flag g_curl_once;
void ensure_curl_global() {
  std::call_once(g_curl_once, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });
}

// One reusable CURL easy handle per thread. A Client is single-threaded and a
// CURL handle is not thread-safe, so a thread_local handle gives each thread its
// own with no sharing. Keeping the handle alive across requests lets libcurl
// reuse the keep-alive TCP+TLS connection (its internal connection cache) for
// same-host embed/rerank/chat calls — no new handshake per request. The handle
// is reset (options only; connections kept) before each call.
CURL* tls_curl_handle() {
  thread_local std::unique_ptr<CURL, void (*)(CURL*)> h(
      nullptr, [](CURL* c) { if (c) curl_easy_cleanup(c); });
  if (!h) {
    ensure_curl_global();
    h.reset(curl_easy_init());
  }
  return h.get();
}

size_t write_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
  auto* out = static_cast<std::string*>(userdata);
  out->append(ptr, size * nmemb);
  return size * nmemb;
}

// Join base_url and a path, collapsing a double slash at the seam.
std::string url_join(const std::string& base, const std::string& path) {
  if (base.empty()) return path;
  bool base_slash = !base.empty() && base.back() == '/';
  bool path_slash = !path.empty() && path.front() == '/';
  if (base_slash && path_slash) return base + path.substr(1);
  if (!base_slash && !path_slash) return base + "/" + path;
  return base + path;
}

// POST a JSON body and return the response body. Throws Error on failure.
std::string http_post_json(const std::string& url, const std::string& body,
                           const std::string& api_key, int timeout_s) {
  CURL* curl = tls_curl_handle();
  if (!curl) throw Error("curl_easy_init failed");
  // Reset options to defaults (keeps the handle's live connections, DNS and
  // TLS session caches), then set everything fresh for this request.
  curl_easy_reset(curl);

  std::string resp;
  struct curl_slist* headers = nullptr;
  headers = curl_slist_append(headers, "Content-Type: application/json");
  std::string auth;
  if (!api_key.empty()) {
    auth = "Authorization: Bearer " + api_key;
    headers = curl_slist_append(headers, auth.c_str());
  }

  curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl, CURLOPT_POST, 1L);
  curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
  curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, (long)body.size());
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &resp);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, (long)timeout_s);
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, (long)timeout_s);
  curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
  // Generic client name; never leak user/project identity in the UA.
  curl_easy_setopt(curl, CURLOPT_USERAGENT, "xaiurag/0.1");

  CURLcode rc = curl_easy_perform(curl);
  long http_code = 0;
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
  curl_slist_free_all(headers);
  // Keep the handle (and its warm keep-alive connection) for the next call;
  // it is reset at the top of each request and cleaned up at thread exit.

  if (rc != CURLE_OK)
    throw Error(std::string("HTTP request failed: ") + curl_easy_strerror(rc) +
                " (url: " + url + ")");
  if (http_code < 200 || http_code >= 300) {
    std::string snippet = resp.substr(0, 400);
    throw Error("HTTP " + std::to_string(http_code) + " from " + url + ": " +
                snippet);
  }
  return resp;
}

// --- tiny JSON helpers (tolerant, tailored to the shapes we request) -------

std::string json_escape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 2);
  for (char c : in) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n";  break;
      case '\r': out += "\\r";  break;
      case '\t': out += "\\t";  break;
      case '\b': out += "\\b";  break;
      case '\f': out += "\\f";  break;
      default:
        if ((unsigned char)c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

std::string json_array_of_strings(const std::vector<std::string>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) s += ",";
    s += "\"" + json_escape(v[i]) + "\"";
  }
  s += "]";
  return s;
}

// Decode a JSON string starting at s[i]=='"'; advances i past the closing quote.
std::string parse_json_string(const std::string& s, size_t& i) {
  std::string out;
  if (i >= s.size() || s[i] != '"') return out;
  ++i;
  while (i < s.size() && s[i] != '"') {
    char c = s[i];
    if (c == '\\' && i + 1 < s.size()) {
      ++i;
      char e = s[i];
      switch (e) {
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case '"': out += '"';  break;
        case '\\': out += '\\'; break;
        case '/': out += '/';  break;
        case 'u': {
          if (i + 4 < s.size()) {
            int cp = std::strtol(s.substr(i + 1, 4).c_str(), nullptr, 16);
            // Minimal UTF-8 encode of the BMP code point.
            if (cp < 0x80) {
              out += (char)cp;
            } else if (cp < 0x800) {
              out += (char)(0xC0 | (cp >> 6));
              out += (char)(0x80 | (cp & 0x3F));
            } else {
              out += (char)(0xE0 | (cp >> 12));
              out += (char)(0x80 | ((cp >> 6) & 0x3F));
              out += (char)(0x80 | (cp & 0x3F));
            }
            i += 4;
          }
          break;
        }
        default: out += e; break;
      }
    } else {
      out += c;
    }
    ++i;
  }
  if (i < s.size()) ++i;  // closing quote
  return out;
}

// Find the first occurrence of "key" as an object key and return the index of
// the value's first non-space char. Returns npos if not found.
size_t find_value_after_key(const std::string& s, const std::string& key,
                            size_t from = 0) {
  std::string needle = "\"" + key + "\"";
  size_t k = s.find(needle, from);
  if (k == std::string::npos) return std::string::npos;
  size_t c = s.find(':', k + needle.size());
  if (c == std::string::npos) return std::string::npos;
  ++c;
  while (c < s.size() && std::isspace((unsigned char)s[c])) ++c;
  return c;
}

}  // namespace

// ===========================================================================
// OpenAIEmbedder
// ===========================================================================
struct OpenAIEmbedder::Impl {
  EndpointConfig cfg;
  int dim;
};

OpenAIEmbedder::OpenAIEmbedder(EndpointConfig cfg, int dimension)
    : impl_(std::make_unique<Impl>()) {
  if (dimension <= 0) throw Error("OpenAIEmbedder: dimension must be > 0");
  if (cfg.base_url.empty()) throw Error("OpenAIEmbedder: base_url is empty");
  impl_->cfg = std::move(cfg);
  impl_->dim = dimension;
}
OpenAIEmbedder::~OpenAIEmbedder() = default;

int OpenAIEmbedder::dimension() const { return impl_->dim; }
std::string OpenAIEmbedder::model() const { return impl_->cfg.model; }

std::vector<std::vector<float>> OpenAIEmbedder::embed(
    const std::vector<std::string>& texts) {
  std::vector<std::vector<float>> out;
  if (texts.empty()) return out;

  std::string body = "{\"model\":\"" + json_escape(impl_->cfg.model) +
                     "\",\"input\":" + json_array_of_strings(texts) + "}";
  std::string url = url_join(impl_->cfg.base_url, "embeddings");
  std::string resp = http_post_json(url, body, impl_->cfg.api_key,
                                    impl_->cfg.timeout_seconds);

  // Parse every "embedding":[...] array in document order. vLLM returns them
  // in the same order as the input (and includes "index"); we rely on order.
  out.reserve(texts.size());
  size_t pos = 0;
  while (true) {
    size_t v = find_value_after_key(resp, "embedding", pos);
    if (v == std::string::npos) break;
    if (resp[v] != '[') { pos = v; continue; }
    ++v;  // past '['
    std::vector<float> vec;
    vec.reserve(impl_->dim);
    while (v < resp.size() && resp[v] != ']') {
      while (v < resp.size() &&
             (std::isspace((unsigned char)resp[v]) || resp[v] == ','))
        ++v;
      if (v >= resp.size() || resp[v] == ']') break;
      char* end = nullptr;
      float f = std::strtof(resp.c_str() + v, &end);
      if (end == resp.c_str() + v) break;  // no progress; bail
      vec.push_back(f);
      v = end - resp.c_str();
    }
    if (v < resp.size() && resp[v] == ']') ++v;
    pos = v;
    if ((int)vec.size() != impl_->dim) {
      throw Error("embedding dimension mismatch: server returned " +
                  std::to_string(vec.size()) + ", configured " +
                  std::to_string(impl_->dim) +
                  ". Fix the 'dimension' in config for model '" +
                  impl_->cfg.model + "'.");
    }
    out.push_back(std::move(vec));
  }

  if (out.size() != texts.size()) {
    throw Error("embedding count mismatch: requested " +
                std::to_string(texts.size()) + ", parsed " +
                std::to_string(out.size()) + ". Response head: " +
                resp.substr(0, 300));
  }
  return out;
}

// ===========================================================================
// ChatClient
// ===========================================================================
struct ChatClient::Impl {
  EndpointConfig cfg;
};

ChatClient::ChatClient(EndpointConfig cfg) : impl_(std::make_unique<Impl>()) {
  if (cfg.base_url.empty()) throw Error("ChatClient: base_url is empty");
  impl_->cfg = std::move(cfg);
}
ChatClient::~ChatClient() = default;

std::string ChatClient::complete(const std::vector<ChatMessage>& messages,
                                 const ChatParams& params) {
  std::ostringstream body;
  body << "{\"model\":\"" << json_escape(impl_->cfg.model) << "\",";
  body << "\"temperature\":" << params.temperature << ",";
  body << "\"max_tokens\":" << params.max_tokens << ",";
  body << "\"messages\":[";
  for (size_t i = 0; i < messages.size(); ++i) {
    if (i) body << ",";
    body << "{\"role\":\"" << json_escape(messages[i].role)
         << "\",\"content\":\"" << json_escape(messages[i].content) << "\"}";
  }
  body << "]}";

  std::string url = url_join(impl_->cfg.base_url, "chat/completions");
  std::string resp = http_post_json(url, body.str(), impl_->cfg.api_key,
                                    impl_->cfg.timeout_seconds);

  // choices[0].message.content. Reasoning models (e.g. Qwen3) may emit
  // "content": null when the token budget was spent on "reasoning"; in that
  // case fall back to the reasoning text so the caller still gets output.
  size_t m = resp.find("\"message\"");
  size_t from = (m == std::string::npos) ? 0 : m;
  size_t c = find_value_after_key(resp, "content", from);
  if (c != std::string::npos && c < resp.size() && resp[c] == '"')
    return parse_json_string(resp, c);

  // content was null/absent: try the reasoning field.
  size_t r = find_value_after_key(resp, "reasoning", from);
  if (r != std::string::npos && r < resp.size() && resp[r] == '"')
    return parse_json_string(resp, r);

  throw Error("chat: message.content was null/absent (reasoning model may have "
              "run out of max_tokens). Response head: " + resp.substr(0, 300));
}

// ===========================================================================
// RerankClient
// ===========================================================================
struct RerankClient::Impl {
  EndpointConfig cfg;
  std::string path;
};

RerankClient::RerankClient(EndpointConfig cfg, std::string path)
    : impl_(std::make_unique<Impl>()) {
  if (cfg.base_url.empty()) throw Error("RerankClient: base_url is empty");
  impl_->cfg = std::move(cfg);
  impl_->path = std::move(path);
}
RerankClient::~RerankClient() = default;

std::vector<RerankHit> RerankClient::rerank(
    const std::string& query, const std::vector<std::string>& documents,
    int top_n) {
  std::string body = "{\"model\":\"" + json_escape(impl_->cfg.model) +
                     "\",\"query\":\"" + json_escape(query) +
                     "\",\"documents\":" + json_array_of_strings(documents);
  if (top_n > 0) body += ",\"top_n\":" + std::to_string(top_n);
  body += "}";

  std::string url = url_join(impl_->cfg.base_url, impl_->path);
  std::string resp = http_post_json(url, body, impl_->cfg.api_key,
                                    impl_->cfg.timeout_seconds);

  // results[]: {"index": i, "relevance_score": s}. Infinity returns them
  // already sorted by score; we re-sort to be safe.
  std::vector<RerankHit> hits;
  size_t pos = resp.find("\"results\"");
  if (pos == std::string::npos) pos = 0;
  while (true) {
    size_t idxv = find_value_after_key(resp, "index", pos);
    if (idxv == std::string::npos) break;
    RerankHit h;
    h.index = (int)std::strtol(resp.c_str() + idxv, nullptr, 10);
    // score key may be "relevance_score" or "score"
    size_t sv = find_value_after_key(resp, "relevance_score", idxv);
    if (sv == std::string::npos) sv = find_value_after_key(resp, "score", idxv);
    if (sv != std::string::npos) h.score = std::strtof(resp.c_str() + sv, nullptr);
    hits.push_back(h);
    // advance past this record
    size_t next_idx = resp.find("\"index\"", idxv + 1);
    pos = (next_idx == std::string::npos) ? resp.size() : next_idx;
    if (pos >= resp.size()) break;
  }

  std::sort(hits.begin(), hits.end(),
            [](const RerankHit& a, const RerankHit& b) { return a.score > b.score; });
  if (top_n > 0 && (int)hits.size() > top_n) hits.resize(top_n);
  return hits;
}

}  // namespace xaiurag
