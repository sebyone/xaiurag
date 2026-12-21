// SPDX-License-Identifier: CC0-1.0
// xaiurag — synchronous embedded vector store
// https://github.com/sebyone/xaiurag
//
// Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
//
// This file is dedicated to the public domain (CC0 1.0). The author disclaims
// copyright; the software is provided without any warranty. See the LICENSE
// file at the repository root for the full dedication.

// bindings.cpp — pybind11 wrapper exposing the synchronous xaiurag API to
// Python. The Python variant mirrors the OpenAI Vector Stores surface:
//
//   import xaiurag
//   c = xaiurag.Client("store.db")
//   vs = c.create_store(name="docs")
//   c.add_file(vs.id, filename="a.txt", content="...")
//   for hit in c.search(vs.id, "query"): print(hit.filename, hit.score)
//
// A custom embedder can be supplied by subclassing xaiurag.Embedder in Python.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "xaiurag/config.hpp"
#include "xaiurag/providers.hpp"
#include "xaiurag/xaiurag.hpp"

namespace py = pybind11;
using namespace xaiurag;

// Trampoline so Python subclasses of Embedder work (overriding dimension/
// embed/model). Note: the C++ side calls these synchronously; a Python
// embedder must hold the GIL, which pybind11 reacquires automatically.
class PyEmbedder : public Embedder {
 public:
  using Embedder::Embedder;
  int dimension() const override {
    PYBIND11_OVERRIDE_PURE(int, Embedder, dimension);
  }
  std::vector<std::vector<float>> embed(
      const std::vector<std::string>& texts) override {
    PYBIND11_OVERRIDE_PURE(std::vector<std::vector<float>>, Embedder, embed,
                           texts);
  }
  std::string model() const override {
    PYBIND11_OVERRIDE_PURE(std::string, Embedder, model);
  }
};

PYBIND11_MODULE(_xaiurag, m) {
  m.doc() =
      "xaiurag: synchronous embedded vector store with a custom binary store "
      "and standalone brute-force/HNSW indexes, shaped after the OpenAI Vector "
      "Stores API.";

  // XaiuragError is the base; NotFound is a Python subclass of it. We install
  // one translator that distinguishes NotFound (derived) from Error (base) by
  // trying the most-derived type first via dynamic dispatch.
  static py::exception<Error> exc_base(m, "XaiuragError");
  static py::exception<NotFound> exc_nf(m, "NotFound", exc_base.ptr());
  py::register_exception_translator([](std::exception_ptr p) {
    try {
      if (p) std::rethrow_exception(p);
    } catch (const NotFound& e) {
      py::set_error(exc_nf, e.what());
    } catch (const Error& e) {
      py::set_error(exc_base, e.what());
    } catch (const StoreError& e) {
      // Store-level failures (bad magic, cannot open/save) still surface as
      // XaiuragError, not a bare RuntimeError.
      py::set_error(exc_base, e.what());
    }
  });

  py::enum_<FileStatus>(m, "FileStatus")
      .value("IN_PROGRESS", FileStatus::kInProgress)
      .value("COMPLETED", FileStatus::kCompleted)
      .value("FAILED", FileStatus::kFailed)
      .value("CANCELLED", FileStatus::kCancelled);

  py::enum_<IndexType>(m, "IndexType")
      .value("BRUTE_FORCE", IndexType::kBruteForce)
      .value("HNSW", IndexType::kHnsw);

  py::enum_<DistanceMetric>(m, "DistanceMetric")
      .value("COSINE", DistanceMetric::kCosine)
      .value("L2", DistanceMetric::kL2)
      .value("INNER_PRODUCT", DistanceMetric::kInnerProduct)
      .value("COSINE_NORMALIZED", DistanceMetric::kCosineNormalized);

  py::class_<ClientOptions>(m, "ClientOptions")
      .def(py::init([](IndexType index, DistanceMetric metric, int hnsw_M,
                       int hnsw_ef_construction, int hnsw_ef_search) {
             ClientOptions o;
             o.index = index;
             o.metric = metric;
             o.hnsw_M = hnsw_M;
             o.hnsw_ef_construction = hnsw_ef_construction;
             o.hnsw_ef_search = hnsw_ef_search;
             return o;
           }),
           py::arg("index") = IndexType::kBruteForce,
           py::arg("metric") = DistanceMetric::kCosine, py::arg("hnsw_M") = 16,
           py::arg("hnsw_ef_construction") = 64, py::arg("hnsw_ef_search") = 40)
      .def_readwrite("index", &ClientOptions::index)
      .def_readwrite("metric", &ClientOptions::metric)
      .def_readwrite("hnsw_M", &ClientOptions::hnsw_M)
      .def_readwrite("hnsw_ef_construction", &ClientOptions::hnsw_ef_construction)
      .def_readwrite("hnsw_ef_search", &ClientOptions::hnsw_ef_search);

  // --- Embedder base + LocalEmbedder ---
  py::class_<Embedder, PyEmbedder, std::shared_ptr<Embedder>>(m, "Embedder")
      .def(py::init<>())
      .def("dimension", &Embedder::dimension)
      .def("embed", &Embedder::embed, py::arg("texts"))
      .def("model", &Embedder::model);

  py::class_<LocalEmbedder, Embedder, std::shared_ptr<LocalEmbedder>>(
      m, "LocalEmbedder")
      .def(py::init<int>(), py::arg("dim") = 256)
      .def("dimension", &LocalEmbedder::dimension)
      .def("embed", &LocalEmbedder::embed, py::arg("texts"))
      .def("model", &LocalEmbedder::model);

  // --- DTOs ---
  py::class_<VectorStore>(m, "VectorStore")
      .def_readonly("id", &VectorStore::id)
      .def_readonly("name", &VectorStore::name)
      .def_readonly("embedding_model", &VectorStore::embedding_model)
      .def_readonly("dimension", &VectorStore::dimension)
      .def_readonly("created_at", &VectorStore::created_at)
      .def_readonly("file_count", &VectorStore::file_count)
      .def_readonly("metadata", &VectorStore::metadata)
      .def("__repr__", [](const VectorStore& v) {
        return "<VectorStore id=" + v.id + " name=" + v.name +
               " files=" + std::to_string(v.file_count) + ">";
      });

  py::class_<VectorStoreFile>(m, "VectorStoreFile")
      .def_readonly("id", &VectorStoreFile::id)
      .def_readonly("vector_store_id", &VectorStoreFile::vector_store_id)
      .def_readonly("filename", &VectorStoreFile::filename)
      .def_readonly("status", &VectorStoreFile::status)
      .def_readonly("created_at", &VectorStoreFile::created_at)
      .def_readonly("chunk_count", &VectorStoreFile::chunk_count)
      .def_readonly("last_error", &VectorStoreFile::last_error)
      .def_readonly("metadata", &VectorStoreFile::metadata)
      .def("__repr__", [](const VectorStoreFile& f) {
        return "<VectorStoreFile id=" + f.id + " filename=" + f.filename +
               " status=" + to_string(f.status) + ">";
      });

  py::class_<FileBatch>(m, "FileBatch")
      .def_readonly("id", &FileBatch::id)
      .def_readonly("vector_store_id", &FileBatch::vector_store_id)
      .def_readonly("status", &FileBatch::status)
      .def_readonly("created_at", &FileBatch::created_at)
      .def_readonly("total", &FileBatch::total)
      .def_readonly("completed", &FileBatch::completed)
      .def_readonly("failed", &FileBatch::failed)
      .def("__repr__", [](const FileBatch& b) {
        return "<FileBatch id=" + b.id + " " + std::to_string(b.completed) +
               "/" + std::to_string(b.total) + " done>";
      });

  py::class_<StoreStats>(m, "StoreStats",
      "Storage statistics for a Client's knowledge file. Use to decide when to "
      "vacuum() (reclaimable_bytes large) or back up/export.")
      .def_readonly("file_backed", &StoreStats::file_backed)
      .def_readonly("path", &StoreStats::path)
      .def_readonly("file_bytes", &StoreStats::file_bytes)
      .def_readonly("store_count", &StoreStats::store_count)
      .def_readonly("file_count", &StoreStats::file_count)
      .def_readonly("chunk_count", &StoreStats::chunk_count)
      .def_readonly("batch_count", &StoreStats::batch_count)
      .def_readonly("reclaimable_bytes", &StoreStats::reclaimable_bytes)
      .def("__repr__", [](const StoreStats& s) {
        return "<StoreStats file_bytes=" + std::to_string(s.file_bytes) +
               " stores=" + std::to_string(s.store_count) +
               " files=" + std::to_string(s.file_count) +
               " chunks=" + std::to_string(s.chunk_count) +
               " reclaimable=" + std::to_string(s.reclaimable_bytes) + ">";
      });

  py::class_<SearchResult>(m, "SearchResult")
      .def_readonly("file_id", &SearchResult::file_id)
      .def_readonly("filename", &SearchResult::filename)
      .def_readonly("chunk_index", &SearchResult::chunk_index)
      .def_readonly("content", &SearchResult::content)
      .def_readonly("score", &SearchResult::score)
      .def_readonly("metadata", &SearchResult::metadata)
      .def("__repr__", [](const SearchResult& r) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.3f", r.score);
        return "<SearchResult " + r.filename + " score=" + buf + ">";
      });

  // --- Client ---
  py::class_<Client>(m, "Client")
      .def(py::init<const std::string&, std::shared_ptr<Embedder>,
                    const ClientOptions&>(),
           py::arg("db_path"), py::arg("embedder") = nullptr,
           py::arg("options") = ClientOptions{},
           py::keep_alive<1, 3>(),  // keep embedder alive as long as Client
           "Open (or create) the binary store at db_path. Pass a custom "
           "Embedder or leave None for the built-in LocalEmbedder(256).")
      .def("backend_version", &Client::backend_version)

      // optional in-engine reranker
      .def("set_reranker", &Client::set_reranker, py::arg("reranker"),
           py::keep_alive<1, 2>(),  // keep the reranker alive while attached
           "Attach a RerankClient so search() re-orders hits in-engine (pass "
           "None to detach). Off by default: with none set, search() returns "
           "pure vector order. Config.make_rerank_client() builds one.")
      .def("has_reranker", &Client::has_reranker,
           "Whether a reranker is attached (search() will re-order).")

      // stores
      .def(
          "create_store",
          [](Client& c, const std::string& name, Metadata metadata) {
            CreateStoreOptions o;
            o.name = name;
            o.metadata = std::move(metadata);
            return c.create_store(o);
          },
          py::arg("name") = "", py::arg("metadata") = Metadata{})
      .def("retrieve_store", &Client::retrieve_store, py::arg("store_id"))
      .def(
          "modify_store",
          [](Client& c, const std::string& store_id, py::object name,
             py::object metadata) {
            std::optional<std::string> n;
            std::optional<Metadata> m;
            if (!name.is_none()) n = name.cast<std::string>();
            if (!metadata.is_none()) m = metadata.cast<Metadata>();
            return c.modify_store(store_id, n, m);
          },
          py::arg("store_id"), py::arg("name") = py::none(),
          py::arg("metadata") = py::none())
      .def(
          "list_stores",
          [](Client& c, int limit, const std::string& after) {
            ListParams p;
            p.limit = limit;
            p.after = after;
            return c.list_stores(p);
          },
          py::arg("limit") = 20, py::arg("after") = "")
      .def("delete_store", &Client::delete_store, py::arg("store_id"))

      // files
      .def(
          "add_file",
          [](Client& c, const std::string& store_id,
             const std::string& filename, const std::string& content,
             Metadata metadata, int chunk_size, int chunk_overlap) {
            AddFileOptions o;
            o.filename = filename;
            o.content = content;
            o.metadata = std::move(metadata);
            o.chunk_size = chunk_size;
            o.chunk_overlap = chunk_overlap;
            return c.add_file(store_id, o);
          },
          py::arg("store_id"), py::arg("filename"), py::arg("content"),
          py::arg("metadata") = Metadata{}, py::arg("chunk_size") = 800,
          py::arg("chunk_overlap") = 100)
      .def("retrieve_file", &Client::retrieve_file, py::arg("store_id"),
           py::arg("file_id"))
      .def(
          "list_files",
          [](Client& c, const std::string& store_id, int limit,
             const std::string& after) {
            ListParams p;
            p.limit = limit;
            p.after = after;
            return c.list_files(store_id, p);
          },
          py::arg("store_id"), py::arg("limit") = 20, py::arg("after") = "")
      .def("delete_file", &Client::delete_file, py::arg("store_id"),
           py::arg("file_id"))

      // batches: files is a list of dicts with keys filename, content,
      // metadata (optional), chunk_size (optional), chunk_overlap (optional)
      .def(
          "create_file_batch",
          [](Client& c, const std::string& store_id, py::list files) {
            std::vector<AddFileOptions> opts;
            for (auto item : files) {
              py::dict d = item.cast<py::dict>();
              AddFileOptions o;
              o.filename = d["filename"].cast<std::string>();
              o.content = d["content"].cast<std::string>();
              if (d.contains("metadata"))
                o.metadata = d["metadata"].cast<Metadata>();
              if (d.contains("chunk_size"))
                o.chunk_size = d["chunk_size"].cast<int>();
              if (d.contains("chunk_overlap"))
                o.chunk_overlap = d["chunk_overlap"].cast<int>();
              opts.push_back(std::move(o));
            }
            return c.create_file_batch(store_id, opts);
          },
          py::arg("store_id"), py::arg("files"))
      .def("retrieve_file_batch", &Client::retrieve_file_batch,
           py::arg("store_id"), py::arg("batch_id"))
      .def(
          "list_batch_files",
          [](Client& c, const std::string& store_id,
             const std::string& batch_id, int limit) {
            ListParams p;
            p.limit = limit;
            return c.list_batch_files(store_id, batch_id, p);
          },
          py::arg("store_id"), py::arg("batch_id"), py::arg("limit") = 20)

      // search
      .def(
          "search",
          [](Client& c, const std::string& store_id, const std::string& query,
             int max_results, Metadata metadata_filter,
             py::object score_threshold) {
            SearchOptions o;
            o.query = query;
            o.max_results = max_results;
            o.metadata_filter = std::move(metadata_filter);
            if (!score_threshold.is_none())
              o.score_threshold = score_threshold.cast<float>();
            return c.search(store_id, o);
          },
          py::arg("store_id"), py::arg("query"), py::arg("max_results") = 10,
          py::arg("metadata_filter") = Metadata{},
          py::arg("score_threshold") = py::none())

      // knowledge-file management
      .def("stats", &Client::stats,
           "Storage statistics (sizes, live record counts, reclaimable bytes).")
      .def("vacuum", &Client::vacuum,
           "Compact the knowledge file in place, dropping deleted/overwritten "
           "records. No-op for a ':memory:' client.")
      .def("reset", &Client::reset,
           "Empty EVERYTHING: delete all stores/files/chunks/batches, drop "
           "every in-memory index, and truncate the knowledge file to its "
           "header. Irreversible — back up or export first.")
      .def("backup", &Client::backup, py::arg("dest_path"),
           "Write a compacted native-format snapshot to dest_path (a backup "
           "that reopens as a Client). Overwrites dest_path.")
      .def("export_jsonl", &Client::export_jsonl, py::arg("store_id"),
           "Export one store (metadata, files, chunks, embeddings) as a "
           "portable JSON Lines string.")
      .def("import_jsonl", &Client::import_jsonl, py::arg("jsonl"),
           py::arg("into_store_id") = "",
           "Import a JSONL export, adding records with fresh IDs. With no "
           "into_store_id a new store is created and its id returned; "
           "otherwise records merge into that store. Returns the store id.");

  // --- Network-backed providers -------------------------------------------
  py::class_<EndpointConfig>(m, "EndpointConfig")
      .def(py::init<>())
      .def(py::init([](std::string base_url, std::string model,
                       std::string api_key, int timeout_seconds) {
             EndpointConfig c;
             c.base_url = std::move(base_url);
             c.model = std::move(model);
             c.api_key = std::move(api_key);
             c.timeout_seconds = timeout_seconds;
             return c;
           }),
           py::arg("base_url") = "", py::arg("model") = "",
           py::arg("api_key") = "", py::arg("timeout_seconds") = 30)
      .def_readwrite("base_url", &EndpointConfig::base_url)
      .def_readwrite("model", &EndpointConfig::model)
      .def_readwrite("api_key", &EndpointConfig::api_key)
      .def_readwrite("timeout_seconds", &EndpointConfig::timeout_seconds);

  py::class_<OpenAIEmbedder, Embedder, std::shared_ptr<OpenAIEmbedder>>(
      m, "OpenAIEmbedder",
      "Embedder backed by an OpenAI-compatible POST {base_url}/embeddings "
      "endpoint (e.g. Infinity BAAI/bge-m3 on :8001).")
      .def(py::init<EndpointConfig, int>(), py::arg("config"),
           py::arg("dimension"))
      .def("dimension", &OpenAIEmbedder::dimension)
      .def("embed", &OpenAIEmbedder::embed, py::arg("texts"))
      .def("model", &OpenAIEmbedder::model);

  py::class_<ChatMessage>(m, "ChatMessage")
      .def(py::init([](std::string role, std::string content) {
             ChatMessage m;
             m.role = std::move(role);
             m.content = std::move(content);
             return m;
           }),
           py::arg("role"), py::arg("content"))
      .def_readwrite("role", &ChatMessage::role)
      .def_readwrite("content", &ChatMessage::content);

  py::class_<ChatClient, std::shared_ptr<ChatClient>>(
      m, "ChatClient", "OpenAI /v1/chat/completions client (vLLM).")
      .def(py::init<EndpointConfig>(), py::arg("config"))
      .def(
          "complete",
          [](ChatClient& c, const std::vector<ChatMessage>& messages,
             float temperature, int max_tokens) {
            ChatParams p;
            p.temperature = temperature;
            p.max_tokens = max_tokens;
            return c.complete(messages, p);
          },
          py::arg("messages"), py::arg("temperature") = 0.2f,
          py::arg("max_tokens") = 512);

  py::class_<RerankHit>(m, "RerankHit")
      .def_readonly("index", &RerankHit::index)
      .def_readonly("score", &RerankHit::score)
      .def("__repr__", [](const RerankHit& h) {
        char buf[48];
        std::snprintf(buf, sizeof(buf), "<RerankHit index=%d score=%.4f>",
                      h.index, h.score);
        return std::string(buf);
      });

  py::class_<RerankClient, std::shared_ptr<RerankClient>>(
      m, "RerankClient", "OpenAI-style /rerank client (vLLM / Infinity).")
      .def(py::init<EndpointConfig, std::string>(), py::arg("config"),
           py::arg("path") = "/rerank")
      .def("rerank", &RerankClient::rerank, py::arg("query"),
           py::arg("documents"), py::arg("top_n") = 0);

  // --- Config -------------------------------------------------------------
  py::class_<Config>(m, "Config",
                     "Runtime config loaded from xaiurag.ini (+ env overrides).")
      .def_static("load", &Config::load, py::arg("path") = "")
      .def_readonly("default_embedder", &Config::default_embedder)
      .def_readonly("source_path", &Config::source_path)
      .def_readonly("chat", &Config::chat)
      .def_readonly("index", &Config::index)
      .def("make_embedder", &Config::make_embedder, py::arg("name") = "")
      .def("make_chat_client", &Config::make_chat_client)
      .def("make_rerank_client", &Config::make_rerank_client)
      .def(
          "open_client",
          [](const Config& cfg, const std::string& db_path,
             const std::string& embedder_name) {
            return cfg.open_client(db_path, embedder_name);
          },
          py::arg("db_path"), py::arg("embedder_name") = "",
          py::keep_alive<0, 1>());

  m.attr("__version__") = "0.10.0";
}
