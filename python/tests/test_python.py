# SPDX-License-Identifier: CC0-1.0
# xaiurag — synchronous embedded vector store
# https://github.com/sebyone/xaiurag
#
# Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
#
# This file is dedicated to the public domain (CC0 1.0). The author disclaims
# copyright; the software is provided without any warranty. See the LICENSE
# file at the repository root for the full dedication.

"""End-to-end test of the Python bindings. Run with: python -m pytest, or
directly: python test_python.py (prints OK / raises on failure)."""

import sys
import os

# Allow running in-tree: add the package dir (containing the built .so).
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import xaiurag


def test_full_flow():
    c = xaiurag.Client(":memory:")
    assert "xaiurag" in c.backend_version()

    vs = c.create_store(name="docs", metadata={"team": "research"})
    assert vs.id.startswith("vs_")
    assert vs.name == "docs"
    assert vs.dimension > 0
    assert vs.metadata["team"] == "research"

    # modify
    vs2 = c.modify_store(vs.id, name="documents", metadata={"team": "ml"})
    assert vs2.name == "documents"
    assert vs2.metadata["team"] == "ml"

    # missing store
    try:
        c.retrieve_store("vs_nope")
        assert False, "expected NotFound"
    except xaiurag.NotFound:
        pass

    # files
    f1 = c.add_file(vs.id, filename="cats.txt",
                    content="Cats are domesticated felines. A cat purrs and "
                            "hunts mice all day long.",
                    metadata={"topic": "animals"})
    assert f1.status == xaiurag.FileStatus.COMPLETED
    assert f1.chunk_count >= 1

    c.add_file(vs.id, filename="rockets.txt",
               content="Rocket engines expel exhaust to make thrust and reach "
                       "orbit with satellites.",
               metadata={"topic": "space"})

    assert c.retrieve_store(vs.id).file_count == 2
    assert len(c.list_files(vs.id)) == 2

    # search ranks cats first for a cat query
    hits = c.search(vs.id, "a feline that purrs and hunts mice", max_results=5)
    assert hits, "expected search hits"
    assert hits[0].filename == "cats.txt"
    assert hits[0].score > 0.0

    # metadata filter
    space_hits = c.search(vs.id, "feline purrs", metadata_filter={"topic": "space"})
    for h in space_hits:
        assert h.metadata["topic"] == "space"

    # delete file
    c.delete_file(vs.id, f1.id)
    try:
        c.retrieve_file(vs.id, f1.id)
        assert False, "expected NotFound"
    except xaiurag.NotFound:
        pass
    assert c.retrieve_store(vs.id).file_count == 1

    # batch
    batch = c.create_file_batch(vs.id, [
        {"filename": f"d{i}.txt",
         "content": f"Document {i} about gardening, soil and water.",
         "metadata": {"n": str(i)}}
        for i in range(3)
    ])
    assert batch.total == 3
    assert batch.completed == 3
    assert batch.failed == 0
    assert c.retrieve_file_batch(vs.id, batch.id).id == batch.id
    assert len(c.list_batch_files(vs.id, batch.id)) == 3

    # list + delete store
    assert c.list_stores()
    c.delete_store(vs.id)
    try:
        c.retrieve_store(vs.id)
        assert False, "expected NotFound"
    except xaiurag.NotFound:
        pass


def test_custom_embedder():
    class ConstEmbedder(xaiurag.Embedder):
        def dimension(self):
            return 4

        def model(self):
            return "const-test"

        def embed(self, texts):
            # all-ones-ish but varied so cosine isn't degenerate
            out = []
            for t in texts:
                h = sum(ord(ch) for ch in t) % 7 + 1
                out.append([float(h), 1.0, 0.0, 0.5])
            return out

    c = xaiurag.Client(":memory:", embedder=ConstEmbedder())
    vs = c.create_store(name="custom")
    assert vs.dimension == 4
    assert vs.embedding_model == "const-test"
    f = c.add_file(vs.id, filename="x.txt", content="hello world")
    assert f.status == xaiurag.FileStatus.COMPLETED
    hits = c.search(vs.id, "hello world", max_results=1)
    assert hits


def test_local_embedder_deterministic():
    e = xaiurag.LocalEmbedder(32)
    a = e.embed(["hello world"])
    b = e.embed(["hello world"])
    assert len(a[0]) == 32
    assert a[0] == b[0]


if __name__ == "__main__":
    test_full_flow()
    test_custom_embedder()
    test_local_embedder_deterministic()
    print("ALL PYTHON TESTS PASSED")
