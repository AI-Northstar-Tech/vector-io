"""
Round-trip test against a real Weaviate server.

This test is skipped unless WEAVIATE_TEST_URL is set, for example:

    docker run -d --name vdf-weaviate -p 8080:8080 -p 50051:50051 \
        -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
        -e DEFAULT_VECTORIZER_MODULE=none \
        docker.io/semitechnologies/weaviate:1.28.4
    WEAVIATE_TEST_URL=http://127.0.0.1:8080 \
        pytest tests/test_weaviate_integration.py -q -c /dev/null --rootdir .

The test writes real collections, exports them to a VDF directory, deletes
them, imports them back, and checks the data with the real client.
"""

import json
import os
from urllib.parse import urlparse

import pytest

weaviate = pytest.importorskip("weaviate")
from weaviate.classes.config import (  # noqa: E402
    Configure,
    DataType,
    Property,
    VectorDistances,
)

from vdf_io.export_vdf.weaviate_export import ExportWeaviate  # noqa: E402
from vdf_io.import_vdf.weaviate_import import ImportWeaviate  # noqa: E402
from qdrant_client.http.models import Distance  # noqa: E402

TEST_URL = os.getenv("WEAVIATE_TEST_URL")

pytestmark = pytest.mark.skipif(
    not TEST_URL,
    reason="WEAVIATE_TEST_URL is not set; needs a real Weaviate server",
)

BOOKS = "Books"
MULTI = "MultiModalDocs"

BOOKS_ROWS = [
    (
        "11111111-1111-1111-1111-111111111111",
        {"title": "Dune", "pages": 412, "in_print": True},
        [0.1, 0.2, 0.3],
    ),
    (
        "22222222-2222-2222-2222-222222222222",
        {"title": "Foundation", "pages": 255, "in_print": False},
        [0.4, 0.5, 0.6],
    ),
]

MULTI_ROWS = [
    (
        "33333333-3333-3333-3333-333333333333",
        {"headline": "Multimodal AI", "rating": 4.9},
        {"title_vec": [0.1, 0.9], "content_vec": [0.2, 0.3, 0.4, 0.5]},
    ),
    (
        "44444444-4444-4444-4444-444444444444",
        {"headline": "Vector Databases", "rating": 4.8},
        {"title_vec": [0.8, 0.2], "content_vec": [0.6, 0.7, 0.8, 0.9]},
    ),
]


@pytest.fixture(scope="module")
def client():
    parsed = urlparse(TEST_URL)
    conn = weaviate.connect_to_local(
        host=parsed.hostname or "localhost",
        port=parsed.port or 8080,
        grpc_port=int(os.getenv("WEAVIATE_TEST_GRPC_PORT", "50051")),
        skip_init_checks=True,
    )
    yield conn
    conn.close()


def _delete(client, name):
    if client.collections.exists(name):
        client.collections.delete(name)


def _seed(client):
    _delete(client, BOOKS)
    _delete(client, MULTI)

    client.collections.create(
        BOOKS,
        properties=[
            Property(name="title", data_type=DataType.TEXT),
            Property(name="pages", data_type=DataType.INT),
            Property(name="in_print", data_type=DataType.BOOL),
        ],
        vectorizer_config=Configure.Vectorizer.none(),
        vector_index_config=Configure.VectorIndex.hnsw(
            distance_metric=VectorDistances.COSINE
        ),
    )
    books = client.collections.get(BOOKS)
    for uuid, props, vector in BOOKS_ROWS:
        books.data.insert(uuid=uuid, properties=props, vector=vector)

    client.collections.create(
        MULTI,
        properties=[
            Property(name="headline", data_type=DataType.TEXT),
            Property(name="rating", data_type=DataType.NUMBER),
        ],
        vectorizer_config=[
            Configure.NamedVectors.none(
                name="title_vec",
                vector_index_config=Configure.VectorIndex.hnsw(
                    distance_metric=VectorDistances.DOT
                ),
            ),
            Configure.NamedVectors.none(
                name="content_vec",
                vector_index_config=Configure.VectorIndex.hnsw(
                    distance_metric=VectorDistances.DOT
                ),
            ),
        ],
    )
    multi = client.collections.get(MULTI)
    for uuid, props, vectors in MULTI_ROWS:
        multi.data.insert(uuid=uuid, properties=props, vector=vectors)


def test_weaviate_round_trip_against_real_server(client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _seed(client)

    exporter = ExportWeaviate(
        {
            "library_version": "0.1.247",
            "client": client,
            "classes": f"{BOOKS},{MULTI}",
            "batch_size": 10,
            "model_name": "test-model",
        }
    )
    exporter.get_data()

    vdf_dir = str(tmp_path / exporter.vdf_directory)
    with open(os.path.join(vdf_dir, "VDF_META.json")) as f:
        meta = json.load(f)
    assert meta["exported_from"] == "weaviate"
    assert set(meta["indexes"]) == {BOOKS, MULTI}
    assert meta["indexes"][BOOKS][0]["vector_columns"] == ["vector"]
    assert meta["indexes"][BOOKS][0]["dimensions"] == 3
    assert meta["indexes"][BOOKS][0]["total_vector_count"] == 2
    assert meta["indexes"][BOOKS][0]["exported_vector_count"] == 2
    # Weaviate returns the named vector config in a fixed order. The export must
    # use that order, not the order the iterator happens to return.
    declared = list(client.collections.get(MULTI).config.get().vector_config.keys())
    assert meta["indexes"][MULTI][0]["vector_columns"] == declared
    assert set(declared) == {"title_vec", "content_vec"}
    multi_map = meta["indexes"][MULTI][0]["model_map"]
    assert multi_map["title_vec"]["dimensions"] == 2
    assert multi_map["content_vec"]["dimensions"] == 4
    assert meta["indexes"][MULTI][0]["metric"] == Distance.DOT

    # Remove the source collections so the import uses the same names.
    _delete(client, BOOKS)
    _delete(client, MULTI)

    importer = ImportWeaviate(
        {
            "dir": vdf_dir,
            "cwd": str(tmp_path),
            "library_version": "0.1.247",
            "client": client,
            "batch_size": 10,
            "create_new": False,
        }
    )
    importer.upsert_data()
    assert importer.args["imported_count"] == 4

    assert client.collections.get(BOOKS).aggregate.over_all().total_count == 2
    imported_books = {
        str(o.uuid): o
        for o in client.collections.get(BOOKS).iterator(include_vector=True)
    }
    dune = imported_books["11111111-1111-1111-1111-111111111111"]
    assert dune.properties["title"] == "Dune"
    assert dune.properties["pages"] == 412
    assert dune.properties["in_print"] is True
    assert pytest.approx(dune.vector["default"], rel=0, abs=1e-6) == [0.1, 0.2, 0.3]

    imported_multi = {
        str(o.uuid): o
        for o in client.collections.get(MULTI).iterator(include_vector=True)
    }
    assert len(imported_multi) == 2
    mm = imported_multi["33333333-3333-3333-3333-333333333333"]
    assert mm.properties["headline"] == "Multimodal AI"
    assert pytest.approx(mm.vector["title_vec"], rel=0, abs=1e-6) == [0.1, 0.9]
    assert pytest.approx(mm.vector["content_vec"], rel=0, abs=1e-6) == [
        0.2,
        0.3,
        0.4,
        0.5,
    ]

    # Check that the vector index kept the metric from VDF_META.json.
    multi_cfg = client.collections.get(MULTI).config.get()
    first_named = next(iter(multi_cfg.vector_config.values()))
    assert first_named.vector_index_config.distance_metric == VectorDistances.DOT
