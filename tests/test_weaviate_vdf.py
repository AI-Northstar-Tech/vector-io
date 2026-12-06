import argparse
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from qdrant_client.http.models import Distance

from vdf_io.export_vdf.weaviate_export import ExportWeaviate, connect_weaviate_client
from vdf_io.import_vdf.weaviate_import import (
    ImportWeaviate,
    format_weaviate_class_name,
    to_weaviate_uuid,
)
from vdf_io.names import DBNames
from vdf_io.util import (
    create_weaviate_index_class,
    standardize_metric,
    standardize_metric_reverse,
)


class FakeWeaviateItem:
    def __init__(self, uuid_str, properties, vector):
        self.uuid = uuid_str
        self.properties = properties
        self.vector = vector


class FakeWeaviateConfig:
    def __init__(self, properties, distance="cosine"):
        self.properties = [
            SimpleNamespace(name=k, data_type=SimpleNamespace(value=v))
            for k, v in properties.items()
        ]
        self.vector_index_config = SimpleNamespace(
            distance_metric=SimpleNamespace(value=distance)
        )
        self.vector_config = None

    def to_dict(self):
        return {
            "properties": [
                {"name": p.name, "dataType": [p.data_type.value]}
                for p in self.properties
            ],
            "vectorIndexConfig": {
                "distance": self.vector_index_config.distance_metric.value
            },
        }


class FakeWeaviateCollection:
    def __init__(self, name, items=None, properties=None, distance="cosine"):
        self.name = name
        self.items = list(items or [])
        self._config = FakeWeaviateConfig(properties or {}, distance=distance)
        self.config = SimpleNamespace(get=lambda: self._config)
        self.aggregate = SimpleNamespace(
            over_all=lambda total_count=True: SimpleNamespace(
                total_count=len(self.items)
            )
        )
        self.inserted_batches = []
        self.data = SimpleNamespace(insert_many=self._insert_many)

    def iterator(self, include_vector=True):
        return iter(self.items)

    def _insert_many(self, objects):
        for obj in objects:
            if isinstance(obj, dict):
                self.items.append(
                    FakeWeaviateItem(obj["uuid"], obj["properties"], obj["vector"])
                )
            else:
                self.items.append(
                    FakeWeaviateItem(str(obj.uuid), obj.properties, obj.vector)
                )
        self.inserted_batches.append(objects)


class FakeWeaviateClient:
    def __init__(self, collections_dict=None):
        self._collections = dict(collections_dict or {})
        self.created_configs = {}
        self.collections = SimpleNamespace(
            list_all=lambda: self._collections,
            get=lambda name: self._collections[name],
            create=self._create_collection,
        )

    def _create_collection(self, name, **kwargs):
        self.created_configs[name] = kwargs
        col = FakeWeaviateCollection(name)
        self._collections[name] = col
        return col


def test_weaviate_distance_metric_mappings():
    assert standardize_metric("cosine", DBNames.WEAVIATE) == Distance.COSINE
    assert standardize_metric("l2-squared", DBNames.WEAVIATE) == Distance.EUCLID
    assert standardize_metric("dot", DBNames.WEAVIATE) == Distance.DOT
    assert standardize_metric("manhattan", DBNames.WEAVIATE) == Distance.MANHATTAN

    assert standardize_metric_reverse(Distance.COSINE, DBNames.WEAVIATE) == "cosine"
    assert standardize_metric_reverse(Distance.EUCLID, DBNames.WEAVIATE) == "l2-squared"
    assert standardize_metric_reverse(Distance.DOT, DBNames.WEAVIATE) == "dot"
    assert (
        standardize_metric_reverse(Distance.MANHATTAN, DBNames.WEAVIATE) == "manhattan"
    )


def test_create_weaviate_index_class():
    cls = create_weaviate_index_class(
        "Article_Chunk",
        {
            "title": "text",
            "views": "int",
            "score": "number",
            "published": "boolean",
            "tags": "text[]",
        },
        vector_columns=["title_vec", "body_vec"],
    )
    assert cls.__name__ == "ArticleChunkIndex"
    assert cls.__collection_name__ == "Article_Chunk"
    assert cls.__vector_columns__ == ["title_vec", "body_vec"]
    assert cls.title is str
    assert cls.views is int
    assert cls.score is float
    assert cls.published is bool
    assert cls.tags is list
    assert cls.title_vec is list
    assert cls.body_vec is list


def test_make_parser_and_interactive_prompts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="vector_database")
    ExportWeaviate.make_parser(subparsers)
    parsed = parser.parse_args(
        [
            "weaviate",
            "--url",
            "http://localhost:8080",
            "--classes",
            "Articles",
            "--batch_size",
            "50",
        ]
    )
    assert parsed.vector_database == "weaviate"
    assert parsed.url == "http://localhost:8080"
    assert parsed.classes == "Articles"
    assert parsed.batch_size == 50

    import_parser = argparse.ArgumentParser()
    import_subparsers = import_parser.add_subparsers(dest="vector_database")
    ImportWeaviate.make_parser(import_subparsers)
    imp_parsed = import_parser.parse_args(
        [
            "weaviate",
            "--local",
            "--host",
            "127.0.0.1",
            "--port",
            "8080",
            "--batch_size",
            "25",
        ]
    )
    assert imp_parsed.local is True
    assert imp_parsed.host == "127.0.0.1"
    assert imp_parsed.batch_size == 25

    fake_col = FakeWeaviateCollection(
        "Articles",
        items=[
            FakeWeaviateItem(
                "11111111-1111-1111-1111-111111111111",
                {"title": "Hello Weaviate"},
                {"default": [0.1, 0.2, 0.3, 0.4]},
            )
        ],
        properties={"title": "text"},
        distance="cosine",
    )
    fake_client = FakeWeaviateClient({"Articles": fake_col})

    inputs = iter(["http://localhost:8080", "100", ""])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    args = {"library_version": "0.1.247", "client": fake_client}
    exporter = ExportWeaviate.export_vdb(args)
    assert exporter.args["exported_count"] == 1
    assert "Articles" in exporter.exported_classes


def test_single_and_multi_vector_export_and_import_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    single_col = FakeWeaviateCollection(
        "Books",
        items=[
            FakeWeaviateItem(
                "11111111-1111-1111-1111-111111111111",
                {"title": "Dune", "pages": 412},
                {"default": [0.1, 0.2, 0.3]},
            ),
            FakeWeaviateItem(
                "22222222-2222-2222-2222-222222222222",
                {"title": "Foundation", "pages": 255},
                {"default": [0.4, 0.5, 0.6]},
            ),
        ],
        properties={"title": "text", "pages": "int"},
        distance="cosine",
    )

    multi_col = FakeWeaviateCollection(
        "MultiModalDocs",
        items=[
            FakeWeaviateItem(
                "33333333-3333-3333-3333-333333333333",
                {"headline": "Multimodal AI", "rating": 4.9},
                {"title_vec": [0.1, 0.9], "content_vec": [0.2, 0.3, 0.4, 0.5]},
            ),
            FakeWeaviateItem(
                "44444444-4444-4444-4444-444444444444",
                {"headline": "Vector Databases", "rating": 4.8},
                {"title_vec": [0.8, 0.2], "content_vec": [0.6, 0.7, 0.8, 0.9]},
            ),
        ],
        properties={"headline": "text", "rating": "number"},
        distance="dot",
    )

    source_client = FakeWeaviateClient(
        {"Books": single_col, "MultiModalDocs": multi_col}
    )

    export_args = {
        "library_version": "0.1.247",
        "client": source_client,
        "classes": None,  # Export all classes by default
        "batch_size": 10,
        "model_name": "test-model",
    }
    exporter = ExportWeaviate(export_args)
    exporter.get_data()

    vdf_dir = os.path.join(tmp_path, exporter.vdf_directory)
    meta_path = os.path.join(vdf_dir, "VDF_META.json")
    assert os.path.isfile(meta_path)

    with open(meta_path) as f:
        vdf_meta = json.load(f)

    assert vdf_meta["exported_from"] == "weaviate"
    assert set(vdf_meta["indexes"].keys()) == {"Books", "MultiModalDocs"}
    assert vdf_meta["indexes"]["Books"][0]["vector_columns"] == ["vector"]
    assert vdf_meta["indexes"]["Books"][0]["dimensions"] == 3
    assert vdf_meta["indexes"]["MultiModalDocs"][0]["vector_columns"] == [
        "title_vec",
        "content_vec",
    ]
    assert vdf_meta["indexes"]["MultiModalDocs"][0]["metric"] == Distance.DOT

    # Verify Parquet files contain both named vector columns
    mm_parquet = os.path.join(vdf_dir, "MultiModalDocs", "2.parquet")
    mm_df = pd.read_parquet(mm_parquet)
    assert "title_vec" in mm_df.columns
    assert "content_vec" in mm_df.columns
    assert "headline" in mm_df.columns

    # Now import into a fresh FakeWeaviateClient
    target_client = FakeWeaviateClient()
    import_args = {
        "dir": vdf_dir,
        "cwd": str(tmp_path),
        "library_version": "0.1.247",
        "client": target_client,
        "batch_size": 10,
        "create_new": False,
        "subset": False,
    }
    importer = ImportWeaviate(import_args)
    importer.upsert_data()

    assert importer.args["imported_count"] == 4
    assert set(target_client.collections.list_all().keys()) == {
        "Books",
        "MultiModalDocs",
    }

    imported_books = target_client.collections.get("Books").items
    assert len(imported_books) == 2
    assert imported_books[0].properties["title"] == "Dune"
    assert imported_books[0].vector == [0.1, 0.2, 0.3]

    imported_mm = target_client.collections.get("MultiModalDocs").items
    assert len(imported_mm) == 2
    assert imported_mm[0].properties["headline"] == "Multimodal AI"
    assert imported_mm[0].vector == {
        "title_vec": [0.1, 0.9],
        "content_vec": [0.2, 0.3, 0.4, 0.5],
    }


def test_local_and_cloud_connection_routing():
    fake_weaviate = SimpleNamespace(
        auth=SimpleNamespace(AuthApiKey=lambda k: f"key:{k}"),
        connect_to_local=lambda **kw: ("local", kw),
        connect_to_wcs=lambda **kw: ("wcs", kw),
        connect_to_embedded=lambda **kw: ("embedded", kw),
    )
    with patch("vdf_io.export_vdf.weaviate_export.weaviate", fake_weaviate):
        mode, kw = connect_weaviate_client(
            {"url": "http://localhost:8080", "grpc_port": 50051}
        )
        assert mode == "local"
        assert kw["host"] == "localhost"
        assert kw["port"] == 8080

        mode_cloud, kw_cloud = connect_weaviate_client(
            {
                "url": "https://my-cluster.weaviate.network",
                "api_key": "secret-token",
            }
        )
        assert mode_cloud == "wcs"
        assert kw_cloud["cluster_url"] == "https://my-cluster.weaviate.network"
        assert kw_cloud["auth_credentials"] == "key:secret-token"

        mode_emb, _ = connect_weaviate_client({"embedded": True})
        assert mode_emb == "embedded"


def test_helpers():
    assert format_weaviate_class_name("my-articles_v1") == "My_articles_v1"
    assert format_weaviate_class_name("123_index") == "C_123_index"
    u1 = to_weaviate_uuid("doc-42")
    u2 = to_weaviate_uuid("doc-42")
    assert u1 == u2
    assert len(u1) == 36
