import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call
from uuid import uuid4

import pytest

from vdf_io.export_vdf import weaviate_export
from vdf_io.export_vdf.weaviate_export import ExportWeaviate
from vdf_io.import_vdf import weaviate_import
from vdf_io.import_vdf.weaviate_import import ImportWeaviate
from vdf_io.weaviate_utils import connect


def index_config(distance):
    return SimpleNamespace(distance_metric=SimpleNamespace(value=distance))


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = MagicMock()
    monkeypatch.setattr(weaviate_export, "connect", lambda args: client)
    monkeypatch.setattr(weaviate_import, "connect", lambda args: client)
    client.collections.list_all.return_value = {"Article": {}, "Book": {}}
    collection = client.collections.use.return_value
    title = MagicMock()
    title.name = "title"
    title.data_type.value = "text"
    title.to_dict.return_value = {"name": "title", "dataType": ["text"]}
    collection.config.get.return_value = SimpleNamespace(
        properties=[title],
        vector_config=None,
        vector_index_config=index_config("cosine"),
    )
    collection.batch.failed_objects = []
    return client


def test_named_vectors_round_trip(client, monkeypatch):
    monkeypatch.setattr(ExportWeaviate, "BATCH_SIZE", 1)
    collection = client.collections.use.return_value
    collection.config.get.return_value.vector_config = {
        "title": SimpleNamespace(vector_index_config=index_config("dot")),
        "body": SimpleNamespace(vector_index_config=index_config("l2-squared")),
    }
    first, second = uuid4(), uuid4()
    collection.iterator.return_value = [
        SimpleNamespace(
            uuid=first, properties={"title": "One"}, vector={"title": [1, 2]}
        ),
        SimpleNamespace(
            uuid=second, properties={}, vector={"title": [3, 4], "body": [5, 6, 7]}
        ),
    ]
    exporter = ExportWeaviate.export_vdb({"library_version": "1", "classes": "Article"})
    model = client.collections.use.call_args.kwargs["data_model_properties"]
    assert model.__annotations__ == {"title": str}
    assert exporter.args["exported_count"] == 2
    directory = Path(exporter.vdf_directory)
    assert len(list(directory.glob("Article/*.parquet"))) == 2
    meta = json.loads((directory / "VDF_META.json").read_text())
    assert list(meta["indexes"]) == ["Article"]
    namespace = meta["indexes"]["Article"][0]
    assert namespace["metric"] == "Dot"
    assert namespace["model_map"]["body"]["dimensions"] == 3

    client.collections.list_all.return_value = {}
    importer = ImportWeaviate.import_vdb(
        {"dir": str(directory), "cwd": ".", "library_version": "1"}
    )
    assert importer.args["imported_count"] == 2
    schema = client.collections.create_from_dict.call_args.args[0]
    assert (
        schema["vectorConfig"]["body"]["vectorIndexConfig"]["distance"] == "l2-squared"
    )
    assert schema["properties"] == [{"name": "title", "dataType": ["text"]}]
    batch = collection.batch.fixed_size.return_value.__enter__.return_value
    batch.add_object.assert_has_calls(
        [
            call(uuid=first, properties={"title": "One"}, vector={"title": [1, 2]}),
            call(
                uuid=second, properties={}, vector={"title": [3, 4], "body": [5, 6, 7]}
            ),
        ],
        any_order=True,
    )
    assert client.close.call_count == 2


def test_blank_exports_all_and_import_limits_rows(client, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "")
    uid = uuid4()
    collection = client.collections.use.return_value
    collection.iterator.return_value = [
        SimpleNamespace(uuid=uid, properties={}, vector={"default": [1, 2]})
    ]
    exporter = ExportWeaviate.export_vdb({"library_version": "1"})
    assert exporter.args["exported_count"] == 2
    ImportWeaviate.import_vdb(
        {"dir": exporter.vdf_directory, "cwd": ".", "max_num_rows": 1}
    )
    client.collections.create_from_dict.assert_not_called()
    batch = collection.batch.fixed_size.return_value.__enter__.return_value
    batch.add_object.assert_called_once_with(uuid=uid, properties={}, vector=[1, 2])


def test_unknown_collection_closes_client(client):
    with pytest.raises(ValueError, match="Missing"):
        ExportWeaviate.export_vdb({"classes": "Article, Missing"})
    client.close.assert_called_once()


def test_connections_and_parsers(monkeypatch):
    sdk = MagicMock()
    monkeypatch.setitem(sys.modules, "weaviate", sdk)
    monkeypatch.setitem(sys.modules, "weaviate.classes.init", sdk.classes.init)
    parser = argparse.ArgumentParser()
    ExportWeaviate.make_parser(parser.add_subparsers())
    args = vars(
        parser.parse_args(
            ["weaviate", "--url", "http://localhost:8090", "--classes", "A,B"]
        )
    )
    assert args["classes"] == "A,B"
    connect(args)
    sdk.connect_to_local.assert_called_once_with(
        host="localhost", port=8090, auth_credentials=None
    )

    parser = argparse.ArgumentParser()
    ImportWeaviate.make_parser(parser.add_subparsers())
    args = vars(parser.parse_args(["weaviate"]))
    monkeypatch.setattr("builtins.input", lambda _: "https://cluster.example")
    monkeypatch.setenv("WEAVIATE_API_KEY", str(uuid4()))
    connect(args)
    sdk.connect_to_weaviate_cloud.assert_called_once_with(
        cluster_url="https://cluster.example",
        auth_credentials=sdk.classes.init.Auth.api_key.return_value,
    )


def test_generic_vdf_batch_failure(client, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    data = pa.table({"key": [42], "a": [[1, 2]], "b": [[3, 4]], "color": ["red"]})
    pq.write_table(data, tmp_path / "part.parquet")
    meta = {
        "version": "1",
        "id_column": "key",
        "indexes": {
            "Other": [
                {"metric": "Manhattan", "data_path": ".", "vector_columns": ["a", "b"]}
            ]
        },
    }
    (tmp_path / "VDF_META.json").write_text(json.dumps(meta))
    collection = client.collections.use.return_value
    collection.batch.failed_objects = [object()]
    with pytest.raises(RuntimeError, match="failed to import 1"):
        ImportWeaviate.import_vdb({"dir": ".", "cwd": ".", "batch_size": 5})
    schema = client.collections.create_from_dict.call_args.args[0]
    assert schema["vectorConfig"]["a"]["vectorIndexConfig"]["distance"] == "manhattan"
    collection.batch.fixed_size.assert_called_once_with(batch_size=5)
    batch = collection.batch.fixed_size.return_value.__enter__.return_value
    obj = batch.add_object.call_args.kwargs
    assert obj["properties"] == {"color": "red"}
    assert obj["vector"] == {"a": [1, 2], "b": [3, 4]}
    assert obj["uuid"] == weaviate_import.object_uuid(42)
    client.close.assert_called_once()
