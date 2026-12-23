from itertools import islice
from uuid import NAMESPACE_URL, UUID, uuid5

import pyarrow.parquet as pq

from vdf_io.constants import INT_MAX
from vdf_io.import_vdf.vdf_import_cls import ImportVDB
from vdf_io.names import DBNames
from vdf_io.util import standardize_metric_reverse
from vdf_io.weaviate_utils import add_connection_options, connect


def object_uuid(value):
    if value is None:
        raise ValueError("Weaviate objects require a non-null ID")
    try:
        return UUID(str(value))
    except ValueError:
        return uuid5(NAMESPACE_URL, str(value))


def collection_schema(name, properties, vectors):
    schema = {"class": name, "properties": properties}
    named = {}
    for spec in vectors.values():
        index = {"distance": spec["distance"]}
        if spec["name"] is None:
            schema.update(vectorizer="none", vectorIndexConfig=index)
        else:
            named[spec["name"]] = {
                "vectorizer": {"none": {}},
                "vectorIndexType": "hnsw",
                "vectorIndexConfig": index,
            }
    if named:
        schema["vectorConfig"] = named
    return schema


class ImportWeaviate(ImportVDB):
    DB_NAME_SLUG = DBNames.WEAVIATE

    @classmethod
    def make_parser(cls, subparsers):
        parser = subparsers.add_parser(cls.DB_NAME_SLUG, help="Import into Weaviate")
        add_connection_options(parser)

    @classmethod
    def import_vdb(cls, args):
        importer = cls(args)
        importer.client = connect(args)
        try:
            importer.upsert_data()
            return importer
        finally:
            importer.client.close()

    def upsert_data(self):
        self.total_imported_count = 0
        limit = self.args.get("max_num_rows") or INT_MAX
        existing = set(self.client.collections.list_all())
        for index, namespaces in self.vdf_meta["indexes"].items():
            for meta in namespaces:
                if self.total_imported_count >= limit:
                    return
                name = index + (
                    "_" + meta["namespace"] if meta.get("namespace") else ""
                )
                name = self.create_new_name(name, existing, delimiter="_")
                columns, _ = self.get_vector_column_name(
                    index, meta, multi_vector_supported=True
                )
                config = {}
                if self.vdf_meta.get("exported_from") == self.DB_NAME_SLUG:
                    config = meta.get("index_config") or {}
                vectors = config.get("vectors")
                if not vectors:
                    distance = standardize_metric_reverse(
                        meta.get("metric", "Cosine"), self.DB_NAME_SLUG
                    )
                    vectors = {
                        column: {
                            "name": column if len(columns) > 1 else None,
                            "distance": distance,
                        }
                        for column in columns
                    }
                if name not in existing:
                    schema = collection_schema(
                        name, config.get("properties", []), vectors
                    )
                    self.client.collections.create_from_dict(schema)
                    existing.add(name)
                collection = self.client.collections.use(name)
                path = self.get_final_data_path(meta["data_path"])
                self._import_objects(collection, path, vectors, limit)

    def _rows(self, path, size):
        for filename in self.get_parquet_files(path):
            file_path = self.get_file_path(path, filename)
            with pq.ParquetFile(file_path) as parquet:
                for records in parquet.iter_batches(batch_size=size):
                    yield from records.to_pylist()

    def _import_objects(self, collection, path, vectors, limit):
        size = self.args.get("batch_size") or 100
        remaining = limit - self.total_imported_count
        with collection.batch.fixed_size(batch_size=size) as batch:
            for row in islice(self._rows(path, size), remaining):
                uid = object_uuid(row.pop(self.id_column))
                values = {}
                for column, spec in vectors.items():
                    value = row.pop(column)
                    if value is not None:
                        values[spec["name"]] = self.extract_vector(value)
                batch.add_object(
                    uuid=uid,
                    properties={k: v for k, v in row.items() if v is not None},
                    vector=values.get(None, values or None),
                )
                self.total_imported_count += 1
        failures = collection.batch.failed_objects
        if failures:
            raise RuntimeError(f"Weaviate failed to import {len(failures)} objects")
        self.args["imported_count"] = self.total_imported_count
