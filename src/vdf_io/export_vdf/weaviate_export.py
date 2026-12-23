from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict
from uuid import UUID

import pyarrow as pa
import pyarrow.parquet as pq

from vdf_io.constants import ID_COLUMN
from vdf_io.export_vdf.vdb_export_cls import ExportVDB
from vdf_io.names import DBNames
from vdf_io.util import set_arg_from_input
from vdf_io.weaviate_utils import add_connection_options, connect


def property_model(name, properties):
    types = {
        "text": str,
        "int": int,
        "number": float,
        "boolean": bool,
        "date": datetime,
        "uuid": UUID,
        "object": dict,
    }
    fields = {}
    for prop in properties:
        kind = prop.data_type.value
        scalar = types.get(kind.removesuffix("[]"), Any)
        fields[prop.name] = list[scalar] if kind.endswith("[]") else scalar
    return TypedDict(name, fields, total=False)


def parquet_value(value):
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, list):
        return [parquet_value(item) for item in value]
    if isinstance(value, dict):
        return {key: parquet_value(item) for key, item in value.items()}
    return value


class ExportWeaviate(ExportVDB):
    DB_NAME_SLUG = DBNames.WEAVIATE
    BATCH_SIZE = 1000

    @classmethod
    def make_parser(cls, subparsers):
        parser = subparsers.add_parser(cls.DB_NAME_SLUG, help="Export from Weaviate")
        add_connection_options(parser)
        parser.add_argument(
            "--classes", help="Comma-separated collections (default: all)"
        )

    @classmethod
    def export_vdb(cls, args):
        exporter = cls(args)
        exporter.client = connect(args)
        try:
            exporter.all_classes = exporter.get_all_index_names()
            set_arg_from_input(
                args,
                "classes",
                "Collections to export (comma-separated, blank for all)",
                choices=exporter.all_classes,
            )
            return exporter.get_data()
        finally:
            exporter.client.close()

    def get_all_index_names(self):
        return list(self.client.collections.list_all())

    def get_index_names(self):
        if not self.args.get("classes"):
            return self.all_classes
        names = [name.strip() for name in self.args["classes"].split(",")]
        missing = set(names) - set(self.all_classes)
        if missing:
            raise ValueError(f"Unknown Weaviate collections: {sorted(missing)}")
        return list(dict.fromkeys(names))

    def _write_batch(self, directory, rows):
        table = pa.Table.from_pylist(rows)
        path = Path(directory) / f"{self.file_ctr}.parquet"
        pq.write_table(table, path)
        self.file_structure.append(path.as_posix())
        self.file_ctr += 1
        self.parquet_schema = pa.unify_schemas([self.parquet_schema, table.schema])

    def _export_collection(self, name):
        config = self.client.collections.use(name).config.get()
        model = property_model(name, config.properties)
        collection = self.client.collections.use(name, data_model_properties=model)
        properties = [prop.to_dict() for prop in config.properties]
        for prop in properties:
            prop.pop("moduleConfig", None)

        # Keep the original vector names even if a property uses the same name.
        vectors = {}
        used = set(model.__annotations__) | {ID_COLUMN}
        for key, spec in (config.vector_config or {"default": config}).items():
            column = key if config.vector_config else "vector"
            while column in used:
                column = "vector_" + column
            used.add(column)
            vectors[column] = {
                "name": key if config.vector_config else None,
                "distance": spec.vector_index_config.distance_metric.value,
            }

        directory = self.create_vec_dir(name)
        self.parquet_schema = pa.schema([])
        dimensions = {}
        rows = []
        count = 0
        for obj in collection.iterator(include_vector=True):
            row = {
                field: parquet_value(obj.properties.get(field))
                for field in model.__annotations__
            }
            row[ID_COLUMN] = str(obj.uuid)
            for column, spec in vectors.items():
                value = obj.vector.get(spec["name"] or "default")
                row[column] = value or None
                if value:
                    dimensions[column] = len(value)
            rows.append(row)
            count += 1
            if len(rows) == self.BATCH_SIZE:
                self._write_batch(directory, rows)
                rows = []
        if rows:
            self._write_batch(directory, rows)

        first = next(iter(vectors))
        meta = self.get_namespace_meta(
            name,
            directory,
            count,
            count,
            dimensions.get(first, -1),
            vector_columns=list(vectors),
            distance=vectors[first]["distance"],
            index_config={"properties": properties, "vectors": vectors},
        )
        # The VDF path is relative to the dataset root on every platform.
        meta.data_path = name
        if not count:
            meta.schema_dict_str = None
        for column in vectors:
            meta.model_map[column]["dimensions"] = dimensions.get(column, -1)
        self.args["exported_count"] += count
        return meta

    def get_data(self):
        indexes = {
            name: [self._export_collection(name)] for name in self.get_index_names()
        }
        path = Path(self.vdf_directory) / "VDF_META.json"
        self.file_structure.append(path.as_posix())
        meta = self.get_basic_vdf_meta(indexes)
        path.write_text(meta.model_dump_json(indent=4), encoding="utf-8")
        return self
