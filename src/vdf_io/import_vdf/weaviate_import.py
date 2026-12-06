import argparse
import os
from typing import Any, Dict, List
from urllib.parse import urlparse
import uuid

from dotenv import load_dotenv
import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    import weaviate
    from weaviate.classes.config import Configure, DataType, Property, VectorDistances
    from weaviate.classes.data import DataObject
except ImportError:
    weaviate = None
    Configure = None
    DataType = None
    Property = None
    VectorDistances = None
    DataObject = None

from vdf_io.constants import DEFAULT_BATCH_SIZE, INT_MAX
from vdf_io.export_vdf.weaviate_export import connect_weaviate_client
from vdf_io.import_vdf.vdf_import_cls import ImportVDB
from vdf_io.meta_types import NamespaceMeta
from vdf_io.names import DBNames
from vdf_io.util import (
    clean_value,
    cleanup_df,
    divide_into_batches,
    is_str_uuid,
    set_arg_from_input,
    set_arg_from_password,
    standardize_metric_reverse,
)

load_dotenv()


def format_weaviate_class_name(name: str) -> str:
    """
    Format an index name to satisfy Weaviate class naming rules (PascalCase, alphanumeric/underscores).
    """
    cleaned = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(name))
    cleaned = cleaned.lstrip("_") or "Collection"
    if cleaned[0].isdigit():
        cleaned = f"C_{cleaned}"
    return cleaned[0].upper() + cleaned[1:]


def to_weaviate_uuid(raw_id: Any) -> str:
    """
    Convert an arbitrary record ID into a deterministic valid UUID string for Weaviate.
    """
    id_str = str(raw_id)
    valid = is_str_uuid(id_str)
    if valid:
        return valid
    if weaviate is not None and hasattr(weaviate, "util") and hasattr(
        weaviate.util, "generate_uuid5"
    ):
        return str(weaviate.util.generate_uuid5(id_str))
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, id_str))


class ImportWeaviate(ImportVDB):
    DB_NAME_SLUG = DBNames.WEAVIATE

    @classmethod
    def make_parser(cls, subparsers):
        parser_weaviate = subparsers.add_parser(
            cls.DB_NAME_SLUG, help="Import data to Weaviate"
        )
        parser_weaviate.add_argument(
            "-u",
            "--url",
            type=str,
            help="URL of Weaviate instance (local http://localhost:8080 or WCS cloud URL)",
        )
        parser_weaviate.add_argument(
            "-k", "--api_key", type=str, help="Weaviate API key"
        )
        parser_weaviate.add_argument(
            "--local",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Connect to a local Weaviate instance (default: False)",
        )
        parser_weaviate.add_argument(
            "--embedded",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Connect to an embedded Weaviate instance (default: False)",
        )
        parser_weaviate.add_argument(
            "--host",
            type=str,
            default="localhost",
            help="Host for local Weaviate connection (default: localhost)",
        )
        parser_weaviate.add_argument(
            "--port",
            type=int,
            default=8080,
            help="HTTP port for local Weaviate connection (default: 8080)",
        )
        parser_weaviate.add_argument(
            "--grpc_port",
            type=int,
            default=50051,
            help="gRPC port for local Weaviate connection (default: 50051)",
        )
        parser_weaviate.add_argument(
            "--batch_size",
            type=int,
            default=100,
            help="Batch size for importing objects into Weaviate (default: 100)",
        )

    @classmethod
    def import_vdb(cls, args):
        if not args.get("local") and not args.get("embedded"):
            set_arg_from_input(
                args,
                "url",
                "Enter the URL of Weaviate instance (hit return for local 'http://localhost:8080'): ",
                str,
                default_value="http://localhost:8080",
                env_var="WEAVIATE_URL",
            )
        parsed = urlparse(
            args.get("url", "")
            if "://" in (args.get("url") or "")
            else f"http://{args.get('url') or 'localhost:8080'}"
        )
        is_local_url = (parsed.hostname or "").lower() in (
            "localhost",
            "127.0.0.1",
            "0.0.0.0",
        )
        if not args.get("local") and not args.get("embedded") and not is_local_url:
            set_arg_from_password(
                args,
                "api_key",
                "Enter the Weaviate API key (hit return to skip for unauthenticated instance): ",
                "WEAVIATE_API_KEY",
            )
        elif args.get("api_key") is None and os.getenv("WEAVIATE_API_KEY"):
            args["api_key"] = os.getenv("WEAVIATE_API_KEY")

        set_arg_from_input(
            args,
            "batch_size",
            "Enter the batch size for importing data (default: 100): ",
            int,
            default_value=100,
        )

        weaviate_import = ImportWeaviate(args)
        weaviate_import.upsert_data()
        return weaviate_import

    def __init__(self, args):
        super().__init__(args)
        self.client = connect_weaviate_client(self.args)

    def get_all_index_names(self) -> List[str]:
        raw_collections = self.client.collections.list_all()
        if isinstance(raw_collections, dict):
            return list(raw_collections.keys())
        return [str(c) for c in raw_collections]

    def _resolve_distance_enum(self, metric_value):
        metric_name = standardize_metric_reverse(metric_value, self.DB_NAME_SLUG)
        if VectorDistances is None:
            return metric_name
        mapping = {
            "cosine": VectorDistances.COSINE,
            "l2-squared": VectorDistances.L2_SQUARED,
            "dot": VectorDistances.DOT,
            "manhattan": VectorDistances.MANHATTAN,
            "hamming": getattr(VectorDistances, "HAMMING", VectorDistances.MANHATTAN),
        }
        return mapping.get(metric_name, VectorDistances.COSINE)

    def _infer_properties_from_df(
        self, df: pd.DataFrame, excluded_cols: List[str]
    ) -> List[Any]:
        if Property is None or DataType is None:
            return []
        properties = []
        for col in df.columns:
            if col in excluded_cols:
                continue
            prop_name = col.replace(" ", "_").replace("-", "_")
            if not prop_name or prop_name[0].isdigit():
                prop_name = f"p_{prop_name}"
            series = df[col].dropna()
            dtype = DataType.TEXT
            if len(series) > 0:
                sample = series.iloc[0]
                if isinstance(sample, (bool, np.bool_)):
                    dtype = DataType.BOOL
                elif isinstance(sample, (int, np.integer)):
                    dtype = DataType.INT
                elif isinstance(sample, (float, np.floating)):
                    dtype = DataType.NUMBER
                elif isinstance(sample, (list, np.ndarray)):
                    arr = list(sample)
                    if arr and isinstance(arr[0], (bool, np.bool_)):
                        dtype = DataType.BOOL_ARRAY
                    elif arr and isinstance(arr[0], (int, np.integer)):
                        dtype = DataType.INT_ARRAY
                    elif arr and isinstance(arr[0], (float, np.floating)):
                        dtype = DataType.NUMBER_ARRAY
                    else:
                        dtype = DataType.TEXT_ARRAY
            properties.append(Property(name=prop_name, data_type=dtype))
        return properties

    def _ensure_collection(
        self,
        class_name: str,
        vector_column_names: List[str],
        namespace_meta: Dict[str, Any],
        sample_df: pd.DataFrame,
    ):
        existing = self.get_all_index_names()
        if class_name in existing:
            return self.client.collections.get(class_name)

        distance_enum = self._resolve_distance_enum(namespace_meta.get("metric"))
        excluded = [self.id_column] + list(vector_column_names)
        properties = self._infer_properties_from_df(sample_df, excluded)

        create_kwargs: Dict[str, Any] = {
            "name": class_name,
        }
        if properties:
            create_kwargs["properties"] = properties

        if Configure is not None:
            if len(vector_column_names) > 1 or (
                len(vector_column_names) == 1 and vector_column_names[0] != "vector"
            ):
                create_kwargs["vectorizer_config"] = [
                    Configure.NamedVectors.none(
                        name=vec_col,
                        vector_index_config=Configure.VectorIndex.hnsw(
                            distance_metric=distance_enum
                        ),
                    )
                    for vec_col in vector_column_names
                ]
            else:
                create_kwargs["vectorizer_config"] = Configure.Vectorizer.none()
                create_kwargs["vector_index_config"] = Configure.VectorIndex.hnsw(
                    distance_metric=distance_enum
                )

        self.client.collections.create(**create_kwargs)
        return self.client.collections.get(class_name)

    def _sanitize_properties(
        self, row_dict: Dict[str, Any], excluded_cols: List[str]
    ) -> Dict[str, Any]:
        props: Dict[str, Any] = {}
        for k, v in row_dict.items():
            if k in excluded_cols:
                continue
            val = clean_value(v)
            if val is None:
                continue
            if isinstance(val, np.ndarray):
                val = val.tolist()
            elif isinstance(val, np.generic):
                val = val.item()
            prop_name = k.replace(" ", "_").replace("-", "_")
            if not prop_name or prop_name[0].isdigit():
                prop_name = f"p_{prop_name}"
            props[prop_name] = val
        return props

    def _insert_batch(self, collection, batch_objects: List[Dict[str, Any]]):
        if not batch_objects:
            return
        if DataObject is not None and hasattr(collection, "data") and hasattr(
            collection.data, "insert_many"
        ):
            data_objs = [
                DataObject(
                    uuid=obj["uuid"],
                    properties=obj["properties"],
                    vector=obj["vector"],
                )
                for obj in batch_objects
            ]
            collection.data.insert_many(data_objs)
            return

        if hasattr(collection, "data") and hasattr(collection.data, "insert_many"):
            collection.data.insert_many(batch_objects)
            return

        for obj in batch_objects:
            collection.data.insert(
                uuid=obj["uuid"],
                properties=obj["properties"],
                vector=obj["vector"],
            )

    def upsert_data(self):
        self.total_imported_count = 0
        max_hit = False
        indexes_content: Dict[str, List[NamespaceMeta]] = self.vdf_meta["indexes"]
        if not indexes_content:
            raise ValueError("No indexes found in VDF_META.json")

        existing_collections = self.get_all_index_names()
        batch_size = int(self.args.get("batch_size") or 100 or DEFAULT_BATCH_SIZE)

        for index_name, index_meta in tqdm(
            indexes_content.items(), desc="Importing Weaviate classes"
        ):
            for namespace_meta in tqdm(index_meta, desc="Importing namespaces"):
                self.set_dims(namespace_meta, index_name)
                data_path = namespace_meta["data_path"]
                final_data_path = self.get_final_data_path(data_path)
                parquet_files = self.get_parquet_files(final_data_path)

                raw_target_name = index_name + (
                    f"_{namespace_meta['namespace']}"
                    if namespace_meta.get("namespace")
                    else ""
                )
                target_class_name = format_weaviate_class_name(raw_target_name)
                target_class_name = self.create_new_name(
                    target_class_name, existing_collections, delimiter="_"
                )

                vector_column_names, _ = self.get_vector_column_name(
                    target_class_name, namespace_meta, multi_vector_supported=True
                )
                use_named_vectors = len(vector_column_names) > 1 or (
                    len(vector_column_names) == 1
                    and vector_column_names[0] != "vector"
                )

                collection = None
                for file in tqdm(parquet_files, desc="Iterating parquet files"):
                    file_path = self.get_file_path(final_data_path, file)
                    remaining_rows = (
                        self.args.get("max_num_rows") or INT_MAX
                    ) - self.total_imported_count
                    if remaining_rows <= 0:
                        max_hit = True
                        break

                    df = self.read_parquet_progress(
                        file_path,
                        max_num_rows=remaining_rows,
                    )
                    df = cleanup_df(df)

                    if collection is None:
                        collection = self._ensure_collection(
                            target_class_name,
                            vector_column_names,
                            namespace_meta,
                            df,
                        )
                        if target_class_name not in existing_collections:
                            existing_collections.append(target_class_name)

                    for batch_df in tqdm(
                        divide_into_batches(df, batch_size),
                        desc=f"Uploading batches to {target_class_name}",
                        total=max(1, (len(df) + batch_size - 1) // batch_size),
                    ):
                        batch_objects = []
                        for _, row in batch_df.iterrows():
                            if self.total_imported_count + len(batch_objects) >= (
                                self.args.get("max_num_rows") or INT_MAX
                            ):
                                max_hit = True
                                break

                            row_dict = row.to_dict()
                            raw_id = row_dict.get(
                                self.id_column, len(batch_objects)
                            )
                            obj_uuid = to_weaviate_uuid(raw_id)

                            if use_named_vectors:
                                vec_payload = {}
                                for vec_col in vector_column_names:
                                    if (
                                        vec_col in row_dict
                                        and row_dict[vec_col] is not None
                                    ):
                                        extracted = self.extract_vector(
                                            row_dict[vec_col]
                                        )
                                        if extracted is not None:
                                            vec_payload[vec_col] = extracted
                                if not vec_payload:
                                    continue
                            else:
                                primary_col = vector_column_names[0]
                                if (
                                    primary_col not in row_dict
                                    or row_dict[primary_col] is None
                                ):
                                    continue
                                vec_payload = self.extract_vector(
                                    row_dict[primary_col]
                                )
                                if vec_payload is None:
                                    continue

                            props = self._sanitize_properties(
                                row_dict,
                                [self.id_column] + list(vector_column_names),
                            )
                            batch_objects.append(
                                {
                                    "uuid": obj_uuid,
                                    "properties": props,
                                    "vector": vec_payload,
                                }
                            )

                        self._insert_batch(collection, batch_objects)
                        self.total_imported_count += len(batch_objects)
                        if max_hit:
                            break
                    if max_hit:
                        break
                if max_hit:
                    break

        tqdm.write(
            f"Data import completed successfully. Imported {self.total_imported_count} objects."
        )
        self.args["imported_count"] = self.total_imported_count
