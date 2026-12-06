import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

try:
    import weaviate
except ImportError:
    weaviate = None

from vdf_io.constants import DEFAULT_BATCH_SIZE, DISK_SPACE_LIMIT, ID_COLUMN
from vdf_io.export_vdf.vdb_export_cls import ExportVDB
from vdf_io.meta_types import NamespaceMeta
from vdf_io.names import DBNames
from vdf_io.util import (
    create_weaviate_index_class,
    set_arg_from_input,
    set_arg_from_password,
)


def connect_weaviate_client(args: Dict[str, Any]):
    """
    Connect to a local, embedded, custom, or Weaviate Cloud (WCS/WCD) instance.
    """
    if args.get("client") is not None:
        return args["client"]
    if weaviate is None:
        raise ImportError(
            "weaviate-client>=4.0.0 is required for Weaviate export/import."
        )

    url = (args.get("url") or "").strip()
    api_key = (args.get("api_key") or "").strip() or None
    is_local = bool(args.get("local", False))
    is_embedded = bool(args.get("embedded", False))
    host = args.get("host") or "localhost"
    port = int(args.get("port") or 8080)
    grpc_port = int(args.get("grpc_port") or 50051)

    auth_credentials = (
        weaviate.auth.AuthApiKey(api_key)
        if (api_key and hasattr(weaviate, "auth"))
        else None
    )

    if is_embedded:
        return weaviate.connect_to_embedded(
            port=port,
            grpc_port=grpc_port,
        )

    if url:
        parsed = urlparse(url if "://" in url else f"http://{url}")
        hostname = (parsed.hostname or "").lower()
        if hostname in ("localhost", "127.0.0.1", "0.0.0.0") or is_local:
            resolved_port = parsed.port or port
            return weaviate.connect_to_local(
                host=hostname or host,
                port=resolved_port,
                grpc_port=grpc_port,
                auth_credentials=auth_credentials,
                skip_init_checks=True,
            )
        if hasattr(weaviate, "connect_to_weaviate_cloud"):
            return weaviate.connect_to_weaviate_cloud(
                cluster_url=url,
                auth_credentials=auth_credentials,
                skip_init_checks=True,
            )
        return weaviate.connect_to_wcs(
            cluster_url=url,
            auth_credentials=auth_credentials,
            skip_init_checks=True,
        )

    return weaviate.connect_to_local(
        host=host,
        port=port,
        grpc_port=grpc_port,
        auth_credentials=auth_credentials,
        skip_init_checks=True,
    )


class ExportWeaviate(ExportVDB):
    DB_NAME_SLUG = DBNames.WEAVIATE

    @classmethod
    def make_parser(cls, subparsers):
        parser_weaviate = subparsers.add_parser(
            cls.DB_NAME_SLUG, help="Export data from Weaviate"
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
            "-c",
            "--classes",
            type=str,
            help="Classes/collections to export (comma-separated, default: all)",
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
            default=DEFAULT_BATCH_SIZE,
            help=f"Batch size for exporting data (default: {DEFAULT_BATCH_SIZE})",
        )

    @classmethod
    def export_vdb(cls, args):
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
            f"Enter the batch size for exporting data (default: {DEFAULT_BATCH_SIZE}): ",
            int,
            default_value=DEFAULT_BATCH_SIZE,
        )

        weaviate_export = ExportWeaviate(args)
        weaviate_export.all_classes = weaviate_export.get_all_index_names()
        set_arg_from_input(
            weaviate_export.args,
            "classes",
            "Enter the name of the classes to export (comma-separated, all will be exported by default): ",
            str,
            choices=weaviate_export.all_classes,
        )
        weaviate_export.get_data()
        return weaviate_export

    def __init__(self, args):
        super().__init__(args)
        self.client = connect_weaviate_client(self.args)
        self.exported_classes: Dict[str, type] = {}
        self.all_classes: List[str] = []

    def get_all_index_names(self) -> List[str]:
        raw_collections = self.client.collections.list_all()
        if isinstance(raw_collections, dict):
            return list(raw_collections.keys())
        return [str(c) for c in raw_collections]

    def get_index_names(self) -> List[str]:
        if not self.all_classes:
            self.all_classes = self.get_all_index_names()
        classes_arg = self.args.get("classes")
        if classes_arg is None or str(classes_arg).strip() == "":
            return self.all_classes
        input_classes = [c.strip() for c in str(classes_arg).split(",") if c.strip()]
        missing = set(input_classes) - set(self.all_classes)
        if missing:
            tqdm.write(
                f"These classes are not present in the Weaviate instance: {missing}"
            )
        return [c for c in self.all_classes if c in input_classes]

    def _extract_collection_schema_and_metric(self, collection, class_name: str):
        """
        Inspect a Weaviate collection config to extract property types, distance metric,
        and raw index configuration.
        """
        schema_props: Dict[str, str] = {}
        distance_metric: Optional[str] = "cosine"
        index_config: Optional[Dict[str, Any]] = None

        try:
            cfg = collection.config.get()
            if hasattr(cfg, "to_dict"):
                index_config = cfg.to_dict()
            elif isinstance(cfg, dict):
                index_config = cfg

            props = getattr(cfg, "properties", None)
            if props is None and isinstance(cfg, dict):
                props = cfg.get("properties", [])
            for p in props or []:
                p_name = getattr(p, "name", None) or (
                    p.get("name") if isinstance(p, dict) else None
                )
                p_dtype = getattr(p, "data_type", None) or (
                    p.get("dataType") if isinstance(p, dict) else "text"
                )
                if hasattr(p_dtype, "value"):
                    p_dtype = p_dtype.value
                elif isinstance(p_dtype, list) and p_dtype:
                    p_dtype = str(p_dtype[0])
                if p_name:
                    schema_props[str(p_name)] = str(p_dtype)

            # Extract distance metric from vector_index_config or vector_config
            vec_idx_cfg = getattr(cfg, "vector_index_config", None)
            if vec_idx_cfg and getattr(vec_idx_cfg, "distance_metric", None):
                dm = vec_idx_cfg.distance_metric
                distance_metric = dm.value if hasattr(dm, "value") else str(dm)
            elif getattr(cfg, "vector_config", None) and isinstance(
                cfg.vector_config, dict
            ):
                first_named = next(iter(cfg.vector_config.values()), None)
                if (
                    first_named
                    and getattr(first_named, "vector_index_config", None)
                    and getattr(
                        first_named.vector_index_config, "distance_metric", None
                    )
                ):
                    dm = first_named.vector_index_config.distance_metric
                    distance_metric = dm.value if hasattr(dm, "value") else str(dm)
            elif isinstance(index_config, dict):
                vic = index_config.get("vectorIndexConfig") or {}
                if vic.get("distance"):
                    distance_metric = str(vic["distance"])
        except Exception as e:
            tqdm.write(
                f"Warning: Could not read full config for class '{class_name}': {e}"
            )

        return schema_props, distance_metric, index_config

    def _save_multi_vectors_to_parquet(
        self,
        records_by_id: Dict[str, Dict[str, List[float]]],
        metadata: Dict[str, Dict[str, Any]],
        vector_columns: List[str],
        vectors_directory: str,
    ) -> int:
        if not records_by_id:
            return 0
        if len(vector_columns) == 1 and vector_columns[0] == "vector":
            single_vectors = {
                obj_id: vec_map.get("vector")
                for obj_id, vec_map in records_by_id.items()
            }
            return self.save_vectors_to_parquet(
                single_vectors, metadata, vectors_directory
            )

        rows = []
        for obj_id, vec_map in records_by_id.items():
            row: Dict[str, Any] = {ID_COLUMN: obj_id}
            for vec_col in vector_columns:
                row[vec_col] = vec_map.get(vec_col)
            meta = metadata.get(obj_id) or {}
            for k, v in meta.items():
                col_name = (
                    f"metadata_{k}"
                    if (k == ID_COLUMN or k in vector_columns)
                    else k
                )
                row[col_name] = v
            rows.append(row)

        df = pd.DataFrame.from_records(rows)
        parquet_file = os.path.join(vectors_directory, f"{self.file_ctr}.parquet")
        df.to_parquet(parquet_file)
        if not hasattr(self, "parquet_schema"):
            self.parquet_schema = pq.read_schema(parquet_file)
        else:
            self.parquet_schema = pa.unify_schemas(
                [self.parquet_schema, pq.read_schema(parquet_file)]
            )
        self.file_structure.append(parquet_file)
        self.file_ctr += 1
        return len(df)

    def get_data_for_class(self, class_name: str) -> List[NamespaceMeta]:
        collection = self.client.collections.get(class_name)
        vectors_directory = self.create_vec_dir(class_name)
        batch_size = int(self.args.get("batch_size") or DEFAULT_BATCH_SIZE)

        total_count = 0
        try:
            agg = collection.aggregate.over_all(total_count=True)
            total_count = int(getattr(agg, "total_count", 0) or 0)
        except Exception:
            total_count = 0

        (
            schema_props,
            distance_metric,
            index_config,
        ) = self._extract_collection_schema_and_metric(collection, class_name)

        records_by_id: Dict[str, Dict[str, List[float]]] = {}
        metadata: Dict[str, Dict[str, Any]] = {}
        vector_columns: List[str] = []
        vector_dims: Dict[str, int] = {}
        num_vectors_exported = 0

        iterator = collection.iterator(include_vector=True)
        pbar = tqdm(
            total=total_count if total_count > 0 else None,
            desc=f"Exporting {class_name}",
        )

        for item in iterator:
            obj_id = str(getattr(item, "uuid", None) or getattr(item, "id", ""))
            props = dict(getattr(item, "properties", None) or {})
            raw_vec = getattr(item, "vector", None)

            vec_map: Dict[str, List[float]] = {}
            if isinstance(raw_vec, dict):
                if list(raw_vec.keys()) == ["default"]:
                    vec_list = list(raw_vec["default"])
                    vec_map["vector"] = vec_list
                else:
                    for vec_name, vec_val in raw_vec.items():
                        if vec_val is not None:
                            vec_map[str(vec_name)] = list(vec_val)
            elif isinstance(raw_vec, (list, tuple)):
                vec_map["vector"] = list(raw_vec)

            for vec_col, vec_val in vec_map.items():
                if vec_col not in vector_columns:
                    vector_columns.append(vec_col)
                if vec_val and vec_col not in vector_dims:
                    vector_dims[vec_col] = len(vec_val)

            for prop_k, prop_v in props.items():
                if prop_k not in schema_props and prop_v is not None:
                    schema_props[prop_k] = type(prop_v).__name__

            records_by_id[obj_id] = vec_map
            metadata[obj_id] = props
            pbar.update(1)

            if (
                len(records_by_id) >= batch_size
                or (sys.getsizeof(records_by_id) + sys.getsizeof(metadata))
                > DISK_SPACE_LIMIT
            ):
                num_vectors_exported += self._save_multi_vectors_to_parquet(
                    records_by_id,
                    metadata,
                    vector_columns or ["vector"],
                    vectors_directory,
                )
                records_by_id = {}
                metadata = {}

        if records_by_id:
            num_vectors_exported += self._save_multi_vectors_to_parquet(
                records_by_id,
                metadata,
                vector_columns or ["vector"],
                vectors_directory,
            )

        pbar.close()

        if not vector_columns:
            vector_columns = ["vector"]

        primary_dim = vector_dims.get(vector_columns[0], 0)
        if total_count == 0:
            total_count = num_vectors_exported

        # Automatically generate Python class for the exported index
        self.exported_classes[class_name] = create_weaviate_index_class(
            class_name, schema_props, vector_columns=vector_columns
        )

        namespace_meta = self.get_namespace_meta(
            class_name,
            vectors_directory,
            total=total_count,
            num_vectors_exported=num_vectors_exported,
            dim=primary_dim,
            index_config=index_config,
            vector_columns=vector_columns,
            distance=distance_metric,
        )
        if len(vector_columns) > 1 and namespace_meta.model_map:
            for vec_col in vector_columns:
                if vec_col in namespace_meta.model_map and vec_col in vector_dims:
                    namespace_meta.model_map[vec_col]["dimensions"] = vector_dims[
                        vec_col
                    ]

        self.args["exported_count"] += num_vectors_exported
        return [namespace_meta]

    def get_data(self):
        index_names = self.get_index_names()
        index_metas: Dict[str, List[NamespaceMeta]] = {}
        for class_name in tqdm(index_names, desc="Fetching Weaviate classes"):
            index_metas[class_name] = self.get_data_for_class(class_name)

        self.file_structure.append(os.path.join(self.vdf_directory, "VDF_META.json"))
        internal_metadata = self.get_basic_vdf_meta(index_metas)
        meta_text = json.dumps(internal_metadata.model_dump(), indent=4)
        tqdm.write(meta_text)
        with open(os.path.join(self.vdf_directory, "VDF_META.json"), "w") as json_file:
            json_file.write(meta_text)
        return True
