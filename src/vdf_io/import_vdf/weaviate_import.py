import os
import uuid
from tqdm import tqdm
import weaviate
from weaviate.classes.config import Property, DataType, Configure, VectorDistances
import pandas as pd

from vdf_io.import_vdf.vdf_import_cls import ImportVDB
from vdf_io.names import DBNames
from vdf_io.util import set_arg_from_input, set_arg_from_password

VDF_DISTANCE_MAPPING = {
    "cosine": VectorDistances.COSINE,
    "l2": VectorDistances.L2_SQUARED,
    "ip": VectorDistances.DOT,
    "hamming": VectorDistances.HAMMING,
    "manhattan": VectorDistances.MANHATTAN,
}


class ImportWeaviate(ImportVDB):
    DB_NAME_SLUG = DBNames.WEAVIATE

    @classmethod
    def make_parser(cls, subparsers):
        parser_weaviate = subparsers.add_parser(
            cls.DB_NAME_SLUG, help="Import data to Weaviate"
        )
        parser_weaviate.add_argument("--url", type=str, help="URL of Weaviate instance")
        parser_weaviate.add_argument("--api_key", type=str, help="Weaviate API key")
        parser_weaviate.add_argument(
            "--batch_size", type=int, help="Batch size for import", default=100
        )

    @classmethod
    def import_vdb(cls, args):
        set_arg_from_input(
            args,
            "url",
            "Enter the URL of Weaviate instance: ",
            str,
        )
        set_arg_from_password(
            args,
            "api_key",
            "Enter the Weaviate API key (leave blank if not needed): ",
            "WEAVIATE_API_KEY",
        )
        set_arg_from_input(
            args,
            "batch_size",
            "Enter the batch size for import: ",
            int,
        )
        import_obj = ImportWeaviate(args)
        import_obj.upsert_data()
        return import_obj

    def __init__(self, args):
        super().__init__(args)
        url = self.args.get("url")
        api_key = self.args.get("api_key")
        auth_config = None
        if api_key:
            auth_config = weaviate.auth.AuthApiKey(api_key)

        if url.startswith("http://"):
            host = url.replace("http://", "")
            if ":" in host:
                host_parts = host.split(":")
                self.client = weaviate.WeaviateClient(
                    connection_params=weaviate.connect.ConnectionParams.from_params(
                        http_host=host_parts[0],
                        http_port=int(host_parts[1]),
                        http_secure=False,
                        grpc_host=host_parts[0],
                        grpc_port=50051,
                        grpc_secure=False,
                    ),
                    auth_client_secret=auth_config,
                    skip_init_checks=True,
                )
            else:
                self.client = weaviate.connect_to_local(
                    host=host, auth_credentials=auth_config, skip_init_checks=True
                )
        else:
            self.client = weaviate.connect_to_weaviate_cloud(
                cluster_url=url,
                auth_credentials=auth_config,
                skip_init_checks=True,
            )
        self.client.connect()

    def upsert_data(self):
        for namespace, index_meta in self.vdf_meta["namespaces"].items():
            for index_entry in index_meta:
                class_name = index_entry["index_name"]
                if not class_name[0].isupper():
                    class_name = class_name[0].upper() + class_name[1:]

                if self.client.collections.exists(class_name):
                    collection = self.client.collections.get(class_name)
                else:
                    collection = self.create_collection(class_name, index_entry)

                self.import_to_collection(collection, index_entry)

    def create_collection(self, class_name, index_entry):
        data_path = os.path.join(self.args["dir"], index_entry["data_path"])
        parquet_files = [f for f in os.listdir(data_path) if f.endswith(".parquet")]
        if not parquet_files:
            raise Exception(f"No parquet files found in {data_path}")

        df_sample = pd.read_parquet(
            os.path.join(data_path, parquet_files[0]), engine="pyarrow"
        ).head(1)

        properties = []
        vector_columns = index_entry.get("vector_columns", ["vector"])

        for col in df_sample.columns:
            if col == "id" or col in vector_columns:
                continue

            dtype = df_sample[col].dtype
            weaviate_type = DataType.TEXT
            if pd.api.types.is_integer_dtype(dtype):
                weaviate_type = DataType.INT
            elif pd.api.types.is_float_dtype(dtype):
                weaviate_type = DataType.NUMBER
            elif pd.api.types.is_bool_dtype(dtype):
                weaviate_type = DataType.BOOL

            properties.append(Property(name=col, data_type=weaviate_type))

        dist_metric = VDF_DISTANCE_MAPPING.get(
            index_entry.get("distance_metric", "cosine"), VectorDistances.COSINE
        )

        vector_config = {}
        if len(vector_columns) > 1 or (
            len(vector_columns) == 1 and vector_columns[0] != "vector"
        ):
            for vc in vector_columns:
                vector_config[vc] = Configure.NamedVectors.none(
                    name=vc, distance_metric=dist_metric
                )
            self.client.collections.create(
                name=class_name, properties=properties, vector_config=vector_config
            )
        else:
            self.client.collections.create(
                name=class_name,
                properties=properties,
                vectorizer_config=Configure.Vectorizer.none(),
                vector_index_config=Configure.VectorIndex.hnsw(
                    distance_metric=dist_metric
                ),
            )

        return self.client.collections.get(class_name)

    def import_to_collection(self, collection, index_entry):
        data_path = os.path.join(self.args["dir"], index_entry["data_path"])
        parquet_files = [f for f in os.listdir(data_path) if f.endswith(".parquet")]

        vector_columns = index_entry.get("vector_columns", ["vector"])

        for file in tqdm(parquet_files, desc=f"Importing {index_entry['index_name']}"):
            file_path = os.path.join(data_path, file)
            df = pd.read_parquet(file_path, engine="pyarrow")

            with collection.batch.dynamic() as batch:
                for _, row in df.iterrows():
                    properties = row.drop(["id"] + vector_columns).to_dict()
                    properties = {k: v for k, v in properties.items() if pd.notna(v)}

                    vector = None
                    if len(vector_columns) == 1 and vector_columns[0] == "vector":
                        vector = (
                            row["vector"].tolist()
                            if hasattr(row["vector"], "tolist")
                            else row["vector"]
                        )
                    else:
                        vector = {}
                        for vc in vector_columns:
                            if vc in row and row[vc] is not None:
                                vector[vc] = (
                                    row[vc].tolist()
                                    if hasattr(row[vc], "tolist")
                                    else row[vc]
                                )

                    obj_id = row["id"]
                    try:
                        uuid.UUID(str(obj_id))
                    except ValueError:
                        obj_id = uuid.uuid5(uuid.NAMESPACE_DNS, str(obj_id))

                    batch.add_object(properties=properties, vector=vector, uuid=obj_id)

            if collection.batch.failed_objects:
                for failed in collection.batch.failed_objects:
                    print(
                        f"Failed to import object {failed.object_.uuid}: {failed.message}"
                    )

    def cleanup(self):
        self.client.close()
