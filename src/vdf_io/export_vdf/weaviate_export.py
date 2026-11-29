import pandas as pd
from tqdm import tqdm
import weaviate
from weaviate.classes.config import VectorDistances

from vdf_io.export_vdf.vdb_export_cls import ExportVDB
from vdf_io.names import DBNames
from vdf_io.util import set_arg_from_input, set_arg_from_password

WEAVIATE_DISTANCE_MAPPING = {
    VectorDistances.COSINE: "cosine",
    VectorDistances.DOT: "ip",
    VectorDistances.L2_SQUARED: "l2",
    VectorDistances.HAMMING: "hamming",
    VectorDistances.MANHATTAN: "manhattan",
}


class ExportWeaviate(ExportVDB):
    DB_NAME_SLUG = DBNames.WEAVIATE

    @classmethod
    def make_parser(cls, subparsers):
        parser_weaviate = subparsers.add_parser(
            cls.DB_NAME_SLUG, help="Export data from Weaviate"
        )

        parser_weaviate.add_argument("--url", type=str, help="URL of Weaviate instance")
        parser_weaviate.add_argument("--api_key", type=str, help="Weaviate API key")
        parser_weaviate.add_argument(
            "--classes", type=str, help="Classes to export (comma-separated)"
        )
        parser_weaviate.add_argument(
            "--batch_size", type=int, help="Batch size for export", default=10000
        )

    @classmethod
    def export_vdb(cls, args):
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
        weaviate_export = ExportWeaviate(args)
        set_arg_from_input(
            weaviate_export.args,
            "classes",
            "Enter the name of the classes to export (comma-separated, all will be exported by default): ",
            str,
        )
        weaviate_export.get_data()
        return weaviate_export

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
        self.all_classes = list(self.client.collections.list_all().keys())

    def get_index_names(self):
        if not self.args.get("classes"):
            return self.all_classes
        else:
            input_classes = [c.strip() for c in self.args["classes"].split(",")]
            valid_classes = [c for c in input_classes if c in self.all_classes]
            invalid_classes = set(input_classes) - set(self.all_classes)
            if invalid_classes:
                tqdm.write(
                    f"These classes are not present in the Weaviate instance: {invalid_classes}"
                )
            return valid_classes

    def get_data(self):
        index_names = self.get_index_names()
        for class_name in index_names:
            self.get_data_for_class(class_name)
        self.client.close()

    def get_data_for_class(self, class_name):
        if "namespaces" not in self.vdf_meta:
            self.vdf_meta["namespaces"] = {}
        collection = self.client.collections.get(class_name)
        col_config = collection.config.get()
        total_count = collection.aggregate.over_all(total_count=True).total_count
        tqdm.write(f"Exporting class '{class_name}' with {total_count} objects")

        # Determine vector columns and dimensions
        vector_columns = []
        if col_config.vector_config:
            for vec_name, vec_cfg in col_config.vector_config.items():
                vector_columns.append(vec_name)
        else:
            vector_columns.append("default")

        # Fetch one object to get dimensions
        sample_objs = list(collection.iterator(include_vector=True))
        if not sample_objs:
            tqdm.write(f"No objects found in class '{class_name}'. Skipping.")
            return

        sample_obj = sample_objs[0]
        dimensions = {}
        if isinstance(sample_obj.vector, dict):
            for vec_name, vec_val in sample_obj.vector.items():
                dimensions[vec_name] = len(vec_val)
        elif sample_obj.vector is not None:
            dimensions["default"] = len(sample_obj.vector)

        # Prepare metadata for this class
        for vec_name in vector_columns:
            namespace_name = (
                f"{class_name}_{vec_name}" if vec_name != "default" else class_name
            )

            weaviate_dist = None
            if col_config.vector_config and vec_name in col_config.vector_config:
                weaviate_dist = col_config.vector_config[
                    vec_name
                ].vector_index_config.distance_metric
            else:
                weaviate_dist = col_config.vector_index_config.distance_metric

            dist_metric = WEAVIATE_DISTANCE_MAPPING.get(weaviate_dist, "cosine")

            if namespace_name not in self.vdf_meta["namespaces"]:
                self.vdf_meta["namespaces"][namespace_name] = []

            self.vdf_meta["namespaces"][namespace_name].append(
                {
                    "namespace": namespace_name,
                    "index_name": class_name,
                    "total_vector_count": total_count,
                    "exported_vector_count": total_count,
                    "dimensions": dimensions.get(vec_name, 0),
                    "distance_metric": dist_metric,
                    "model_name": self.args.get("model_name"),
                    "vector_columns": [vec_name if vec_name != "default" else "vector"],
                    "data_path": namespace_name,
                }
            )

        # Export data
        objects_list = []
        pbar = tqdm(total=total_count, desc=f"Exporting {class_name}")

        for obj in collection.iterator(include_vector=True):
            row = {"id": str(obj.uuid)}
            row.update(obj.properties)

            if isinstance(obj.vector, dict):
                for vec_name, vec_val in obj.vector.items():
                    col_name = vec_name if vec_name != "default" else "vector"
                    row[col_name] = vec_val
            elif obj.vector is not None:
                row["vector"] = obj.vector

            objects_list.append(row)
            pbar.update(1)

            if len(objects_list) >= self.args.get("batch_size", 10000):
                df = pd.DataFrame(objects_list)
                for vec_name in vector_columns:
                    namespace_name = (
                        f"{class_name}_{vec_name}"
                        if vec_name != "default"
                        else class_name
                    )
                    self.save_vectors_to_parquet(
                        df,
                        namespace_name,
                        self.vdf_meta["namespaces"][namespace_name][-1],
                    )
                objects_list = []

        if objects_list:
            df = pd.DataFrame(objects_list)
            for vec_name in vector_columns:
                namespace_name = (
                    f"{class_name}_{vec_name}" if vec_name != "default" else class_name
                )
                self.save_vectors_to_parquet(
                    df, namespace_name, self.vdf_meta["namespaces"][namespace_name][-1]
                )

        pbar.close()
