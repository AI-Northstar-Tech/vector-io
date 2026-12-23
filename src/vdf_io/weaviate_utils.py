from urllib.parse import urlparse

from vdf_io.util import set_arg_from_input, set_arg_from_password


def add_connection_options(parser):
    parser.add_argument("--url", help="Local HTTP URL or Weaviate Cloud HTTPS URL")
    parser.add_argument("--api_key", help="Weaviate API key")


def connect(args):
    import weaviate
    from weaviate.classes.init import Auth

    set_arg_from_input(
        args,
        "url",
        "Weaviate URL [http://localhost:8080]: ",
        default_value="http://localhost:8080",
    )
    url = urlparse(args["url"])
    if not url.hostname or url.scheme not in ("http", "https"):
        raise ValueError("Expected an HTTP or HTTPS Weaviate URL")
    if url.scheme == "https":
        if args.get("api_key") is None:
            set_arg_from_password(
                args, "api_key", "Weaviate API key: ", "WEAVIATE_API_KEY"
            )
        return weaviate.connect_to_weaviate_cloud(
            cluster_url=args["url"], auth_credentials=Auth.api_key(args["api_key"])
        )
    return weaviate.connect_to_local(
        host=url.hostname,
        port=url.port or 8080,
        auth_credentials=Auth.api_key(args["api_key"]) if args.get("api_key") else None,
    )
