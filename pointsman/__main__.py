import logging

from aiohttp import web

from .config import parse
from .server import make_app


def main():
    cfg = parse()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    print(f"Pointsman on http://{cfg.host}:{cfg.port} with {len(cfg.nodes)} node(s)")
    # handler_cancellation: a client that disconnects cancels the upstream request too
    web.run_app(make_app(cfg), host=cfg.host, port=cfg.port, print=None, handler_cancellation=True)


if __name__ == "__main__":
    main()
