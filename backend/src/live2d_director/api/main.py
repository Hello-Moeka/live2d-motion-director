"""Live2D Motion Director 本地 Web API 启动入口。"""

from __future__ import annotations

import argparse
import os

import uvicorn

from live2d_director.api.app import create_app

app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="启动 Live2D Motion Director FastAPI 服务")
    parser.add_argument("--host", default=os.getenv("LIVE2D_DIRECTOR_API_HOST", "127.0.0.1"))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("LIVE2D_DIRECTOR_API_PORT", "8000")),
    )
    parser.add_argument("--reload", action="store_true", help="开发模式自动热重载")
    args = parser.parse_args()

    uvicorn.run(
        "live2d_director.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
