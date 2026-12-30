import argparse

import uvicorn
from starlette.middleware.trustedhost import TrustedHostMiddleware

from utils.api import app


def main():
    parser = argparse.ArgumentParser(description="Smart Traffic Analyzer")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 opens it to the network; there is no login")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.host in ("127.0.0.1", "localhost"):
        # Stops DNS rebinding: a foreign domain pointed at this machine is refused.
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=False,
                timeout_graceful_shutdown=2)


if __name__ == '__main__':
    main()
