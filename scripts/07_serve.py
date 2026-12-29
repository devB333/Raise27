"""Phase 2: serve the live context tree GUI (FastAPI + WebSocket)."""

import _bootstrap  # noqa: F401

import uvicorn

from halluprobe.config import base_parser, load_config, set_seed
from halluprobe.server import create_app
from halluprobe.wrapper import ProbedModel


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--host", help="override server.host")
    parser.add_argument("--port", type=int, help="override server.port")
    parser.add_argument("--checkpoint", help="override probe.checkpoint")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    probed = ProbedModel.from_config(cfg, args.checkpoint)  # load the model before accepting requests
    host, port = args.host or cfg["server"]["host"], args.port or cfg["server"]["port"]
    print(f"Model {probed.model_name}; probe at layer {probed.layer}, pooling '{probed.pooling}', threshold {probed.threshold:.3f}")
    print(f"Context tree GUI: http://{host}:{port}", flush=True)
    uvicorn.run(create_app(cfg, probed), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
