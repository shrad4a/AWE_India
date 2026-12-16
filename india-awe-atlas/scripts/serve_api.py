import os

from awe_atlas.dashboard import api, data


def main():
    ready, missing = data.ready()
    if not ready:
        raise SystemExit(f"Dashboard data missing: {missing}")

    port = int(os.environ.get("PORT", "10000"))

    # Bind to all network interfaces for cloud hosting.
    # Do not preload the large GIS dataset before opening the port.
    server = api.make_server(port=port, host="0.0.0.0")

    print(f"India AWE Atlas API listening on 0.0.0.0:{port}", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Server stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()