"""Native desktop window backed by a temporary loopback Web server."""

import inspect
from pathlib import Path
import socket
import sys
import threading
import time

from .web import create_app


def run_desktop(config_path=None, workspace_dir=None, *, port=0,
                webview_module=None, server_factory=None) -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server = None
    thread = None
    try:
        sock.bind(("127.0.0.1", port))
        bound_port = sock.getsockname()[1]
        app = create_app(config_path, workspace_dir)
        if server_factory is None:
            import uvicorn

            server = uvicorn.Server(uvicorn.Config(
                app, host="127.0.0.1", port=bound_port, log_level="warning",
                log_config=None, access_log=False))
        else:
            server = server_factory(app, sock)

        def serve():
            try:
                server.run(sockets=[sock])
            except Exception:
                # Report a stable code on the caller thread, without leaking paths.
                return

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started:
            if not thread.is_alive() or time.monotonic() >= deadline:
                raise ValueError("ERR_DESKTOP_SERVER")
            time.sleep(0.01)

        if webview_module is None:
            try:
                import webview as webview_module
            except ImportError:
                raise ValueError("ERR_DESKTOP_DEPENDENCY") from None
        if sys.platform == "win32":
            try:
                import ctypes

                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Verist.Desktop.App")
            except Exception:
                pass
        icon_path = Path(__file__).with_name("static") / "verist.ico"
        webview_module.create_window(
            "Verist — 零剧透双语校对控制台", f"http://127.0.0.1:{bound_port}/",
            width=1280, height=840, min_size=(900, 620))
        if "icon" in inspect.signature(webview_module.start).parameters and icon_path.is_file():
            webview_module.start(icon=str(icon_path))
        else:
            webview_module.start()
        return bound_port
    finally:
        if server is not None:
            server.should_exit = True
        try:
            if thread is not None and thread.ident is not None:
                thread.join(timeout=5)
        finally:
            sock.close()
