"""Serve one live, local RWARE episode. No files or weights are sent to an external service."""
import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
import webbrowser

import torch
from warehouse_live import LiveWarehouse

ROOT = Path(__file__).resolve().parent
FIELDS = ('seed', 'env_id', 'step', 'deliveries', 'rate', 'rolling_rate', 'avg_latency', 'avg_speed', 'conflict_rate')
STATION_FIELDS = ('arrived', 'waiting', 'active', 'returned', 'returning', 'next_arrival_step', 'max_active')


def _csv_row(state):
    row = {key: state[key] for key in FIELDS}
    if 'station' in state:
        row.update((f'station_{key}', state['station'][key]) for key in STATION_FIELDS)
    return row


def create_server(config, port):
    torch.set_num_threads(1)
    sim = LiveWarehouse(config)
    state = sim.state()
    history = [_csv_row(state)]
    fields = tuple(history[0])
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # Do not flood the terminal with one HTTP request per displayed frame.

        def reply(self, status, kind, data, attachment=None):
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            if attachment:
                self.send_header('Content-Disposition', f'attachment; filename="{attachment}"')
            self.end_headers()
            try:
                self.wfile.write(data)
            except (ConnectionResetError, BrokenPipeError):
                pass

        def serve(self, post):
            nonlocal state
            local = f'127.0.0.1:{self.server.server_port}'
            if self.headers.get('Host') != local or (post and self.headers.get('Origin') not in (None, 'http://' + local)):
                return self.send_error(403)
            route = urlsplit(self.path).path
            if route == '/' and not post:
                return self.reply(200, 'text/html; charset=utf-8', (ROOT / 'warehouse_live.html').read_bytes())
            with lock:
                if route == '/api/reset' and post:
                    state = sim.reset()
                    history[:] = [_csv_row(state)]
                elif route == '/api/step' and post:
                    if not state['done']:
                        state = sim.step()
                        history.append(_csv_row(state))
                elif route == '/api/csv' and not post:
                    buf = StringIO(newline='')
                    writer = csv.DictWriter(buf, fieldnames=fields)
                    writer.writeheader(); writer.writerows(history)
                    return self.reply(200, 'text/csv; charset=utf-8', buf.getvalue().encode('utf-8-sig'), 'warehouse-episode.csv')
                elif route != '/api/state' or post:
                    return self.send_error(404)
                payload = json.dumps(state, allow_nan=False).encode()
            self.reply(200, 'application/json', payload)

        def do_GET(self):
            self.serve(False)

        def do_POST(self):
            self.serve(True)

    try:
        server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    except BaseException:
        sim.close()
        raise
    return server, sim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT.parent / 'configs/demo-mini.json')
    parser.add_argument('--port', type=int, default=0, help='0: select an available local port')
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    server, sim = create_server(args.config, args.port)
    url = f'http://127.0.0.1:{server.server_port}/'
    print(f'{url}  |  {args.config}  |  Ctrl+C to stop', flush=True)
    try:
        if not args.no_browser:
            webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        sim.close()


if __name__ == '__main__':
    main()
