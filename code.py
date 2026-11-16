import argparse
import json
import math
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tictactoe_ai import (X, O, AlphaBetaPlayer, Game, HybridPlayer, MCTSPlayer,
                          RandomPlayer, play_game, vn)

HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------
# /api/move : chọn nước đi cho máy
# ----------------------------------------------------------------------
def api_move(d):
    n, k = int(d["n"]), int(d["k"])
    g = Game(n, k)
    g.board = [int(v) for v in d["board"]]          # trạng thái bàn cờ từ trình duyệt
    g.turn = int(d["turn"])                         # lượt của máy (X=1 hoặc O=-1)
    g.moves_made = sum(1 for v in g.board if v != 0)
    if len(g.board) != n * n or g.moves_made >= n * n:
        raise ValueError("Bàn cờ không hợp lệ hoặc đã hết ô trống")

    algo = d["algo"]
    depth = int(d.get("depth", 2))
    iters = int(d.get("iters", 2000))
    c = float(d.get("c", math.sqrt(2)))
    margin = float(d.get("margin", 0))

    t0 = time.perf_counter()
    if algo == "ab":
        dep = None if n == 3 else depth             # bàn 3x3: duyệt toàn bộ cây
        p = AlphaBetaPlayer(dep)
        move = p.choose(g)
        where = "toàn bộ cây" if dep is None else f"độ sâu {dep}"
        info = f"Alpha-beta, {where}: {vn(p.nodes)} nút"
    elif algo == "mcts":
        move = MCTSPlayer(iters, c).choose(g)
        info = f"MCTS + UCT: {vn(iters)} vòng lặp"
    else:
        p = HybridPlayer(depth, iters, c, margin=margin)
        move = p.choose(g)
        info = p.note
    return {"move": move, "info": info, "ms": round((time.perf_counter() - t0) * 1000)}


# ----------------------------------------------------------------------
# /api/game : chơi trọn một ván 3x3 để kiểm chứng "không thua"
# ----------------------------------------------------------------------
def api_game(d):
    it = int(d.get("iters", 1000))
    c = float(d.get("c", math.sqrt(2)))
    first = bool(d.get("first", True))              # thuật toán đang kiểm chứng đi trước?
    who, opp_name = d["test"].split("_")            # ví dụ "mcts_random", "hybrid_ab"

    me = MCTSPlayer(it, c) if who == "mcts" else HybridPlayer(2, it, c)
    opp = {"random": RandomPlayer,
           "ab": AlphaBetaPlayer,                   # Alpha-beta toàn bộ cây = đối thủ hoàn hảo
           "mcts": lambda: MCTSPlayer(it, c)}[opp_name]()

    px, po = (me, opp) if first else (opp, me)
    winner = play_game(px, po, 3, 3)
    mine = X if first else O
    return {"result": "d" if winner == 0 else ("w" if winner == mine else "l")}


ROUTES = {"/api/move": api_move, "/api/game": api_game}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0] in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        else:
            self._send(404, b"Not found", "text/plain")

    def do_POST(self):
        fn = ROUTES.get(self.path)
        if fn is None:
            return self._send(404, b'{"error":"not found"}', "application/json")
        try:
            size = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(size) or b"{}")
            out, code = fn(data), 200
        except Exception as e:                      # trả lỗi về cho giao diện hiển thị
            out, code = {"error": str(e)}, 400
        self._send(code, json.dumps(out).encode("utf-8"), "application/json; charset=utf-8")

    def log_message(self, fmt, *args):              # tắt log từng request cho gọn
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://localhost:{a.port}"
    print(f"Server đang chạy tại {url}  (nhấn Ctrl+C để dừng)")
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng server.")
