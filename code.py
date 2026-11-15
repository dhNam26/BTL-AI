
import math

EMPTY, X, O = 0, 1, -1
WIN_SCORE = 1_000_000
LINE_SCORE = {0: 0, 1: 1, 2: 10, 3: 100, 4: 1000, 5: WIN_SCORE}
DIRS = [(0, 1), (1, 0), (1, 1), (1, -1)]


class Game:
    def __init__(self, n=9, k=5):
        self.n, self.k = n, k
        self.board = [[EMPTY] * n for _ in range(n)]
        self.history = []

    def inside(self, r, c):
        return 0 <= r < self.n and 0 <= c < self.n

    def place(self, r, c, p):
        self.board[r][c] = p
        self.history.append((r, c))

    def undo(self):
        r, c = self.history.pop()
        self.board[r][c] = EMPTY

    def full(self):
        return len(self.history) == self.n * self.n

    def check_win(self, r, c):
        p = self.board[r][c]
        if p == EMPTY:
            return False
        for dr, dc in DIRS:
            cnt = 1
            for s in (1, -1):
                rr, cc = r + s * dr, c + s * dc
                while self.inside(rr, cc) and self.board[rr][cc] == p:
                    cnt += 1
                    rr += s * dr
                    cc += s * dc
            if cnt >= self.k:
                return True
        return False

    def legal_moves(self, radius=1):
        if not self.history:
            return [(self.n // 2, self.n // 2)]
        cand = set()
        for r, c in self.history:
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    rr, cc = r + dr, c + dc
                    if self.inside(rr, cc) and self.board[rr][cc] == EMPTY:
                        cand.add((rr, cc))
        return list(cand)

    def potential(self, r, c, p):
        total = 0
        for dr, dc in DIRS:
            cnt = 1
            for s in (1, -1):
                rr, cc = r + s * dr, c + s * dc
                while self.inside(rr, cc) and self.board[rr][cc] == p:
                    cnt += 1
                    rr += s * dr
                    cc += s * dc
            total += 10 ** min(cnt, 5)
        return total

    def ordered_moves(self, me):
        opp = -me
        moves = self.legal_moves()
        moves.sort(key=lambda m: self.potential(*m, me) + self.potential(*m, opp), reverse=True)
        return moves

    
    def evaluate(self, me):
    
        opp, n, k, b = -me, self.n, self.k, self.board
        score = 0
        for r in range(n):
            for c in range(n):
                for dr, dc in DIRS:
                    if not self.inside(r + (k - 1) * dr, c + (k - 1) * dc):
                        continue
                    mine = theirs = 0
                    for i in range(k):
                        v = b[r + i * dr][c + i * dc]
                        if v == me:
                            mine += 1
                        elif v == opp:
                            theirs += 1
                    if mine and not theirs:
                        score += LINE_SCORE[mine]
                    elif theirs and not mine:
                        score -= LINE_SCORE[theirs]
        return score



def minimax(g, depth, maximizing, me, last, stats):
    stats["nodes"] += 1
    if g.check_win(*last):  # người vừa đi đã thắng
        return -(WIN_SCORE + depth) if maximizing else (WIN_SCORE + depth)
    if g.full():
        return 0
    if depth <= 0:
        return g.evaluate(me)

    player = me if maximizing else -me
    best = -math.inf if maximizing else math.inf
    for r, c in g.legal_moves():
        g.place(r, c, player)
        val = minimax(g, depth - 1, not maximizing, me, (r, c), stats)
        g.undo()
        best = max(best, val) if maximizing else min(best, val)
    return best


def alphabeta(g, depth, alpha, beta, maximizing, me, last, stats):
    stats["nodes"] += 1
    if g.check_win(*last):
        return -(WIN_SCORE + depth) if maximizing else (WIN_SCORE + depth)
    if g.full():
        return 0
    if depth <= 0:
        return g.evaluate(me)

    player = me if maximizing else -me
    if maximizing:
        best = -math.inf
        for r, c in g.ordered_moves(me):
            g.place(r, c, player)
            best = max(best, alphabeta(g, depth - 1, alpha, beta, False, me, (r, c), stats))
            g.undo()
            alpha = max(alpha, best)
            if alpha >= beta: 
                break
        return best
    best = math.inf
    for r, c in g.ordered_moves(me):
        g.place(r, c, player)
        best = min(best, alphabeta(g, depth - 1, alpha, beta, True, me, (r, c), stats))
        g.undo()
        beta = min(beta, best)
        if alpha >= beta: 
            break
    return best


def best_move(g, me, depth=3, use_ab=True):
    if depth < 1:
        raise ValueError("depth must be bigger than 0 (from 1)")
    if me not in (X, O):
        raise ValueError("'me' must be X or O")
    stats = {"nodes": 0}


    if g.full():
        return None, stats
    if g.history and g.check_win(*g.history[-1]):
        return None, stats
    
    opp = -me
    moves = g.ordered_moves(me)

    if not moves:
        return None, stats

    for p in (me, opp):
        for r, c in moves:
            g.place(r, c, p)
            win = g.check_win(r, c)
            g.undo()
            if win:
                return (r, c), stats

    best, best_val = moves[0], -math.inf
    alpha, beta = -math.inf, math.inf
    for r, c in moves:
        g.place(r, c, me)
        if use_ab:
            val = alphabeta(g, depth - 1, alpha, beta, False, me, (r, c), stats)
        else:
            val = minimax(g, depth - 1, False, me, (r, c), stats)
        g.undo()
        if val > best_val:
            best_val, best = val, (r, c)
        alpha = max(alpha, best_val)
    return best, stats


# test
# def show(g):
#     print("   " + " ".join(f"{c:2}" for c in range(g.n)))
#     for r in range(g.n):
#         print(f"{r:2} " + " ".join(f"{'.XO'[v]:>2}" for v in g.board[r]))


# def play(n=10, depth=3):
#     g = Game(n)
#     human, ai = X, O
#     turn = X
#     while True:
#         show(g)
#         if turn == human:
#             r, c = map(int, input("Nhập hàng cột (vd: 4 5): ").split())
#             if not g.inside(r, c) or g.board[r][c] != EMPTY:
#                 print("Ô không hợp lệ")
#                 continue
#         else:
#             (r, c), st = best_move(g, ai, depth)
#             print(f"AI đi ({r},{c}) - {st['nodes']} nút")
#         g.place(r, c, turn)
#         if g.check_win(r, c):
#             show(g)
#             print("Người chơi thắng!" if turn == human else "AI thắng!")
#             return
#         if g.full():
#             print("Hòa!")
#             return
#         turn = -turn


# def benchmark():
#     """So sánh số nút duyệt: minimax thuần vs alpha-beta (cùng depth, cùng thế cờ)."""
#     g = Game(10)
#     for (r, c, p) in [(4, 4, X), (5, 5, O), (4, 5, X), (5, 4, O), (4, 6, X)]:
#         g.place(r, c, p)
#     for d in (1, 2, 3):
#         m1, s1 = best_move(g, O, d, use_ab=False)
#         m2, s2 = best_move(g, O, d, use_ab=True)
#         print(f"depth={d}: minimax {m1} {s1['nodes']} nút | alpha-beta {m2} {s2['nodes']} nút")


# if __name__ == "__main__":
#     benchmark()
#     # play()  # bỏ comment để chơi với AI