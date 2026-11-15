import math

X, EMPTY, O = 1, 0, -1
WIN_SCORE = 1_000_000
LINE_SCORE = {0: 0, 1: 1, 2: 10, 3: 100, 4: 1000, 5: WIN_SCORE}
DIRECTIONS = [(1, 1), (1, -1), (0, 1), (1, 0)]

class Game:
    def __init__(self, n=9, k=5):
        self.n = n
        self.k = k
        self.board = [[EMPTY]*n for _ in range(n)]
        self.history = []

    def inside(self, r, c):
        return 0 <= r < self.n and 0 <= c < self.n

    def place(self, r ,c, p):
        self.board[r][c] = p
        self.history.append((r, c))

    def undo(self):
        r, c = self.history.pop()
        self.board[r][c] = EMPTY

    def full(self):
        return len(self.history) == self.n * self.n

    def check_win(self, r, c):
        p = self.board[r][c]
        for dr, dc in DIRECTIONS:
            cnt = 1
            for s in (1, -1):
                rr, cc = r + s*dr, c + s*dc
                while self.inside(rr, cc) and self.board[rr][cc] == p:
                    cnt += 1
                    rr += s*dr
                    cc += s*dc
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
        for dr, dc in DIRECTIONS:
            cnt += 1
            for s in (1, -1):
                rr, cc = r + s*dr, c + s*dc
                while self.inside(rr, cc) and self.board[rr][cc] == p:
                    cnt += 1
                    rr += s*dr
                    cc += s*dc
            total += 10**min(cnt, 5)
        return total

    def ordered_moves(self, me):
        opp = -me
        moves = self.legal_moves()
        moves.sort(key=lambda m: self.potential(*m, me) + self.potential(*m, opp), reverse=True)
        return moves
    
    # hàm lượng giá, đánh giá 
    def evaluate(self, me):
        opp, n, k, b = -me, self.n, self.k, self.board
        score = 0
        for r in range(n):
            for c in range(n):
                for dr, dc in DIRECTIONS:
                    if not self.inside(r + (k - 1) * dr, c + (k - 1) * dc):
                        continue
                    mine = theirs = 0
                    for i in range(k):
                        v = b[r + i*dr][c + i*dc]
                        if v == me:
                            mine += 1
                        elif v == opp:
                            theirs += 1
                    if mine and not theirs:
                        score += LINE_SCORE[their]
        return score

    def minimax(g, depth, maximizing, me, last, stats):
        stats["nodes"] += 1
        if g.check_win(*last):
            return -(WIN_SCORE + depth) if maximizing else (WIN_SCORE + depth)
        if g.full():
            return 0
        if depth == 0:
            return g.evaluate(me)

        player = me if maximizing else -me
        best = -math.inf if maximizingg else math.inf 

        for r, c in g.legal_moves():
            g.place(r, c, player)
            value = minimax(g, depth - 1, not maximizing, me, (r,c), stats)
            g.undo()
            best = max(best, value) if maximizing else min(best, value)
        return best


    def alpha_beta(g, depth, alpha, beta, maximizing, me, last, stats):
        stats["nodes"] += 1
        if g.check_win(*last):
            return -(WIN_SCORE + depth) if maximizing else (WIN_SCORE + depth)
        if g.full():
            return 0
        if depth == 0:
            return g.evaluate(me)

        player = me if maximizing else -me
        if maximizing:
            best = -math.inf
            for r, c in g.ordered_moves(me):
                g.place(r, c, player)
                best = max(best, alpha_beta(g, depth - 1, alpha, beta, False, me, (r, c), stats))
                g.undo()
                alpha = max(alpha, best)

                if alpha >= beta:
                    break
            return best
        best = math.inf
        for r, c in g.ordered_moves(me):
            g.place(r, c, player)
            best = min(best, alpha_beta(g, depth - 1, alpha, beta, True, me, (r, c), stats))
            g.undo()
            beta = min(beta, best)

            if alpha >= beta:
                break
        return best



    def best_move(g, me, depth=4, use_alphabeta=true):
        stats = {"nodes": 0}
        opp = -me
        moves = g.ordered_moves(me)

        for p in (me, opp):
            for r, c in moves:
                g.place(r, c, p)
                win = g.check_win(r, c)
                g.undo()
                if win:
                    return (r, c), stats
        best, best_value = moves[0], -math.inf
        alpha, beta = -math.inf, math.inf
        for r, c in moves:
            g.place(r, c, me)
            if use_ab:
                value = alpha_beta(g, depth - 1, alpha, beta, False, me, (r, c), stats)
            else:
                value = minimax(g, depth - 1, False, me, (r, c), me, stats)
            g.undo()

            if value > best_value:
                best_value, best = value, (r, c)
            alpha = max(alpha, best_value)
        return best, stats