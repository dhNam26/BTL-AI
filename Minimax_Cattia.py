import math
import random
import time
from typing import List, Tuple, Optional, Dict

# Ký hiệu trên bàn cờ
EMPTY = "."
HUMAN = "X"  # Người chơi (Minimizing player)
AI = "O"     # Máy (Maximizing player)

# Bảng trọng số vị trí ưu tiên khu vực trung tâm bàn cờ 9x9
CENTER_WEIGHTS = [
    [1, 2, 3, 2, 1],
    [2, 4, 6, 4, 2],
    [3, 6, 9, 6, 3],
    [2, 4, 6, 4, 2],
    [1, 2, 3, 2, 1],
]


class TicTacToe9x9AI:
    def __init__(self, board_size: int = 9, win_length: int = 5):
        self.deadline = math.inf
        self.size = board_size
        self.center_weights = [[12-abs(r-board_size//2)-abs(c-board_size//2) for c in range(board_size)] for r in range(board_size)]
        self.win_length = win_length
        self.nodes_visited = 0
        self.pruned_branches = 0
        self.windows = self._generate_windows(win_length)
        self.lines_5 = self._generate_windows(5) if board_size == 5 else []
        self.windows_by_cell = [[[] for _ in range(board_size)] for _ in range(board_size)]
        self.lines_5_by_cell = [[[] for _ in range(board_size)] for _ in range(board_size)]
        for window in self.windows:
            for r, c in window:
                self.windows_by_cell[r][c].append(window)
        for line in self.lines_5:
            for r, c in line:
                self.lines_5_by_cell[r][c].append(line)
        rng = random.Random(0)
        self.zobrist_table = [
            [[rng.getrandbits(64) for _ in range(2)] for _ in range(board_size)]
            for _ in range(board_size)
        ]
        self.side_to_move_hash = rng.getrandbits(64)
        # hash -> (searched depth, score, node type: Exact/Alpha/Beta)
        self.transposition_table: Dict[int, Tuple[int, int, str]] = {}

    def _hash_board(self, board: List[List[str]], is_maximizing: bool) -> int:
        """Tạo khóa Zobrist 64-bit cho bàn cờ và bên đang tới lượt."""
        board_hash = self.side_to_move_hash if is_maximizing else 0
        piece_indices = {HUMAN: 0, AI: 1}
        for r in range(self.size):
            for c in range(self.size):
                piece_index = piece_indices.get(board[r][c])
                if piece_index is not None:
                    board_hash ^= self.zobrist_table[r][c][piece_index]
        return board_hash

    def _generate_windows(self, length: int) -> List[List[Tuple[int, int]]]:
        """Tạo danh sách tất cả các cửa sổ (ngang, dọc, chéo) có độ dài `length`."""
        windows = []
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for r in range(self.size):
            for c in range(self.size):
                for dr, dc in directions:
                    end_r = r + (length - 1) * dr
                    end_c = c + (length - 1) * dc
                    if 0 <= end_r < self.size and 0 <= end_c < self.size:
                        window = [(r + i * dr, c + i * dc) for i in range(length)]
                        windows.append(window)
        return windows

    def check_winner(
        self,
        board: List[List[str]],
        last_move: Optional[Tuple[int, int]] = None,
    ) -> Optional[str]:
        """Kiểm tra người thắng; nếu có ``last_move`` thì chỉ quét các đường qua ô đó."""
        if last_move is not None:
            r, c = last_move
            player = board[r][c]
            if player == EMPTY:
                return None

            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                count = 1
                for sign in (-1, 1):
                    nr, nc = r + sign * dr, c + sign * dc
                    while (
                        0 <= nr < self.size
                        and 0 <= nc < self.size
                        and board[nr][nc] == player
                    ):
                        count += 1
                        nr += sign * dr
                        nc += sign * dc

                if count >= self.win_length:
                    return player

            # Kiểm tra theo nước đi không cần quét toàn bàn để xác định DRAW.
            return None

        for window in self.windows:
            first = board[window[0][0]][window[0][1]]
            if first != EMPTY and all(board[r][c] == first for r, c in window):
                return first

        if all(board[r][c] != EMPTY for r in range(self.size) for c in range(self.size)):
            return "DRAW"
        return None

    def _window_score(self, board: List[List[str]], window: List[Tuple[int, int]]) -> int:
        weights = {0: 0, 1: 10, 2: 120, 3: 1800, 4: 25000, 5: 500000}
        ai_count = sum(board[r][c] == AI for r, c in window)
        human_count = sum(board[r][c] == HUMAN for r, c in window)
        if ai_count > 0 and human_count == 0:
            return weights.get(ai_count, 0)
        if human_count > 0 and ai_count == 0:
            return -int(weights.get(human_count, 0) * 1.15)
        return 0

    def _open_line_score(self, board: List[List[str]], line: List[Tuple[int, int]]) -> int:
        cells = [board[r][c] for r, c in line]
        if cells[0] != EMPTY or cells[4] != EMPTY:
            return 0
        middle = cells[1:4]
        if middle.count(AI) == 3:
            return 50000
        if middle.count(HUMAN) == 3:
            return -60000
        if middle.count(AI) == 2 and middle.count(EMPTY) == 1:
            return 800
        if middle.count(HUMAN) == 2 and middle.count(EMPTY) == 1:
            return -950
        return 0

    def _heuristic_score(self, board: List[List[str]]) -> int:
        score = sum(self._window_score(board, window) for window in self.windows)
        if self.win_length == 4:
            score += sum(self._open_line_score(board, line) for line in self.lines_5)
        for r in range(self.size):
            for c in range(self.size):
                if board[r][c] == AI:
                    score += self.center_weights[r][c]
                elif board[r][c] == HUMAN:
                    score -= self.center_weights[r][c]
        return score

    def _move_score_delta(self, board: List[List[str]], r: int, c: int, player: str) -> int:
        affected_windows = self.windows_by_cell[r][c]
        before = sum(self._window_score(board, window) for window in affected_windows)
        affected_lines = self.lines_5_by_cell[r][c] if self.win_length == 4 else []
        before += sum(self._open_line_score(board, line) for line in affected_lines)

        board[r][c] = player
        after = sum(self._window_score(board, window) for window in affected_windows)
        after += sum(self._open_line_score(board, line) for line in affected_lines)
        center_delta = self.center_weights[r][c] * (1 if player == AI else -1)
        return after - before + center_delta

    def _terminal_score(self, winner: Optional[str], depth: int) -> int:
        if winner == AI:
            return 1_000_000 + depth * 1000
        if winner == HUMAN:
            return -1_000_000 - depth * 1000
        return 0

    def evaluate_board(self, board: List[List[str]], depth: int = 0) -> int:
        """Tính lại điểm heuristics đầy đủ (dùng để khởi tạo điểm bàn cờ)."""
        winner = self.check_winner(board)
        if winner is not None:
            return self._terminal_score(winner, depth)
        return self._heuristic_score(board)

    def _creates_immediate_win(self, board: List[List[str]], r: int, c: int, player: str) -> bool:
        """Kiểm tra nhanh xem đánh vào (r, c) có giúp `player` thắng ngay lập tức không."""
        board[r][c] = player
        won = self.check_winner(board, (r, c)) == player
        board[r][c] = EMPTY
        return won

    def get_ordered_moves(self, board: List[List[str]], current_player: str) -> List[Tuple[int, int]]:
        """
        Sắp xếp nước đi (Move Ordering) để tối đa hóa hiệu quả cắt tỉa Alpha-Beta:
        1. Nước đi thắng ngay lập tức (+100,000)
        2. Nước đi chặn đối thủ thắng ngay (+50,000)
        3. Ô kề cận các quân cờ đã đánh (+40 mỗi quân lân cận)
        4. Ô gần trung tâm bàn cờ
        """
        opponent = HUMAN if current_player == AI else AI
        move_Candidates = []
        occupied = [(r,c) for r in range(self.size) for c in range(self.size) if board[r][c] != EMPTY]

        for r in range(self.size):
            for c in range(self.size):
                if board[r][c] != EMPTY:
                    continue

                if occupied and not any(max(abs(r-rr),abs(c-cc)) <= 2 for rr,cc in occupied):
                    continue
                priority = self.center_weights[r][c]

                # Kiểm tra thắng ngay hoặc chặn thắng ngay
                if self._creates_immediate_win(board, r, c, current_player):
                    priority += 100_000
                elif self._creates_immediate_win(board, r, c, opponent):
                    priority += 50_000

                # Cộng điểm nếu nằm sát các quân đã đánh trong bán kính 1 ô
                neighbors = 0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.size and 0 <= nc < self.size and board[nr][nc] != EMPTY:
                            neighbors += 1
                priority += neighbors * 40

                move_Candidates.append((priority, r, c))

        # Sắp xếp giảm dần theo điểm ưu tiên
        move_Candidates.sort(key=lambda x: x[0], reverse=True)
        wins = [m for m in move_Candidates if m[0] >= 100000]
        blocks = [m for m in move_Candidates if 50000 <= m[0] < 100000]
        return [(r,c) for _,r,c in (wins or blocks or move_Candidates[:12])]

    def minimax(
        self,
        board: List[List[str]],
        depth: int,
        alpha: float,
        beta: float,
        is_maximizing: bool,
        current_score: int,
        use_alpha_beta: bool = True,
    ) -> int:
        """Thuật toán Minimax kết hợp Cắt tỉa Alpha-Beta."""
        self.nodes_visited += 1
        if time.perf_counter() > self.deadline:
            return current_score

        alpha_original = alpha
        beta_original = beta
        board_hash = self._hash_board(board, is_maximizing)
        cached = self.transposition_table.get(board_hash)
        if cached is not None:
            cached_depth, cached_score, node_type = cached
            if cached_depth >= depth:
                if node_type == "Exact":
                    return cached_score
                if use_alpha_beta:
                    if node_type == "Alpha":
                        alpha = max(alpha, cached_score)
                    elif node_type == "Beta":
                        beta = min(beta, cached_score)
                    if alpha >= beta:
                        return cached_score

        # Điều kiện dừng: có người thắng/hòa hoặc chạm độ sâu giới hạn
        winner = self.check_winner(board)
        if winner is not None:
            score = self._terminal_score(winner, depth)
            self.transposition_table[board_hash] = (depth, score, "Exact")
            return score
        if depth == 0:
            self.transposition_table[board_hash] = (depth, current_score, "Exact")
            return current_score

        current_player = AI if is_maximizing else HUMAN
        moves = self.get_ordered_moves(board, current_player)

        if is_maximizing:
            max_eval = -math.inf
            for r, c in moves:
                next_score = current_score + self._move_score_delta(board, r, c, AI)
                eval_score = self.minimax(
                    board, depth - 1, alpha, beta, False, next_score, use_alpha_beta
                )
                board[r][c] = EMPTY

                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)

                if use_alpha_beta and beta <= alpha:
                    self.pruned_branches += 1
                    break  # Cắt tỉa nhánh Beta
            score = int(max_eval)
        else:
            min_eval = math.inf
            for r, c in moves:
                next_score = current_score + self._move_score_delta(board, r, c, HUMAN)
                eval_score = self.minimax(
                    board, depth - 1, alpha, beta, True, next_score, use_alpha_beta
                )
                board[r][c] = EMPTY

                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)

                if use_alpha_beta and beta <= alpha:
                    self.pruned_branches += 1
                    break  # Cắt tỉa nhánh Alpha
            score = int(min_eval)

        if score <= alpha_original:
            node_type = "Beta"  # Upper bound
        elif score >= beta_original:
            node_type = "Alpha"  # Lower bound
        else:
            node_type = "Exact"

        previous = self.transposition_table.get(board_hash)
        if previous is None or depth >= previous[0]:
            self.transposition_table[board_hash] = (depth, score, node_type)
        return score

    def find_best_move(
        self,
        board: List[List[str]],
        use_alpha_beta: bool = True,
    ) -> Tuple[Optional[Tuple[int, int]], Dict]:
        """Tìm nước đi tối ưu nhất cho AI kèm thống kê thuật toán."""
        self.nodes_visited = 0
        self.pruned_branches = 0
        start_time = time.perf_counter()
        self.deadline = start_time + 1.0

        moves = self.get_ordered_moves(board, AI)
        current_score = self._heuristic_score(board)
        best_move = moves[0] if moves else None
        best_score = -math.inf
        move_evaluations = {}

        for d in range(1, 5):
            iteration_best_move = best_move
            iteration_best_score = -math.inf
            iteration_evaluations = {}
            alpha = -math.inf
            beta = math.inf

            for r, c in moves:
                if time.perf_counter() > self.deadline:
                    break

                next_score = current_score + self._move_score_delta(board, r, c, AI)
                score = self.minimax(
                    board, d - 1, alpha, beta, False, next_score, use_alpha_beta
                )
                board[r][c] = EMPTY

                iteration_evaluations[(r, c)] = score
                if score > iteration_best_score:
                    iteration_best_score = score
                    iteration_best_move = (r, c)

                alpha = max(alpha, iteration_best_score)

            # Chỉ chốt kết quả khi vòng lặp đã đánh giá hết các nước đi.
            if len(iteration_evaluations) == len(moves):
                best_move = iteration_best_move
                best_score = iteration_best_score
                move_evaluations = iteration_evaluations
            else:
                break

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        stats = {
            "best_move": best_move,
            "best_score": best_score,
            "nodes_visited": self.nodes_visited,
            "pruned_branches": self.pruned_branches,
            "time_ms": round(elapsed_ms, 2),
            "move_evaluations": move_evaluations,
        }
        return best_move, stats


# ==========================================
# CHƯƠNG TRÌNH CHẠY THỬ TRÊN CONSOLE
# ==========================================
def print_board(board: List[List[str]]):
    print("\n    0   1   2   3   4")
    print("  +---+---+---+---+---+")
    for r, row in enumerate(board):
        print(f"{r} | " + " | ".join(row) + " |")
        print("  +---+---+---+---+---+")


if __name__ == "__main__":
    # Khởi tạo AI cho bàn cờ 9x9, điều kiện 4 ô liên tiếp thắng
    ai_engine = TicTacToe9x9AI(board_size=9, win_length=5)
    board = [[EMPTY for _ in range(9)] for _ in range(9)]

    print("=== TIC-TAC-TOE 9x9 (MINIMAX + ALPHA-BETA PRUNING) ===")
    print("Bạn là 'X', AI là 'O'. Nhập tọa độ dạng: hàng cột (VD: 2 2)")

    while True:
        print_board(board)
        winner = ai_engine.check_winner(board)
        if winner:
            print(f"\n>>> KẾT THÚC: {'HÒA!' if winner == 'DRAW' else f'{winner} CHIẾN THẮNG!'} <<<")
            break

        # Lượt người chơi (X)
        try:
            user_input = input("\nLượt của bạn (hàng cột): ").strip().split()
            if len(user_input) != 2:
                print("Vui lòng nhập đúng 2 số: hàng và cột (từ 0 đến 4).")
                continue
            r, c = map(int, user_input)
            if not (0 <= r < 9 and 0 <= c < 9) or board[r][c] != EMPTY:
                print("Ô không hợp lệ hoặc đã có quân cờ!")
                continue
        except ValueError:
            print("Đầu vào không hợp lệ!")
            continue

        board[r][c] = HUMAN
        if ai_engine.check_winner(board):
            continue

        # Lượt AI (O)
        print("\nAI đang tính toán...")
        best_move, stats = ai_engine.find_best_move(board, use_alpha_beta=True)
        if best_move:
            ai_r, ai_c = best_move
            board[ai_r][ai_c] = AI
            print(
                f"-> AI đánh ô ({ai_r}, {ai_c}) | Điểm: {stats['best_score']} | "
                f"Số nút duyệt: {stats['nodes_visited']} | "
                f"Nhánh cắt tỉa: {stats['pruned_branches']} | "
                f"Thời gian: {stats['time_ms']} ms"
            )
