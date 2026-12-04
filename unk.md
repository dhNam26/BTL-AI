# Bài thực hành tìm kiếm từ Minimax đến MCTS–UCT

**Câu hỏi để mở đầu bài thuyết trình.** Khi có rất ít thời gian chọn nước đi, ta nên đọc trước mọi phương án đến cùng một độ sâu, hay dành thêm lượt khảo sát cho một số nước có triển vọng? Bài thực hành dùng cùng vị trí xuất phát để quan sát hai cách phân bổ công sức này.

## 1. Tính Minimax bằng tay

Xét trò chơi hai người, luân phiên, biết đầy đủ trạng thái, với lợi ích đối lập. Gọi người đang chọn nước ở gốc là MAX và đối thủ là MIN. Mọi điểm số trong lần tìm kiếm đều lấy theo góc nhìn của MAX.

1. Sinh một nút con cho mỗi nước đi được xét. Một lượt đi của một bên tương ứng với một mức sâu.
2. Khi ván kết thúc, trả về điểm thắng, hòa hoặc thua. Khi hết độ sâu mà ván còn tiếp tục, dùng hàm đánh giá bàn cờ. Nên đặt điểm thắng cao hơn mọi điểm đánh giá thông thường.
3. Truyền điểm từ lá về gốc. Tại nút MAX lấy điểm lớn nhất của các con. Tại nút MIN lấy điểm nhỏ nhất vì đối thủ có thể chọn nước bất lợi nhất cho MAX.
4. Chọn nước có giá trị lớn nhất ở gốc. Kết quả ở độ sâu giới hạn phụ thuộc vào chất lượng hàm đánh giá và có thể bỏ sót đòn chiến thuật ngay sau điểm dừng.

**Ví dụ trình bày trên bảng.** MAX có hai nước A và B. Sau A, MIN chọn giữa hai lá có điểm 3 và 5. Sau B, MIN chọn giữa 2 và 9. Giá trị của A là 3, của B là 2. MAX chọn A dù lá có điểm cao nhất nằm dưới B.

## 2. Thêm cắt tỉa alpha–beta

Khởi tạo α = −∞ và β = +∞. α ghi nhận mức MAX đã có thể bảo đảm từ một phương án đã xét, còn β ghi nhận mức MIN đã có thể ép xuống. Truyền hai cận xuống theo đường tìm kiếm. Sau mỗi nút con, MAX nâng α, còn MIN hạ β. Khi α ≥ β, dừng duyệt các con còn lại ở nút hiện tại.

Trong ví dụ trên, xét A trước để gốc có α = 3. Sang B, chỉ cần thấy lá 2 là MIN đã có thể ép điểm xuống tối đa 2. Khi ấy β = 2 ≤ α, nên bỏ qua lá 9. Người nghe có thể thay 9 bằng bất kỳ số nào rồi kiểm tra vì sao MAX vẫn chọn A.

**Bài tập biến thể.** Chạy lần lượt Minimax, alpha–beta giữ nguyên thứ tự nước, rồi alpha–beta ưu tiên nước thắng, nước chiếu hoặc nước bắt quân tùy trò chơi. Giữ cùng tập nước, độ sâu và hàm đánh giá. Giá trị tốt nhất ở gốc phải trùng nhau, dù nhiều nước có thể đồng hạng. Đếm số nút để đo riêng tác dụng của cắt tỉa và sắp thứ tự. Với hệ số phân nhánh b và độ sâu d, Minimax xét cỡ O(b^d) nút. Alpha–beta vẫn có trường hợp xấu như vậy, nhưng thứ tự lý tưởng có thể đưa chi phí xuống cỡ O(b^(d/2)).

Một bước mở rộng là bảng chuyển vị, lưu lại kết quả khi nhiều chuỗi nước đi dẫn tới cùng trạng thái. Mỗi mục cần độ sâu và loại giá trị (chính xác, cận dưới, cận trên). Khóa trạng thái cần phản ánh các yếu tố ảnh hưởng đến kết quả, kể cả bộ đếm hòa nếu luật sử dụng nó. Một mở rộng khác là tăng độ sâu dần và dùng nước tốt nhất của vòng trước để sắp thứ tự vòng sau.

## 3. Chuyển sang MCTS với UCT

MCTS xây cây dần theo ngân sách mô phỏng. Mỗi vòng gồm bốn bước.

1. **Chọn.** Từ gốc, tại nút đã mở hết nước, đi xuống nút con có điểm UCT cao nhất. Điểm gồm giá trị trung bình Q và phần thưởng thăm dò.
2. **Mở rộng.** Khi gặp nút còn nước chưa thử, chọn một nước và thêm nút con. Nếu đã đến trạng thái kết thúc, dùng ngay kết quả.
3. **Mô phỏng.** Từ nút mới, chơi tiếp theo một chính sách đơn giản. Có thể chọn ngẫu nhiên, ưu tiên thắng hoặc chặn đòn, hoặc dừng sớm rồi đánh giá trạng thái.
4. **Cập nhật ngược.** Tăng số lượt thăm trên đường vừa đi. Trong mã dự án, mỗi nút con tích lũy phần thưởng của người vừa đi tới nút đó. Thắng nhận 1, hòa nhận 0,5, thua nhận 0. Nếu điểm của bên thứ nhất là r, bên thứ hai nhận 1 − r. Nhờ vậy, ở lượt của mình mỗi bên đều chọn nút con có điểm cao theo góc nhìn của mình.

Với N là số lượt thăm nút cha, n là số lượt thăm nút con, W là tổng thưởng của nút con và Q = W/n, công thức chuẩn là **UCT = Q + c√(ln(N)/n)**. Hệ số c điều chỉnh mức thăm dò. Nước chưa thử được mở rộng trước khi tính biểu thức có mẫu n. Khi hết ngân sách, dự án mặc định chọn nước có nhiều lượt thăm nhất. [Bài báo gốc của Kocsis và Szepesvári](https://doi.org/10.1007/11871842_29)

**Ví dụ tính tay.** Cho N = 100, c = 1. Nước A có n = 80, Q = 0,70. Nước B có n = 20, Q = 0,50. UCT của A xấp xỉ 0,940, của B xấp xỉ 0,980. Lượt tiếp theo sẽ khảo sát B. Nếu dùng biến thể bỏ ln của dự án, điểm A xấp xỉ 0,812 và B xấp xỉ 0,724. Lúc này A được chọn. Chỉ một thay đổi ở phần thưởng thăm dò đã đảo quyết định dù dữ liệu mô phỏng giống hệt nhau.

| Biến thể trong mã | Điểm chọn | Câu hỏi thực nghiệm |
|---|---|---|
| `uct` | Q + c√(ln(N)/n) | Một nước ít được thăm có được xét lại khi N tăng? |
| `no_ln` | Q + c/√n | Khi n đứng yên, phần thưởng cũng đứng yên. Một nước có kết quả ban đầu kém có dễ bị bỏ qua? |
| `no_sqrt` | Q + c·ln(N)/n | Số lượt thăm thay đổi thế nào khi bỏ căn bậc hai? |
| `greedy` | Q | Sau giai đoạn mở rộng, kết quả nhạy với các mô phỏng đầu tiên đến đâu? |
| `puct` | Q + c·P·√N/(1+n) | Ưu tiên ban đầu P lấy từ thứ hạng nước đi giúp gì ở ngân sách nhỏ? |

Để tách ảnh hưởng của công thức chọn, giữ cố định chính sách mô phỏng, c, ngân sách và danh sách seed. Sau đó giữ UCT chuẩn và chỉ thay chính sách mô phỏng. Một mô phỏng có chiến thuật có thể cung cấp thông tin tốt hơn nhưng tốn nhiều thời gian hơn.

## 4. Áp dụng cho cờ 9×9 và cờ tướng

### Cờ 9×9

Bài dùng luật Gomoku có sẵn của dự án cho yêu cầu tic-tac-toe 9×9. Hai bên luân phiên đặt quân vào ô trống. Bên đầu tiên có ít nhất năm quân liên tiếp theo hàng, cột hoặc đường chéo sẽ thắng. Nếu đề bài yêu cầu ba quân liên tiếp trên bàn lớn, dùng `GomokuState(size=9, win_length=3)` trong Python. CLI của dự án đặt mục tiêu là năm.

Tạo thế cờ bằng cách đi lần lượt vào các ô có chỉ số **37, 36, 38, 0, 39, 1, 40, 2**, với chỉ số = 9 × hàng + cột và tọa độ bắt đầu từ 0. X lúc này có bốn quân ở hàng 4, cột 1 đến 4. O giữ ô (4,0). Hãy để người nghe tìm nước thắng trước khi chạy thuật toán. Alpha–beta có thể nhận ra trạng thái thắng ngay sau một nước. MCTS phải dành lượt khảo sát cho nước đó. Khi diễn giải số nút, lưu ý bộ sinh nước của AI chọn ô giữa ở khai cuộc và mặc định chỉ xét ô gần quân đã đặt.

### Cờ tướng

Dùng thế `XiangqiState.skirmish()` trên bàn 9×10 để có thể trình bày trọn một lượt tìm kiếm. Cho cả hai thuật toán dùng chung bộ sinh nước hợp lệ, bao gồm việc loại nước để tướng mình bị chiếu. Alpha–beta dùng giá trị quân và vị trí trên bàn ở độ sâu giới hạn. MCTS có thể mô phỏng vài lượt chiến thuật rồi dùng điểm đánh giá vì một ván đầy đủ có thể kéo dài. Dự án tính thua khi bên đến lượt hết nước trong thế đang chơi và có quy tắc hòa riêng theo giới hạn số lượt.

**Kết quả minh họa đã chạy.** Minimax và alpha–beta cùng tìm sâu 2 lượt. Minimax dùng thứ tự tự nhiên, alpha–beta bật sắp thứ tự và tắt bảng chuyển vị. Hai cấu hình MCTS dùng 80 mô phỏng, c = √2, `value_cutoff` và seed 42.

| Vị trí | Minimax | Alpha–beta có sắp thứ tự | UCT chuẩn | UCT bỏ ln |
|---|---|---|---|---|
| 9×9, X đi | (4,5), 1.524 nút | (4,5), 74 nút | (4,5) | (4,5) |
| Cờ tướng, Đỏ đi | Xe (8,4) → (8,3), 768 nút | Cùng nước xe, 180 nút | Pháo (7,2) → (7,3) | Mã (7,6) → (5,7) |

Ở thế 9×9, cả bốn cấu hình tìm được nước thắng ngay. Ở thế cờ tướng, hai công thức chọn ra hai nước khác nhau và nước được thăm nhiều nhất ở mỗi lần chạy chỉ có 4 lượt. Muốn kết luận về sức chơi, cần thêm thế cờ và nhiều seed.

**Lệnh chạy demo** từ thư mục gốc. Thêm `--human` để tự chơi một bên. Các lệnh mở ván mới, còn bảng trên dùng các vị trí và tham số đã mô tả.

```powershell
python -m demo.cli --game gomoku --size 9 --algo alphabeta --depth 2
python -m demo.cli --game gomoku --size 9 --algo mcts --iterations 80 --uct-variant uct --rollout value_cutoff
python -m demo.cli --game xiangqi --skirmish --algo alphabeta --depth 2
python -m demo.cli --game xiangqi --skirmish --algo mcts --iterations 80 --uct-variant no_ln --rollout value_cutoff
```

**Bài tập đánh giá.** Chọn cho mỗi trò chơi một thế thắng ngay, một thế buộc phải phòng thủ và một thế chưa rõ nước tốt nhất. Ghi nước chọn, thời gian mỗi lượt và số nút hoặc số mô phỏng. Với MCTS, thử 80, 320 và 1.280 mô phỏng qua nhiều seed. Khi đấu đối kháng, dùng các cặp ván cùng thế xuất phát và đổi bên. So sánh ở mức thời gian mỗi nước tương đương, báo cáo số thắng–hòa–thua cùng tổng số ván. Số mô phỏng và số nút alpha–beta đo hai loại công việc khác nhau.

## 5. Ý tưởng ứng dụng mới — chọn bài ôn tập tiếp theo

Giả sử một sinh viên còn 30 phút ôn ba chủ đề. Trạng thái gồm thời gian còn lại, mức thành thạo ước tính của từng chủ đề và các bài đã làm. Mỗi hành động là chọn một bài còn đủ thời gian. Sau khi chọn bài, mô hình lấy mẫu khả năng trả lời đúng và thời gian thực hiện rồi cập nhật mức thành thạo. Kết thúc khi hết giờ hoặc hết bài phù hợp. Phần thưởng là điểm dự đoán trên một bộ câu hỏi kiểm tra độc lập.

Dùng MCTS–UCT để khảo sát các chuỗi bài và chọn **bài đầu tiên**. Sau câu trả lời thực tế, cập nhật trạng thái rồi lập kế hoạch lại. Vì đây là bài toán một người với kết quả ngẫu nhiên, mọi bước dùng cùng góc nhìn phần thưởng và lấy mẫu phản hồi của người học. Để kiểm tra ý tưởng, so với chiến lược luôn chọn chủ đề yếu nhất trên cùng bộ hồ sơ mô phỏng và cùng 30 phút. Đo điểm kiểm tra cuối buổi, sau đó đối chiếu với dữ liệu học thật trước khi kết luận về hiệu quả giáo dục.