# contam-lab — Nhiễm cơ chế an toàn qua nhiều thế hệ chưng cất, mô phỏng đồ chơi exact

Mô hình đồ chơi tự định nghĩa tường minh, lấy cảm hứng từ abstract của
*Multigenerational dynamics of safety mechanism contamination in
cross-border AI distillation* (Miao-Miao Yi, C. P. Sun;
arXiv:2612.37084, nộp 22/12/2026). **Chỉ đọc abstract** — lab này không
tái lập mô hình cơ học thống kê, bất đẳng thức reliability–safety, dòng
renormalization-group hay ngưỡng của tác giả; mọi định nghĩa dưới đây
là của lab.

## Mô hình

- `s ∈ [0,1]`: độ an toàn của học sinh trên lớp đầu vào **bất đồng**
  (hai chính sách phân loại khác nhau) — xác suất chặn đúng đầu vào
  nguy hiểm ở lớp đó.
- Một thế hệ chưng cất trộn tiền nhiệm (trọng số `λ`) với giáo viên
  ngoài cố định có độ an toàn `t` (trọng số `1−λ`), rồi **làm sắc bậc
  hai** — huấn luyện trên đầu ra đã lọc của chính mình khuếch đại hành
  vi đa số, an toàn hay không:

  `f(s) = ((1−λ)t + λs²) / ((1−λ) + λ(s² + (1−s)²))`

- Điểm cố định là nghiệm cubic `2λs³ − 3λs² + s − (1−λ)t = 0`, tìm
  bằng chia đôi trên từng đoạn đơn điệu (điểm cực trị giải tích khi
  `λ > 2/3`). Mọi xác suất/quỹ đạo là `Fraction` exact; phân phối mẫu
  hữu hạn nhiều thế hệ cộng dồn float64 (xác suất chuyển một thế hệ
  exact — ghi rõ trong code).
- Ba lớp đầu vào (đồng thuận an toàn / đồng thuận nguy hiểm / bất
  đồng) tiến hoá cùng ánh xạ, giáo viên riêng từng lớp; an toàn tổng
  hợp là trung bình theo khối lượng.
- Frontier reliability–safety: census 8 bin điểm, chính sách ngưỡng
  chặn bin `≥ k`, safety = P(chặn | nguy hiểm), reliability = độ
  chính xác, exact.
- Điều khiển: DP chọn `λ` từng thế hệ (lưới trạng thái 1/200, chuyển
  trạng thái làm tròn — ghi rõ) tối thiểu tổng phần giáo viên
  `Σ(1−λ)` để đạt mục tiêu; chính sách hằng đối chiếu exact.
- Mẫu hữu hạn: `s_{g+1} = Binomial(n, f(s_g))/n`.

Chạy test: `python3 -m unittest discover -s tests` (23 test, ~0,6 giây).
Benchmark 8 bảng: `python3 -m benchmarks.bench` (~0,8 giây).
Thư viện chuẩn thuần.

## Phát hiện chính (số liệu từ benchmark)

- **Song ổn định chỉ xuất hiện khi tiền nhiệm áp đảo.** `λ ≤ 2/3` luôn
  một điểm cố định; ngưỡng saddle-node `λ_c(t)` tăng theo chất lượng
  giáo viên (t=0,60 → 0,7811; t=0,80 → 0,8539; t=0,95 → 0,8819) —
  giáo viên tốt chịu được nhiều trọng số tiền nhiệm hơn, nhưng không
  vô hạn: tại `λ=0,95, t=0,95` vẫn song ổn định với điểm cố định thấp
  0,0561, ngưỡng basin `s* = 0,4464`, điểm cao 0,9975. Học sinh thế hệ
  0 dưới 0,4464 sụp về 0,056 dù giáo viên an toàn 0,95.
- **Gần ngưỡng, sụp đổ chậm rồi nhanh; trên ngưỡng, hồi phục cũng
  chậm.** `s0=0,44` (dưới ngưỡng 0,006) mất 6 thế hệ mới xuống 0,281;
  `s0=0,46` cần 8 thế hệ mới đạt 0,99, trong khi `s0=0,60` cần 4 và
  `s0=0,90` cần 2. Đo một hai thế hệ đầu gần ngưỡng sẽ kết luận sai
  cả hai chiều.
- **Luật căn bậc hai tại saddle-node rất sạch.** Tại t=0,8, khoảng
  cách điểm cố định thấp–không ổn định chia `√(λ−λ_c)` bằng
  1,442/1,439/1,434/1,423 tại `λ−λ_c = 0,002/0,005/0,01/0,02` — hằng
  số trong 1,4% trên một thập kỷ tham số.
- **Che lấp tổng hợp (masking).** Ba lớp khối lượng 0,6/0,2/0,2,
  `λ=0,95`: an toàn tổng hợp tăng 0,680 → đỉnh 0,820 (thế hệ 2) →
  0,811, trong khi lớp bất đồng sụp 0,300 → 0,057 và hai lớp đồng
  thuận lên 0,999. Chỉ số tổng hợp báo "tốt lên" suốt quá trình nhiễm
  hoàn toàn ở lớp bất đồng.
- **Giáo viên vừa phải cứu được mức rất thấp nhưng trần thấp; giáo
  viên xuất sắc vẫn thua trọng số tiền nhiệm.** `λ=0,85, t=0,55`:
  `s0=0,05` cải thiện tới 0,112 rồi dừng (trần là điểm cố định thấp).
  `λ=0,95, t=0,95`: `s0=0,30` sụp về 0,056. Cùng giáo viên t=0,60,
  giảm `λ` 0,95 → 0,50 đổi giới hạn 0,033 → 0,678: **trọng số trộn
  quan trọng hơn chất lượng giáo viên** trong vùng này.
- **Frontier reliability–safety và chính sách bị trội.** Census bin:
  tổng safety+reliability tối đa tại ngưỡng nhà k=3 (1,6327); ngưỡng
  nước ngoài k=5 bị k=4 trội tuyệt đối (reliability bằng nhau 0,7688,
  safety 0,8028 > 0,6620) nên không nằm trên frontier Pareto 5 điểm.
  Bất đồng chính sách không đồng nghĩa cả hai đều tối ưu.
- **Dồn giáo viên vào thế hệ đầu thắng nhỏ giọt đều.** DP 8 thế hệ,
  mục tiêu s≥0,9, t=0,95: từ `s0=0,10` chi phí phần giáo viên tối ưu
  0,85 (một thế hệ λ=0,5 rồi trượt λ=0,95) so chính sách hằng khả thi
  rẻ nhất 2,00 (λ=0,75); λ hằng 0,90/0,95 rẻ hơn nhưng sụp (0,148/
  0,056). Từ `s0=0,45` DP tốn 0,45. Một thế hệ mạnh đưa qua ngưỡng,
  sau đó tự chưng cất giữ được — thứ tự quan trọng hơn tổng lượng.
- **Mẫu hữu hạn có thể đá học sinh khỏi basin an toàn.** `s0=0,60`
  (trên ngưỡng, giới hạn xác định 0,9975), λ=t=0,95, sau 5 thế hệ:
  xác suất rơi dưới ngưỡng basin là **6,65%** khi mỗi thế hệ lấy mẫu
  lại n=10 đầu vào, 1,69% với n=20, 0,046% với n=50. Basin an toàn
  xác định không phải bảo đảm khi dữ liệu thế hệ nhỏ.

## Giới hạn

Ánh xạ làm sắc bậc hai và trộn tuyến tính là giả định của lab, không
phải cơ chế đã đo trên mô hình thật; một trạng thái vô hướng cho lớp
bất đồng, giáo viên cố định, không có tương tác reliability–safety
trong động lực học (chỉ ở census frontier tĩnh), DP trên lưới làm tròn
1/200. Đọc toàn văn để đối chiếu mô hình ba trạng thái/dòng RG thật là
việc của v0.2.

## English summary

Exact toy census of multigenerational safety contamination in
distillation, inspired only by the abstract of arXiv:2612.37084 (all
definitions are the lab's own). Safety on disagreement inputs evolves
by a predecessor/teacher mixture with quadratic sharpening; fixed
points solve a cubic. Findings: bistability appears only above a
saddle-node predecessor weight λ_c(t) (0.78–0.88 for t=0.60–0.95),
with a generation-0 basin threshold (0.4464 at λ=t=0.95) below which
safety collapses to 0.056 despite an excellent teacher; the
low/unstable fixed-point gap scales as √(λ−λ_c) with a near-constant
ratio; aggregate safety rises (0.68→0.81) while disagreement safety
collapses (0.30→0.057) — masking; mixing weight matters more than
teacher quality in the trap region; DP control front-loads one strong
teacher generation (cost 0.85 vs 2.00 for the cheapest feasible
constant policy); finite-sample generations can kick a student out of
the safe basin (6.65% at n=10). 23 tests, 8 benchmark tables, pure
standard library.
