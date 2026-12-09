# Báo cáo kỹ thuật cải thiện huấn luyện PGSR

Ngày lập báo cáo **09/12/2026**. Phạm vi là các kỹ thuật trong bản triển khai PGSR
`e619d425595199e8b3ad8e06df224e44c2c89f41` và notebook Kaggle
`ab2402b2dcc4c5bc07d4695a7f7fb5bfdc549964`.

Notebook bổ sung **điểm neo độ sâu có trọng số tin cậy** để cải thiện hình học và một cấu hình
**kiểm soát mật độ Gaussian** để giảm tải huấn luyện. Notebook mặc định chạy `ours_v0_full`
(A4) với lịch tối ưu của PGSR gốc. Các thay đổi về mật độ thuộc cấu hình `pgsr_tuned`.
[Tài liệu triển khai](../../docs/tech/pgsr_improved_kaggle.md)

## 1. Giám sát độ sâu bằng điểm neo COLMAP

Mỗi điểm 3D đủ điều kiện cung cấp một độ sâu theo trục quang học tại vị trí quan sát thực tế
trên ảnh huấn luyện. Hệ thống tính lại sai số chiếu lại tại độ phân giải đã chuẩn bị, yêu cầu
ít nhất hai góc nhìn huấn luyện phân biệt và loại track có quan sát trùng camera. Phép chiếu
sử dụng nội tại $K$ và tư thế world-to-camera $T_{cw}$ cố định của cảnh. Bộ nhớ đệm được gắn
với mô hình thưa, phép biến đổi camera và phân chia dữ liệu để giữ đúng nguồn của các điểm neo.
[Mã trích xuất điểm neo](../../src/pgsr/anchors.py#L14)

- **Trọng số tin cậy** kết hợp số góc nhìn quan sát được điểm, sai số chiếu lại trung vị và
  góc thị sai trung vị giữa các cặp tia. Thành phần số góc nhìn bão hòa ở 10 ảnh và thành phần
  sai số dùng $\sigma=2$ pixel. Nhờ thành phần thị sai, một điểm xuất hiện trong nhiều ảnh
  chụp từ các góc gần trùng nhau vẫn có thể nhận trọng số thấp.
  [Cách tính trọng số](../../src/pgsr/anchors.py#L105)
- **Hàm mất mát bổ sung** dùng nội suy song tuyến tính trên bản đồ `plane_depth` của PGSR.
  Hàm Huber với $\delta=0{,}1$ áp dụng lên phần dư $\log \hat z-\log z_{\mathrm{COLMAP}}$,
  sau đó lấy trung bình có trọng số trên các mẫu hợp lệ. Hệ số của thành phần này tăng
  tuyến tính từ 0 ở bước 7.000 lên 0,05 ở bước 9.000. Trọng số tin cậy được cố định, còn
  gradient đi qua độ sâu dự đoán về mô hình.
  [PGSR, mục IV-A, phương trình (4)](https://arxiv.org/html/2406.06521v2#S4.SS1) ·
  [Mã hàm mất mát](../../src/pgsr/anchors.py#L140)

Các đối chứng kiểm tra từng thành phần. `A0` giữ nguyên đồ thị hàm mất mát PGSR, `A1` dùng
trọng số đều, `A2` dùng sai số chiếu lại, `A3` bổ sung số góc nhìn, `A4` bổ sung thị sai và
`A5` hoán vị trọng số A4 giữa các điểm. A5 giữ nguyên phân bố trọng số để kiểm tra liệu việc
gán đúng trọng số cho đúng điểm có tạo ra lợi ích hay không.
[Thiết kế đối chứng A0–A5](../../docs/tech/pgsr_improved_kaggle.md#experiment-settings)

## 2. Kiểm soát mật độ Gaussian và chi phí tính toán

PGSR Museum trước đây đạt **4.798.065 Gaussian** và dừng ở bước **22.001/30.000**. Phân đoạn
huấn luyện tiếp ghi nhận mức VRAM dự trữ đỉnh **10,89 GiB**. `pgsr_tuned` tăng ngưỡng tạo
thêm Gaussian, siết lọc các Gaussian có opacity thấp và giảm số mẫu NCC đa góc nhìn.
[Số liệu các phiên trước](../../docs/tech/pgsr_improved_kaggle.md#historical-evidence) ·
[AbsGS, mục 3.3](https://arxiv.org/html/2404.10484#S3.SS3)

| Tham số | PGSR gốc | `pgsr_tuned` |
| --- | ---: | ---: |
| Ngưỡng gradient thường / tuyệt đối | 0,00020 / 0,00015 | 0,00028 / 0,00025 |
| Ngưỡng loại Gaussian theo opacity | 0,05 | 0,06 |
| Bước kết thúc tăng mật độ | 15.000 | 12.000 |
| Giới hạn cấu hình cho số Gaussian | 6.000.000 | 2.800.000 |
| Trần ứng viên tách theo gradient tuyệt đối | 50.000 | 20.000 |
| Trần mẫu NCC đa góc nhìn | 102.400 | 32.768 |

Cấu hình này nhằm giảm thời gian và VRAM. Mức giữ chi tiết ảnh và hình học khi giảm mật độ
vẫn cần đo trong phép đối chứng đầy đủ.
[Cấu hình `pgsr_tuned`](../../configs/training/pgsr_tuned_v1.yaml)

## 3. Chọn checkpoint và bảo toàn kết quả

`pgsr_tuned` đo PSNR và SSIM trên tập validation cố định mỗi 3.000 bước và cuối phân đoạn,
rồi lưu riêng checkpoint có **PSNR validation trung bình cao nhất**. Notebook lưu đầy đủ trạng
thái để tiếp tục huấn luyện và chấm PSNR, SSIM, LPIPS trên ảnh PNG test từ checkpoint đã xác minh,
kể cả khi phiên dừng vì hết ngân sách. Bù phơi sáng được tắt khi đánh giá validation và test.
[Mã đánh giá PGSR](../../src/pgsr/evaluation.py) ·
[Quy trình khôi phục và đánh giá](../../scripts/kaggle/pgsr_kaggle.py)

## 4. Kết quả đã xác minh

Kiểm thử CUDA trên RTX 3050 dùng ảnh **160×90**, **8 góc nhìn huấn luyện** và lịch **28 bước**.
Kiểm thử xác nhận hàm mất mát neo hoạt động, checkpoint có thể khôi phục đầy đủ và cả hai
nhánh đều chấm được 20 ảnh test.

| Mốc kiểm thử | Pixel neo hoạt động ở bước cuối | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| Dừng theo ngân sách ở bước 15/28 | 1.782 | 13,4229 | 0,24393 | 0,89857 |
| Hoàn thành 28/28 bước | 2.198 | 13,3539 | 0,24316 | 0,90182 |

Biên bản `evaluation/rendering_metrics_png.json` và nhật ký `training.jsonl` của hai nhánh
được lưu trong `budget-partial/` và `verified-final/` dưới
`outputs/kaggle/B2_PGSR/phase05-validation-20261208/`.

**Kết luận.** Các số liệu trên xác nhận cơ chế huấn luyện, khôi phục và đánh giá hoạt động
trong kiểm thử ngắn. Hồ sơ đã kiểm tra vẫn thiếu phép đối chứng **30.000 bước ở 1280×720**
giữa PGSR gốc, A4 và `pgsr_tuned` để định lượng mức cải thiện chất lượng ảnh, thời gian
và VRAM. [Phạm vi kiểm thử và bằng chứng](../../docs/tech/pgsr_improved_kaggle.md#session-and-evidence)
