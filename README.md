# Dự án Phân loại chất lượng rượu vang (Wine Quality Classification) sử dụng mạng ANN

Dự án này được xây dựng bởi **Nhóm 03 - Học viên xuất sắc** nhằm giải quyết:

### **Đề tài 3: PHÂN LOẠI CHẤT LƯỢNG RƯỢU VANG (WINE QUALITY CLASSIFICATION)**
* **Mô tả bài toán:** Dựa trên các chỉ số hóa lý thu được từ phòng thí nghiệm của các mẫu rượu vang khác nhau như: độ axit cố định, hàm lượng đường dư, lượng muối clorua, độ pH, hàm lượng sunfat và nồng độ cồn.
* **Nhiệm vụ của nhóm:** Xây dựng mô hình mạng nơ-ron nhân tạo (ANN) phục vụ bài toán phân loại nhiều lớp (Multi-class Classification) để phân tách rượu vang theo các cấp độ chất lượng.
* **Tập dữ liệu (Dataset):** [Tải tập dữ liệu Wine Quality tại đây (Kaggle)](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009) hoặc [UCI Repository](https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv)

---

## 📂 Cấu trúc thư mục dự án

Dự án được tổ chức khoa học theo đúng cấu trúc tiêu chuẩn:

```plaintext
ai_project_group03/                  # Thư mục gốc của nhóm
│
├── data/                            # Thư mục chứa dữ liệu
│   ├── raw/                         # Dữ liệu gốc tải từ UCI (winequality-red.csv)
│   └── processed/                   # Dữ liệu sau khi làm sạch, chuẩn hóa và scaler.pkl
│
├── notebook/                        # Nơi lưu trữ file chạy thử nghiệm Jupyter Notebook
│   └── experimental_code.ipynb      # File chạy phân tích khám phá dữ liệu (EDA) và nháp
│
├── src/                             # Thư mục chứa mã nguồn chính của chương trình
│   ├── __init__.py
│   ├── data_preprocessing.py        # Tiền xử lý, lọc trùng lặp, chia Train/Val/Test có phân tầng
│   ├── model.py                     # Định nghĩa cấu trúc mạng ANN (Dense, BatchNorm, Dropout)
│   ├── train.py                     # Huấn luyện mô hình, quét siêu tham số (Hyperparameter Sweep)
│   └── evaluate.py                  # Đánh giá mô hình trên tập Test, vẽ biểu đồ chỉ số
│
├── report/                          # Thư mục chứa báo cáo bài tập lớn
│   ├── main.tex                     # File nguồn LaTeX viết theo cấu trúc học thuật
│   ├── references.bib               # File chứa tài liệu tham khảo BibTeX
│   └── figures/                     # Nơi lưu các biểu đồ để chèn vào báo cáo LaTeX
│       ├── loss_chart.png           # Biểu đồ hàm mất mát qua các epoch
│       ├── accuracy_chart.png       # Biểu đồ độ chính xác qua các epoch
│       ├── confusion_matrix.png     # Ma trận nhầm lẫn dự đoán trên tập test
│       └── classification_report.csv# Bảng số liệu chi tiết các lớp chất lượng
│
├── main.py                          # Chương trình chính (Giao diện CLI tương tác tiếng Việt cực đẹp)
├── requirements.txt                 # Liệt kê các thư viện cần thiết
└── README.md                        # File hướng dẫn chạy dự án này
```

---

## 🛠 Hướng dẫn Cài đặt Môi trường

Để chạy dự án, máy tính của bạn cần cài đặt **Python 3.8+** (đã kiểm thử hoạt động ổn định trên Python 3.13).

1. Mở cửa sổ terminal (PowerShell hoặc Command Prompt) tại thư mục `ai_project_group03`.
2. Tiến hành cài đặt các thư viện cần thiết từ file `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Hướng dẫn Chạy dự án

Chương trình cung cấp một giao diện dòng lệnh (CLI) tương tác tiếng Việt trực quan, được định dạng sinh động bằng thư viện `rich`.

Khởi chạy ứng dụng chính bằng lệnh:
```bash
python main.py
```

### Các chức năng trên Giao diện CLI:
1. **Lựa chọn 1 (Tải và Tiền xử lý dữ liệu):** Tải dữ liệu từ UCI (nếu chưa có), loại bỏ trùng lặp, chia dữ liệu phân tầng thành 3 tập (70% Train, 10% Val, 20% Test) và chuẩn hóa dữ liệu bằng `StandardScaler`.
2. **Lựa chọn 2 (Thực nghiệm quét siêu tham số):** Tự động huấn luyện qua 5 cấu hình siêu tham số khác nhau (thay đổi số lớp ẩn, tỷ lệ dropout, learning rate, và tùy chọn Class Weight). Kết quả so sánh sẽ được hiển thị ngay dưới dạng bảng đẹp mắt.
3. **Lựa chọn 3 (Huấn luyện mô hình tối ưu):** Huấn luyện mô hình chính thức bằng cấu hình tối ưu nhất tìm được từ thực nghiệm và xuất các biểu đồ lịch sử học tập.
4. **Lựa chọn 4 (Đánh giá mô hình):** Đánh giá mô hình trên tập Test, hiển thị các chỉ số Precision, Recall, F1-Score cho từng lớp và sinh ma trận nhầm lẫn (Confusion Matrix).
5. **Lựa chọn 5 (Dự đoán cấp chất lượng cho mẫu rượu mới):** Cho phép nhập trực tiếp 11 chỉ số hóa lý của một mẫu rượu vang từ bàn phím và xem mô hình ANN dự đoán cấp chất lượng của rượu vang đó (thang điểm từ 3 đến 8) cùng phân phối xác suất đi kèm dưới dạng biểu đồ cột trực quan.

---

## 📊 Phân tích Thực nghiệm & Báo cáo LaTeX

* **Jupyter Notebook:** Bạn có thể mở file `notebook/experimental_code.ipynb` bằng Jupyter Notebook hoặc VS Code để xem chi tiết quá trình phân tích khám phá dữ liệu (EDA), ma trận tương quan giữa các chất hóa học và chất lượng rượu vang.
* **Báo cáo LaTeX:** Toàn bộ báo cáo học thuật bằng tiếng Việt nằm trong thư mục `report/`. File `main.tex` đã được cấu trúc và liên kết sẵn với tài liệu tham khảo `references.bib` cùng các biểu đồ kết quả trong `figures/`. Bạn chỉ cần nén (zip) thư mục `report/` và tải lên Overleaf để biên dịch ra file PDF chất lượng cao.
