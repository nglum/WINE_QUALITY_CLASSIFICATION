# -*- coding: utf-8 -*-
"""
Module: evaluate.py
Mô tả: Đánh giá mô hình ANN trên tập dữ liệu kiểm thử (Test).
       - Trực quan hóa quá trình học tập (Loss và Accuracy Curves).
       - Tính toán các chỉ số Precision, Recall, F1-Score cho từng nhóm chất lượng.
       - Vẽ ma trận nhầm lẫn (Confusion Matrix) dạng Heatmap.
       - Lưu tất cả biểu đồ vào thư mục phục vụ chèn báo cáo LaTeX.
Tác giả: Nhóm 03 - Học viên xuất sắc
"""

import os
import sys

# Thiết lập mã hóa UTF-8 để hiển thị tiếng Việt trên console Windows không bị lỗi
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def plot_training_history(history, save_dir):
    """
    Vẽ và lưu biểu đồ Loss và Accuracy từ lịch sử huấn luyện (history).
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Thiết lập kiểu đồ thị đẹp mắt
    sns.set_theme(style="whitegrid")
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['figure.titlesize'] = 14
    
    epochs = range(1, len(history.history['loss']) + 1)
    
    # 1. Vẽ Loss Chart
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history['loss'], 'b-o', label='Huấn luyện (Train Loss)', linewidth=2, markersize=4)
    plt.plot(epochs, history.history['val_loss'], 'r--s', label='Xác thực (Val Loss)', linewidth=2, markersize=4)
    plt.title('Biểu đồ Hàm mất mát (Loss Curve) qua các Epoch', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss Value', fontsize=12)
    plt.legend(fontsize=11)
    plt.tight_layout()
    loss_chart_path = os.path.join(save_dir, 'loss_chart.png')
    plt.savefig(loss_chart_path, dpi=300)
    plt.close()
    print(f"[INFO] Đã lưu biểu đồ Loss tại: {loss_chart_path}")
    
    # 2. Vẽ Accuracy Chart
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history['accuracy'], 'b-o', label='Huấn luyện (Train Acc)', linewidth=2, markersize=4)
    plt.plot(epochs, history.history['val_accuracy'], 'r--s', label='Xác thực (Val Acc)', linewidth=2, markersize=4)
    plt.title('Biểu đồ Độ chính xác (Accuracy Curve) qua các Epoch', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend(fontsize=11)
    plt.tight_layout()
    acc_chart_path = os.path.join(save_dir, 'accuracy_chart.png')
    plt.savefig(acc_chart_path, dpi=300)
    plt.close()
    print(f"[INFO] Đã lưu biểu đồ Accuracy tại: {acc_chart_path}")

def plot_confusion_matrix(y_true, y_pred, classes, save_path):
    """
    Vẽ và lưu ma trận nhầm lẫn (Confusion Matrix).
    """
    cm = confusion_matrix(y_true, y_pred)
    # Chuẩn hóa ma trận nhầm lẫn theo hàng (recall cho từng lớp)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(8, 6))
    
    # Sử dụng bảng màu Blues sang trọng
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', cbar=True,
        xticklabels=classes, yticklabels=classes,
        annot_kws={"size": 12, "weight": "bold"}
    )
    
    plt.title('Ma trận nhầm lẫn (Confusion Matrix)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Lớp Dự đoán (Predicted)', fontsize=12)
    plt.ylabel('Lớp Thực tế (Actual)', fontsize=12)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11, rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[INFO] Đã lưu Confusion Matrix tại: {save_path}")

def evaluate_on_test(model_path, processed_dir, figures_save_dir):
    """
    Đánh giá mô hình đã lưu trên tập dữ liệu kiểm thử (Test).
    """
    # 1. Tải mô hình
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Không tìm thấy mô hình tại: {model_path}. Vui lòng huấn luyện mô hình trước.")
    
    model = tf.keras.models.load_model(model_path)
    print(f"[INFO] Tải thành công mô hình từ: {model_path}")
    
    # 2. Tải tập kiểm thử
    X_test = pd.read_csv(os.path.join(processed_dir, 'X_test.csv'))
    y_test = pd.read_csv(os.path.join(processed_dir, 'y_test.csv')).values.ravel()
    
    # 3. Dự đoán
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # 4. Tính toán các chỉ số đánh giá chính
    acc = accuracy_score(y_test, y_pred)
    print("\n" + "="*50)
    print(f"KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH TRÊN TẬP KIỂM THỬ (TEST SET)")
    print("="*50)
    print(f"Độ chính xác tổng thể (Accuracy): {acc:.4f} ({acc*100:.2f}%)")
    
    # Nhãn chất lượng rượu: từ 0-5 ứng với chất lượng 3-8
    class_names = [f"Quality {i+3}" for i in range(6)]
    
    # Lấy các chỉ số chi tiết cho từng lớp
    report_dict = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    report_str = classification_report(
        y_test, y_pred, target_names=class_names, zero_division=0
    )
    print("\nBáo cáo phân loại chi tiết (Classification Report):")
    print(report_str)
    print("="*50)
    
    # Lưu báo cáo chi tiết thành file CSV để người dùng dễ tra cứu hoặc đưa vào bảng LaTeX
    report_df = pd.DataFrame(report_dict).transpose()
    report_csv_path = os.path.join(figures_save_dir, 'classification_report.csv')
    os.makedirs(figures_save_dir, exist_ok=True)
    report_df.to_csv(report_csv_path, index=True)
    print(f"[INFO] Đã lưu bảng chỉ số chi tiết tại: {report_csv_path}")
    
    # 5. Vẽ Confusion Matrix
    cm_path = os.path.join(figures_save_dir, 'confusion_matrix.png')
    plot_confusion_matrix(y_test, y_pred, class_names, cm_path)
    
    return acc, report_dict

if __name__ == "__main__":
    MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/processed/best_model.keras"))
    PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/processed"))
    FIGURES_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../report/figures"))
    
    # Thực hiện đánh giá thử
    evaluate_on_test(MODEL_PATH, PROCESSED_DIR, FIGURES_DIR)
