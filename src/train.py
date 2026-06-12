# -*- coding: utf-8 -*-
"""
Module: train.py
Mô tả: Chịu trách nhiệm huấn luyện mô hình ANN, bao gồm:
       - Tính toán trọng số lớp (Class Weights) cho dữ liệu mất cân bằng.
       - Huấn luyện mô hình với các cơ chế tự động (Early Stopping, Model Checkpoint).
       - Chạy thực nghiệm quét siêu tham số (hyperparameter sweep) để tìm bộ tham số tốt nhất.
       - Lưu trữ mô hình tối ưu nhất.
Tác giả: Nhóm 03 - Học viên xuất sắc
"""

import os
import sys

# Thiết lập mã hóa UTF-8 để hiển thị tiếng Việt trên console Windows không bị lỗi
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

# Thêm thư mục gốc vào sys.path để hỗ trợ import module cục bộ
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight

# Import hàm build model từ src
from src.model import build_ann_model

def load_processed_data(processed_dir):
    """
    Tải dữ liệu đã qua tiền xử lý từ các file CSV.
    """
    X_train = pd.read_csv(os.path.join(processed_dir, 'X_train.csv'))
    X_val = pd.read_csv(os.path.join(processed_dir, 'X_val.csv'))
    
    y_train = pd.read_csv(os.path.join(processed_dir, 'y_train.csv')).values.ravel()
    y_val = pd.read_csv(os.path.join(processed_dir, 'y_val.csv')).values.ravel()
    
    return X_train, X_val, y_train, y_val

def get_class_weights(y_train, num_classes=6):
    """
    Tính toán trọng số lớp để bù đắp cho việc mất cân bằng dữ liệu.
    Nhãn gốc chất lượng rượu: [3, 4, 5, 6, 7, 8] tương ứng nhãn mã hóa [0, 1, 2, 3, 4, 5]
    """
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
    
    # Khởi tạo mặc định trọng số = 1.0 cho mọi lớp đề phòng trường hợp có lớp bị thiếu
    class_weight_dict = {i: 1.0 for i in range(num_classes)}
    for c, w in zip(classes, weights):
        class_weight_dict[c] = w
        
    print("[INFO] Trọng số lớp (Class Weights) đã tính toán:")
    for c, w in class_weight_dict.items():
        print(f"  - Lớp {c} (Chất lượng {c+3}): Trọng số = {w:.4f}")
    return class_weight_dict

def train_single_model(X_train, y_train, X_val, y_val, config, save_model_path=None):
    """
    Huấn luyện một mô hình ANN duy nhất dựa trên một cấu hình siêu tham số.
    """
    input_dim = X_train.shape[1]
    num_classes = 6 # Lớp chất lượng rượu từ 3 đến 8
    
    # 1. Trích xuất các tham số từ config
    hidden_units = config.get('hidden_units', [64, 32])
    dropout_rate = config.get('dropout_rate', 0.2)
    learning_rate = config.get('learning_rate', 0.001)
    batch_size = config.get('batch_size', 32)
    epochs = config.get('epochs', 100)
    use_class_weight = config.get('use_class_weight', True)
    
    # 2. Khởi tạo mô hình
    model = build_ann_model(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_units=hidden_units,
        dropout_rate=dropout_rate,
        learning_rate=learning_rate
    )
    
    # 3. Tính class weights nếu yêu cầu
    class_weights = get_class_weights(y_train, num_classes) if use_class_weight else None
    
    # 4. Thiết lập Callbacks
    # Dừng sớm nếu validation loss không cải thiện sau 20 epoch để chống quá khớp
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=20,
        restore_best_weights=True,
        verbose=1
    )
    
    callbacks = [early_stop]
    
    # Lưu checkpoint nếu có đường dẫn
    if save_model_path:
        os.makedirs(os.path.dirname(save_model_path), exist_ok=True)
        checkpoint = ModelCheckpoint(
            save_model_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=0
        )
        callbacks.append(checkpoint)
        
    # 5. Huấn luyện
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=0 # Không in nhật ký chi tiết của Keras từng epoch để CLI gọn gàng
    )
    
    return model, history

def run_hyperparameter_sweep(processed_dir, results_save_path):
    """
    Chạy thực nghiệm quét qua nhiều cấu hình siêu tham số khác nhau để so sánh hiệu năng.
    """
    X_train, X_val, y_train, y_val = load_processed_data(processed_dir)
    
    # Định nghĩa danh sách các kịch bản thử nghiệm
    configs = [
        {
            "id": "Cấu hình 1 (Standard)",
            "hidden_units": [64, 32],
            "learning_rate": 0.001,
            "dropout_rate": 0.2,
            "batch_size": 32,
            "use_class_weight": True,
            "epochs": 100
        },
        {
            "id": "Cấu hình 2 (No Class Weights)",
            "hidden_units": [64, 32],
            "learning_rate": 0.001,
            "dropout_rate": 0.2,
            "batch_size": 32,
            "use_class_weight": False,
            "epochs": 100
        },
        {
            "id": "Cấu hình 3 (Deep Network)",
            "hidden_units": [128, 64, 32],
            "learning_rate": 0.001,
            "dropout_rate": 0.3,
            "batch_size": 32,
            "use_class_weight": True,
            "epochs": 100
        },
        {
            "id": "Cấu hình 4 (High Learning Rate)",
            "hidden_units": [64, 32],
            "learning_rate": 0.01,
            "dropout_rate": 0.2,
            "batch_size": 64,
            "use_class_weight": True,
            "epochs": 100
        },
        {
            "id": "Cấu hình 5 (Wide Network)",
            "hidden_units": [128, 128],
            "learning_rate": 0.0005,
            "dropout_rate": 0.1,
            "batch_size": 32,
            "use_class_weight": True,
            "epochs": 100
        }
    ]
    
    sweep_results = []
    
    print("\n" + "="*70)
    print("BẮT ĐẦU THỰC NGHIỆM QUÉT SIÊU THAM SỐ (HYPERPARAMETER SWEEP)")
    print("="*70)
    
    for config in configs:
        name = config["id"]
        print(f"\n[SWEEP] Đang chạy {name}...")
        print(f"  - Kiến trúc: {config['hidden_units']}")
        print(f"  - Tốc độ học (lr): {config['learning_rate']} | Dropout: {config['dropout_rate']}")
        print(f"  - Batch size: {config['batch_size']} | Sử dụng Class Weight: {config['use_class_weight']}")
        
        _, history = train_single_model(X_train, y_train, X_val, y_val, config)
        
        # Lấy kết quả tốt nhất đạt được dựa trên val_loss tối thiểu
        val_losses = history.history['val_loss']
        best_epoch_idx = np.argmin(val_losses)
        
        best_val_loss = val_losses[best_epoch_idx]
        best_val_acc = history.history['val_accuracy'][best_epoch_idx]
        best_train_loss = history.history['loss'][best_epoch_idx]
        best_train_acc = history.history['accuracy'][best_epoch_idx]
        total_epochs = len(val_losses)
        
        print(f"  => Kết quả (Epoch {best_epoch_idx+1}/{total_epochs}):")
        print(f"     Train Loss: {best_train_loss:.4f} | Train Acc: {best_train_acc:.4f}")
        print(f"     Val Loss:   {best_val_loss:.4f} | Val Acc:   {best_val_acc:.4f}")
        
        result_entry = {
            "config_id": name,
            "hidden_units": str(config["hidden_units"]),
            "learning_rate": config["learning_rate"],
            "dropout_rate": config["dropout_rate"],
            "batch_size": config["batch_size"],
            "use_class_weight": config["use_class_weight"],
            "best_epoch": int(best_epoch_idx + 1),
            "train_loss": float(best_train_loss),
            "train_acc": float(best_train_acc),
            "val_loss": float(best_val_loss),
            "val_acc": float(best_val_acc)
        }
        sweep_results.append(result_entry)
        
    # Lưu kết quả thực nghiệm ra file JSON
    os.makedirs(os.path.dirname(results_save_path), exist_ok=True)
    with open(results_save_path, 'w', encoding='utf-8') as f:
        json.dump(sweep_results, f, ensure_ascii=False, indent=4)
        
    print("\n" + "="*70)
    print(f"HOÀN THÀNH THỰC NGHIỆM! Đã lưu kết quả tại: {results_save_path}")
    print("="*70)
    
    # Tìm cấu hình tốt nhất dựa trên val_loss tối thiểu
    best_config_idx = np.argmin([r['val_loss'] for r in sweep_results])
    best_config_id = sweep_results[best_config_idx]['config_id']
    print(f"\n[INFO] Cấu hình tối ưu nhất là: {best_config_id}")
    
    return sweep_results, configs[best_config_idx]

def train_best_model(processed_dir, best_config, save_model_path):
    """
    Huấn luyện mô hình chính thức với cấu hình tốt nhất và lưu lại.
    """
    X_train, X_val, y_train, y_val = load_processed_data(processed_dir)
    
    print("\n" + "="*60)
    print(f"HUẤN LUYỆN MÔ HÌNH CHÍNH THỨC VỚI CẤU HÌNH TỐT NHẤT")
    print("="*60)
    print(f"Cấu hình: {best_config['id']}")
    print(f"Lưu mô hình tại: {save_model_path}")
    
    model, history = train_single_model(
        X_train, y_train, X_val, y_val, 
        best_config, save_model_path=save_model_path
    )
    
    print("[INFO] Huấn luyện hoàn tất và đã lưu file mô hình.")
    print("="*60)
    return model, history

if __name__ == "__main__":
    PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/processed"))
    SWEEP_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/processed/sweep_results.json"))
    BEST_MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/processed/best_model.keras"))
    
    # Test sweep
    sweep_results, best_config = run_hyperparameter_sweep(PROCESSED_DIR, SWEEP_PATH)
    # Train best model
    train_best_model(PROCESSED_DIR, best_config, BEST_MODEL_PATH)
