# -*- coding: utf-8 -*-
"""
Module: data_preprocessing.py
Mô tả: Tiền xử lý dữ liệu cho bài toán phân loại chất lượng rượu vang.
       Bao gồm các bước: Tải dữ liệu, làm sạch dữ liệu (xử lý trùng lặp/khuyết thiếu),
       mã hóa nhãn, phân chia tập dữ liệu (Train/Val/Test) theo tỷ lệ 70/10/20 có phân tầng (stratify),
       và chuẩn hóa các đặc trưng đầu vào bằng StandardScaler.
Tác giả: Nhóm 03 - Học viên xuất sắc
"""

import os
import sys

# Thiết lập mã hóa UTF-8 để hiển thị tiếng Việt trên console Windows không bị lỗi
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

def load_raw_data(file_path):
    """
    Tải dữ liệu thô từ file CSV.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu tại: {file_path}")
    
    # Dữ liệu rượu vang đỏ từ UCI dùng dấu phân tách là ';'
    df = pd.read_csv(file_path, sep=';')
    print(f"[INFO] Tải thành công dữ liệu từ: {file_path}")
    print(f"[INFO] Kích thước dữ liệu gốc: {df.shape[0]} dòng, {df.shape[1]} cột")
    return df

def clean_data(df):
    """
    Làm sạch dữ liệu: kiểm tra giá trị thiếu và xử lý các bản ghi trùng lặp.
    """
    df_cleaned = df.copy()
    
    # 1. Kiểm tra giá trị khuyết thiếu (Null/NaN)
    null_counts = df_cleaned.isnull().sum()
    if null_counts.sum() > 0:
        print("[WARNING] Tìm thấy giá trị bị khuyết thiếu:")
        print(null_counts[null_counts > 0])
        # Điền giá trị thiếu bằng trung vị (median) của từng cột để đảm bảo tính an toàn
        for col in df_cleaned.columns:
            if df_cleaned[col].isnull().sum() > 0:
                df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].median())
        print("[INFO] Đã xử lý các giá trị khuyết thiếu bằng phương pháp điền trung vị.")
    else:
        print("[INFO] Không phát hiện giá trị khuyết thiếu (Null/NaN) trong tập dữ liệu.")
        
    # 2. Kiểm tra và loại bỏ các bản ghi trùng lặp (Duplicates)
    duplicate_count = df_cleaned.duplicated().sum()
    if duplicate_count > 0:
        print(f"[INFO] Phát hiện {duplicate_count} bản ghi bị trùng lặp. Tiến hành loại bỏ...")
        df_cleaned = df_cleaned.drop_duplicates().reset_index(drop=True)
        print(f"[INFO] Kích thước dữ liệu sau khi loại bỏ trùng lặp: {df_cleaned.shape[0]} dòng")
    else:
        print("[INFO] Không phát hiện bản ghi trùng lặp.")
        
    return df_cleaned

def preprocess_and_split(df, test_size=0.2, val_size=0.125, random_state=42):
    """
    Tách đặc trưng (X) và nhãn (y), mã hóa nhãn từ 3-8 sang 0-5, 
    và phân chia dữ liệu thành các tập Train/Val/Test có phân tầng (stratified split).
    Tỷ lệ phân chia mặc định: 70% Train, 10% Val, 20% Test.
    Giải thích tỷ lệ:
      - Chia Test = 20% (còn lại 80% cho Train + Val)
      - Chia Val = 12.5% của 80% (tương đương 10% của tổng dữ liệu ban đầu)
      - Còn lại 70% cho Train.
    """
    # Các đặc trưng đầu vào (11 biến hóa lý)
    X = df.drop(columns=['quality'])
    # Nhãn mục tiêu (chất lượng rượu: 3, 4, 5, 6, 7, 8)
    y = df['quality']
    
    print("\n[INFO] Phân phối nhãn chất lượng gốc:")
    for val, count in y.value_counts().sort_index().items():
        print(f"  - Chất lượng {val}: {count} mẫu ({count/len(y)*100:.2f}%)")
        
    # Mã hóa nhãn: Đưa nhãn chất lượng [3, 4, 5, 6, 7, 8] về dạng chỉ mục [0, 1, 2, 3, 4, 5]
    # Keras sparse_categorical_crossentropy yêu cầu nhãn bắt đầu từ 0
    y_encoded = y - 3
    
    # Chia tập Test (20%)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
    )
    
    # Chia tập Val (10% tổng số mẫu, tức là 12.5% của tập temp)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size, random_state=random_state, stratify=y_temp
    )
    
    print(f"\n[INFO] Kích thước các tập dữ liệu sau khi phân chia:")
    print(f"  - Tập Huấn luyện (Train) : {X_train.shape[0]} mẫu ({X_train.shape[0]/len(df)*100:.1f}%)")
    print(f"  - Tập Xác thực (Val)      : {X_val.shape[0]} mẫu ({X_val.shape[0]/len(df)*100:.1f}%)")
    print(f"  - Tập Kiểm thử (Test)    : {X_test.shape[0]} mẫu ({X_test.shape[0]/len(df)*100:.1f}%)")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def scale_features(X_train, X_val, X_test, scaler_save_path=None):
    """
    Chuẩn hóa các đặc trưng số bằng StandardScaler (Z-score normalization).
    Lưu ý: Chỉ fit scaler trên tập huấn luyện X_train để tránh rò rỉ dữ liệu (data leakage).
    """
    scaler = StandardScaler()
    
    # Học trung bình và độ lệch chuẩn từ tập Train, sau đó áp dụng cho cả 3 tập
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Lưu scaler để tái sử dụng khi người dùng nhập dữ liệu dự đoán mới
    if scaler_save_path:
        os.makedirs(os.path.dirname(scaler_save_path), exist_ok=True)
        joblib.dump(scaler, scaler_save_path)
        print(f"[INFO] Đã lưu StandardScaler vào: {scaler_save_path}")
        
    # Chuyển đổi ngược lại thành DataFrame để dễ quản lý tên cột
    columns = X_train.columns
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=columns)
    X_val_scaled_df = pd.DataFrame(X_val_scaled, columns=columns)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=columns)
    
    return X_train_scaled_df, X_val_scaled_df, X_test_scaled_df

def save_processed_data(X_train, X_val, X_test, y_train, y_val, y_test, processed_dir):
    """
    Lưu trữ dữ liệu đã xử lý và chuẩn hóa thành các file CSV để phục vụ huấn luyện.
    """
    os.makedirs(processed_dir, exist_ok=True)
    
    X_train.to_csv(os.path.join(processed_dir, 'X_train.csv'), index=False)
    X_val.to_csv(os.path.join(processed_dir, 'X_val.csv'), index=False)
    X_test.to_csv(os.path.join(processed_dir, 'X_test.csv'), index=False)
    
    y_train.to_csv(os.path.join(processed_dir, 'y_train.csv'), index=False)
    y_val.to_csv(os.path.join(processed_dir, 'y_val.csv'), index=False)
    y_test.to_csv(os.path.join(processed_dir, 'y_test.csv'), index=False)
    
    print(f"[INFO] Đã lưu toàn bộ dữ liệu đã xử lý vào thư mục: {processed_dir}")

def run_preprocessing_pipeline(raw_path, processed_dir, scaler_path):
    """
    Chạy toàn bộ pipeline tiền xử lý dữ liệu.
    """
    print("="*60)
    print("BẮT ĐẦU QUY TRÌNH TIỀN XỬ LÝ DỮ LIỆU")
    print("="*60)
    
    # 1. Load data
    df_raw = load_raw_data(raw_path)
    
    # 2. Clean data
    df_cleaned = clean_data(df_raw)
    
    # 3. Split data
    X_train, X_val, X_test, y_train, y_val, y_test = preprocess_and_split(df_cleaned)
    
    # 4. Scale features
    X_train_scaled, X_val_scaled, X_test_scaled = scale_features(
        X_train, X_val, X_test, scaler_save_path=scaler_path
    )
    
    # 5. Save processed data
    save_processed_data(
        X_train_scaled, X_val_scaled, X_test_scaled, 
        y_train, y_val, y_test, 
        processed_dir
    )
    print("="*60)
    print("HOÀN THÀNH TIỀN XỬ LÝ DỮ LIỆU")
    print("="*60)
    
    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test

if __name__ == "__main__":
    # Test pipeline khi chạy trực tiếp file
    RAW_DATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/raw/winequality-red.csv"))
    PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/processed"))
    SCALER_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/processed/scaler.pkl"))
    
    run_preprocessing_pipeline(RAW_DATA_PATH, PROCESSED_DIR, SCALER_PATH)
