# -*- coding: utf-8 -*-
"""
Module: model.py
Mô tả: Định nghĩa kiến trúc mạng nơ-ron nhân tạo (ANN) phục vụ phân loại nhiều lớp.
       Cho phép cấu hình động số lượng lớp ẩn, số nơ-ron, tỉ lệ Dropout và tốc độ học (learning rate).
Tác giả: Nhóm 03 - Học viên xuất sắc
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.optimizers import Adam

def build_ann_model(input_dim, num_classes, hidden_units=[64, 32], dropout_rate=0.2, learning_rate=0.001):
    """
    Xây dựng và biên dịch mô hình mạng ANN (Artificial Neural Network) phân loại nhiều lớp.
    
    Tham số:
    - input_dim (int): Số chiều đặc trưng đầu vào (ở đây là 11 biến hóa lý).
    - num_classes (int): Số lớp phân loại ở đầu ra (ở đây là 6 lớp chất lượng rượu).
    - hidden_units (list): Danh sách số nơ-ron cho mỗi lớp ẩn (ví dụ: [64, 32]).
    - dropout_rate (float): Tỷ lệ Dropout để chống quá khớp (overfitting).
    - learning_rate (float): Tốc độ học của thuật toán tối ưu Adam.
    
    Trả về:
    - model (keras.Model): Mô hình mạng ANN đã được biên dịch hoàn chỉnh.
    """
    model = Sequential()
    
    # 1. Định nghĩa Input Layer sử dụng Keras Input
    model.add(Input(shape=(input_dim,)))
    
    # 2. Xây dựng các lớp ẩn (Hidden Layers)
    for i, units in enumerate(hidden_units):
        model.add(Dense(units, kernel_initializer='he_normal'))
        # Áp dụng Batch Normalization để ổn định phân phối đầu vào của mỗi lớp, giúp hội tụ nhanh hơn
        model.add(BatchNormalization())
        # Hàm kích hoạt phi tuyến ReLU
        model.add(tf.keras.layers.Activation('relu'))
        # Dropout ngẫu nhiên các nơ-ron để ngăn ngừa overfitting
        if dropout_rate > 0:
            model.add(Dropout(dropout_rate))
            
    # 3. Lớp đầu ra (Output Layer)
    # Dùng hàm kích hoạt Softmax cho bài toán phân loại nhiều lớp (Multi-class Classification)
    model.add(Dense(num_classes, activation='softmax'))
    
    # 4. Biên dịch mô hình (Compile)
    # optimizer: Adam là thuật toán tối ưu dựa trên độ dốc thích nghi rất hiệu quả cho ANN
    # loss: sparse_categorical_crossentropy do nhãn đích dạng số nguyên (0 đến 5)
    # metrics: accuracy để theo dõi tỷ lệ dự đoán đúng
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

if __name__ == "__main__":
    # Test thử kiến trúc mô hình trực tiếp
    model = build_ann_model(input_dim=11, num_classes=6, hidden_units=[64, 32], dropout_rate=0.2)
    model.summary()
