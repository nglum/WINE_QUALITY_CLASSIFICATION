# -*- coding: utf-8 -*-
"""
File: main.py
Mô tả: Điểm chạy chính của dự án. Giao diện dòng lệnh (CLI) tương tác chuyên nghiệp,
       được định dạng đẹp mắt bằng thư viện 'rich'.
Tác giả: Nhóm 03 - Học viên xuất sắc
"""

import os
import sys

# Thiết lập mã hóa UTF-8 để hiển thị tiếng Việt trên console Windows không bị lỗi
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import json
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

# Import các thư viện giao diện đẹp mắt
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.prompt import Prompt, Confirm
from rich import print as rprint

# Import các module tự xây dựng từ package src
# Đảm bảo python có thể tìm thấy các module trong thư mục src
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from src.data_preprocessing import run_preprocessing_pipeline
from src.train import run_hyperparameter_sweep, train_best_model
from src.evaluate import evaluate_on_test, plot_training_history

# Khởi tạo console hiển thị của Rich
console = Console()

# Đường dẫn mặc định trong dự án
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "winequality-red.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
SCALER_PATH = os.path.join(PROCESSED_DIR, "scaler.pkl")
SWEEP_RESULTS_PATH = os.path.join(PROCESSED_DIR, "sweep_results.json")
BEST_MODEL_PATH = os.path.join(PROCESSED_DIR, "best_model.keras")
FIGURES_DIR = os.path.join(BASE_DIR, "report", "figures")

def display_banner():
    """
    Hiển thị banner chào mừng dự án.
    """
    console.clear()
    banner = """
  [bold red]██████╗ ████████╗██╗     ███╗   ██╗██╗  ██╗ ██████╗ ███╗   ███╗██████╗ ██████╗ [/bold red]
  [bold red]██╔══██╗╚══██╔══╝██║     ████╗  ██║██║  ██║██╔═══██╗████╗ ████║╚════██╗╚════██╗[/bold red]
  [bold yellow]██████╔╝   ██║   ██║     ██╔██╗ ██║███████║██║   ██║██╔████╔██║ █████╔╝ █████╔╝[/bold yellow]
  [bold yellow]██╔══██╗   ██║   ██║     ██║╚██╗██║██╔══██║██║   ██║██║╚██╔╝██║ ╚═══██╗ ╚═══██╗[/bold yellow]
  [bold green]██████╔╝   ██║   ███████╗██║ ╚████║██║  ██║╚██████╔╝██║ ╚═╝ ██║██████╔╝██████╔╝[/bold green]
  [bold green]╚══════╝   ╚═╝   ╚══════╝╚═╝  ╚═══╝╚═╝  ╚═╝ ╚═════╝ ╚═╝     ╚═╝╚═════╝ ╚═════╝ [/bold green]
    """
    console.print(banner)
    console.print(Panel(
        "[bold green]ĐỀ TÀI 3: PHÂN LOẠI CHẤT LƯỢNG RƯỢU VANG (WINE QUALITY CLASSIFICATION)[/bold green]\n"
        "[italic cyan]Xây dựng mạng Nơ-ron nhân tạo (ANN) phục vụ phân loại đa lớp chất lượng rượu vang đỏ.[/italic cyan]\n"
        "[bold white]Thực hiện bởi: Nhóm 03 - Lớp Học phần Trí tuệ Nhân tạo[/bold white]",
        title="[bold yellow]BÀI TẬP LỚN MÔN TRÍ TUỆ NHÂN TẠO[/bold yellow]",
        border_style="yellow",
        expand=False
    ))

def print_menu():
    """
    Hiển thị menu chức năng của chương trình.
    """
    table = Table(title="[bold cyan]DANH MỤC CHỨC NĂNG HỆ THỐNG[/bold cyan]", show_header=True, header_style="bold magenta")
    table.add_column("Lựa chọn", style="bold green", width=10, justify="center")
    table.add_column("Tên chức năng", style="bold white")
    
    table.add_row("1", "Tải và Tiền xử lý dữ liệu (Download & Preprocess Data)")
    table.add_row("2", "Thực nghiệm quét siêu tham số (Hyperparameter Sweep)")
    table.add_row("3", "Huấn luyện mô hình tối ưu (Train Best ANN Model)")
    table.add_row("4", "Đánh giá mô hình trên tập Kiểm thử (Evaluate Model)")
    table.add_row("5", "Dự đoán cấp chất lượng cho mẫu rượu mới (Predict Quality)")
    table.add_row("6", "Thoát chương trình (Exit)")
    
    console.print(table)

def handle_preprocess():
    """
    Gọi pipeline tiền xử lý dữ liệu.
    """
    with console.status("[bold green]Đang thực hiện tiền xử lý dữ liệu...", spinner="dots"):
        try:
            run_preprocessing_pipeline(RAW_DATA_PATH, PROCESSED_DIR, SCALER_PATH)
            rprint("\n[bold green]✔ Tiền xử lý dữ liệu thành công![/bold green]")
            rprint(f"Dữ liệu đã được lưu trữ tại: [cyan]{PROCESSED_DIR}[/cyan]")
        except Exception as e:
            rprint(f"\n[bold red]✖ Lỗi tiền xử lý dữ liệu: {str(e)}[/bold red]")
            
    input("\nNhấn Enter để quay lại menu chính...")

def handle_sweep():
    """
    Chạy thực nghiệm quét siêu tham số.
    """
    if not os.path.exists(os.path.join(PROCESSED_DIR, "X_train.csv")):
        rprint("[bold red]⚠ Cảnh báo: Dữ liệu chưa được tiền xử lý! Vui lòng chọn chức năng 1 trước.[/bold red]")
        input("\nNhấn Enter để quay lại...")
        return
        
    with console.status("[bold yellow]Đang chạy thực nghiệm quét siêu tham số (Quá trình này có thể mất vài phút)...", spinner="bouncingBar"):
        try:
            results, best_cfg = run_hyperparameter_sweep(PROCESSED_DIR, SWEEP_RESULTS_PATH)
            
            # Hiển thị bảng so sánh kết quả thực nghiệm
            table = Table(title="[bold yellow]BẢNG SO SÁNH KẾT QUẢ THỰC NGHIỆM SIÊU THAM SỐ[/bold yellow]")
            table.add_column("Cấu hình", style="cyan")
            table.add_column("Kiến trúc", style="magenta")
            table.add_column("LR", style="green")
            table.add_column("Dropout", style="green")
            table.add_column("Class Ws", style="blue")
            table.add_column("Epoch tối ưu", style="white", justify="right")
            table.add_column("Train Loss/Acc", style="white")
            table.add_column("Val Loss/Acc", style="yellow")
            
            for r in results:
                table.add_row(
                    r["config_id"],
                    r["hidden_units"],
                    str(r["learning_rate"]),
                    str(r["dropout_rate"]),
                    "Bật" if r["use_class_weight"] else "Tắt",
                    str(r["best_epoch"]),
                    f"{r['train_loss']:.4f} / {r['train_acc']*100:.2f}%",
                    f"{r['val_loss']:.4f} / {r['val_acc']*100:.2f}%"
                )
            console.print("\n")
            console.print(table)
            
            rprint(f"\n[bold green]✔ Quét siêu tham số hoàn thành! Kết quả chi tiết đã lưu tại: [cyan]{SWEEP_RESULTS_PATH}[/cyan][/bold green]")
            rprint(f"[bold green]Cấu hình đem lại Val Loss nhỏ nhất: [yellow]{best_cfg['id']}[/yellow][/bold green]")
        except Exception as e:
            rprint(f"\n[bold red]✖ Lỗi trong quá trình quét siêu tham số: {str(e)}[/bold red]")
            
    input("\nNhấn Enter để quay lại menu chính...")

def handle_train_best():
    """
    Huấn luyện mô hình tối ưu.
    """
    if not os.path.exists(SWEEP_RESULTS_PATH):
        rprint("[bold red]⚠ Cảnh báo: Chưa có kết quả quét siêu tham số! Chương trình sẽ dùng cấu hình mặc định (Cấu hình 1).[/bold red]")
        best_cfg = {
            "id": "Cấu hình 1 (Standard)",
            "hidden_units": [64, 32],
            "learning_rate": 0.001,
            "dropout_rate": 0.2,
            "batch_size": 32,
            "use_class_weight": True,
            "epochs": 100
        }
    else:
        try:
            with open(SWEEP_RESULTS_PATH, 'r', encoding='utf-8') as f:
                results = json.load(f)
            best_idx = np.argmin([r['val_loss'] for r in results])
            # Tạo lại object config tương ứng
            config_id = results[best_idx]['config_id']
            # Phục hồi cấu hình dựa trên tên cấu hình
            if "Cấu hình 1" in config_id:
                best_cfg = {"id": config_id, "hidden_units": [64, 32], "learning_rate": 0.001, "dropout_rate": 0.2, "batch_size": 32, "use_class_weight": True, "epochs": 100}
            elif "Cấu hình 2" in config_id:
                best_cfg = {"id": config_id, "hidden_units": [64, 32], "learning_rate": 0.001, "dropout_rate": 0.2, "batch_size": 32, "use_class_weight": False, "epochs": 100}
            elif "Cấu hình 3" in config_id:
                best_cfg = {"id": config_id, "hidden_units": [128, 64, 32], "learning_rate": 0.001, "dropout_rate": 0.3, "batch_size": 32, "use_class_weight": True, "epochs": 100}
            elif "Cấu hình 4" in config_id:
                best_cfg = {"id": config_id, "hidden_units": [64, 32], "learning_rate": 0.01, "dropout_rate": 0.2, "batch_size": 64, "use_class_weight": True, "epochs": 100}
            else:
                best_cfg = {"id": config_id, "hidden_units": [128, 128], "learning_rate": 0.0005, "dropout_rate": 0.1, "batch_size": 32, "use_class_weight": True, "epochs": 100}
        except Exception as e:
            rprint(f"[bold red]Lỗi đọc kết quả quét siêu tham số: {str(e)}. Sử dụng cấu hình mặc định.[/bold red]")
            best_cfg = {"id": "Cấu hình 1 (Standard)", "hidden_units": [64, 32], "learning_rate": 0.001, "dropout_rate": 0.2, "batch_size": 32, "use_class_weight": True, "epochs": 100}

    with console.status("[bold green]Đang huấn luyện mô hình ANN tối ưu...", spinner="aesthetic"):
        try:
            model, history = train_best_model(PROCESSED_DIR, best_cfg, BEST_MODEL_PATH)
            
            # Vẽ và lưu biểu đồ Loss & Accuracy
            plot_training_history(history, FIGURES_DIR)
            rprint(f"\n[bold green]✔ Huấn luyện mô hình tối ưu hoàn tất![/bold green]")
            rprint(f"Mô hình đã được lưu tại: [cyan]{BEST_MODEL_PATH}[/cyan]")
            rprint(f"Các biểu đồ lịch sử huấn luyện đã được xuất vào thư mục báo cáo: [cyan]{FIGURES_DIR}[/cyan]")
        except Exception as e:
            rprint(f"\n[bold red]✖ Lỗi trong quá trình huấn luyện: {str(e)}[/bold red]")
            
    input("\nNhấn Enter để quay lại menu chính...")

def handle_evaluate():
    """
    Đánh giá mô hình trên tập Test.
    """
    if not os.path.exists(BEST_MODEL_PATH):
        rprint("[bold red]⚠ Cảnh báo: Chưa tìm thấy mô hình được huấn luyện! Vui lòng chọn chức năng 3 trước.[/bold red]")
        input("\nNhấn Enter để quay lại...")
        return
        
    with console.status("[bold magenta]Đang tiến hành dự đoán và đánh giá hiệu năng trên tập Kiểm thử...", spinner="runner"):
        try:
            acc, report = evaluate_on_test(BEST_MODEL_PATH, PROCESSED_DIR, FIGURES_DIR)
            
            # Hiển thị bảng tóm tắt chỉ số các lớp
            table = Table(title="[bold magenta]TÓM TẮT CHỈ SỐ THEO TỪNG CẤP CHẤT LƯỢNG (TEST SET)[/bold magenta]")
            table.add_column("Cấp chất lượng", style="cyan")
            table.add_column("Precision (Độ chính xác)", style="green", justify="right")
            table.add_column("Recall (Độ phủ)", style="yellow", justify="right")
            table.add_column("F1-Score (Điểm F1)", style="magenta", justify="right")
            table.add_column("Hỗ trợ (Support)", style="white", justify="right")
            
            for i in range(6):
                class_key = f"Quality {i+3}"
                if class_key in report:
                    metrics = report[class_key]
                    table.add_row(
                        f"Chất lượng {i+3}",
                        f"{metrics['precision']*100:.2f}%",
                        f"{metrics['recall']*100:.2f}%",
                        f"{metrics['f1-score']*100:.2f}%",
                        str(int(metrics['support']))
                    )
                    
            console.print("\n")
            console.print(table)
            rprint(f"[bold white]Độ chính xác tổng thể (Accuracy): [green]{acc*100:.2f}%[/green][/bold white]")
            rprint(f"Biểu đồ ma trận nhầm lẫn đã được lưu tại: [cyan]{FIGURES_DIR}/confusion_matrix.png[/cyan]")
        except Exception as e:
            rprint(f"\n[bold red]✖ Lỗi đánh giá mô hình: {str(e)}[/bold red]")
            
    input("\nNhấn Enter để quay lại menu chính...")

def handle_predict():
    """
    Dự đoán chất lượng rượu cho một mẫu hóa lý mới.
    """
    if not os.path.exists(BEST_MODEL_PATH) or not os.path.exists(SCALER_PATH):
        rprint("[bold red]⚠ Cảnh báo: Thiếu mô hình (best_model.keras) hoặc bộ chuẩn hóa (scaler.pkl)! Vui lòng tiền xử lý và huấn luyện trước.[/bold red]")
        input("\nNhấn Enter để quay lại...")
        return
        
    try:
        # Load mô hình và bộ chuẩn hóa
        model = tf.keras.models.load_model(BEST_MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
    except Exception as e:
        rprint(f"[bold red]Lỗi tải mô hình/scaler: {str(e)}[/bold red]")
        input("\nNhấn Enter để quay lại...")
        return
        
    console.print("\n[bold cyan]=== DỰ ĐOÁN CHẤT LƯỢNG RƯỢU VANG MẪU MỚI ===[/bold cyan]")
    console.print("[italic white]Nhập giá trị của 11 chỉ số hóa lý dưới đây. Ấn Enter để chọn giá trị mẫu mặc định (Mẫu rượu chất lượng 6 thực tế).[/italic white]\n")
    
    # 11 Đặc trưng vật lý hóa học của rượu vang kèm mẫu mặc định (ở đây chọn 1 mẫu thực tế chất lượng 6)
    features_desc = [
        ("Fixed Acidity (Độ axit cố định) [g/dm³]", "7.4"),
        ("Volatile Acidity (Axit bay hơi) [g/dm³]", "0.70"),
        ("Citric Acid (Axit citric) [g/dm³]", "0.0"),
        ("Residual Sugar (Đường dư) [g/dm³]", "1.9"),
        ("Chlorides (Muối clorua) [g/dm³]", "0.076"),
        ("Free Sulfur Dioxide (Lưu huỳnh điôxít tự do) [mg/dm³]", "11.0"),
        ("Total Sulfur Dioxide (Tổng lưu huỳnh điôxít) [mg/dm³]", "34.0"),
        ("Density (Tỷ trọng) [g/cm³]", "0.9978"),
        ("pH (Độ pH)", "3.51"),
        ("Sulphates (Hàm lượng sunfat) [g/dm³]", "0.56"),
        ("Alcohol (Nồng độ cồn) [% vol]", "9.4")
    ]
    
    input_values = []
    for desc, default in features_desc:
        val_str = Prompt.ask(f"[bold white]{desc}[/bold white]", default=default)
        try:
            input_values.append(float(val_str))
        except ValueError:
            rprint("[bold red]Giá trị không hợp lệ! Đã áp dụng giá trị mặc định.[/bold red]")
            input_values.append(float(default))
            
    # Chuyển đổi thành mảng 2D cho scaler
    sample = np.array([input_values])
    
    # Chuẩn hóa mẫu nhập vào sử dụng scaler của tập huấn luyện
    sample_scaled = scaler.transform(sample)
    
    # Dự đoán phân phối xác suất bằng ANN
    probs = model.predict(sample_scaled, verbose=0)[0]
    
    # Lấy nhãn có xác suất cao nhất
    pred_class = np.argmax(probs)
    pred_quality = pred_class + 3 # nhãn thực tế = class + 3
    
    console.print("\n" + "="*50)
    console.print(f"[bold green]KẾT QUẢ DỰ BÁO CỦA MẠNG ANN:[/bold green]")
    console.print(f"Cấp độ chất lượng dự đoán: [bold yellow]LỚP {pred_quality}[/bold yellow] (Thang điểm từ 3 đến 8)")
    console.print("="*50)
    
    # Hiển thị phân phối xác suất chi tiết dưới dạng bảng
    prob_table = Table(title="Phân phối xác suất dự đoán chi tiết:")
    prob_table.add_column("Cấp chất lượng", style="cyan")
    prob_table.add_column("Xác suất dự đoán (%)", style="magenta", justify="right")
    prob_table.add_column("Trực quan hóa", style="green")
    
    for i, prob in enumerate(probs):
        bar_len = int(prob * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)
        style_flag = "[bold yellow]" if i == pred_class else ""
        end_flag = "[/bold yellow]" if i == pred_class else ""
        prob_table.add_row(
            f"{style_flag}Chất lượng {i+3}{end_flag}",
            f"{style_flag}{prob*100:.2f}%{end_flag}",
            f"{style_flag}{bar}{end_flag}"
        )
        
    console.print(prob_table)
    input("\nNhấn Enter để quay lại menu chính...")

def main():
    """
    Hàm khởi động chính của ứng dụng.
    """
    # Tạo cấu trúc thư mục nếu chưa tồn tại
    os.makedirs(os.path.join(BASE_DIR, "data", "raw"), exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, "data", "processed"), exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, "report", "figures"), exist_ok=True)
    
    while True:
        display_banner()
        print_menu()
        
        choice = Prompt.ask("\nNhập lựa chọn của bạn (1-6)", choices=["1", "2", "3", "4", "5", "6"])
        
        if choice == "1":
            handle_preprocess()
        elif choice == "2":
            handle_sweep()
        elif choice == "3":
            handle_train_best()
        elif choice == "4":
            handle_evaluate()
        elif choice == "5":
            handle_predict()
        elif choice == "6":
            if Confirm.ask("\nBạn có chắc chắn muốn thoát chương trình?"):
                rprint("[bold green]Tạm biệt! Chúc bạn bảo vệ bài tập lớn đạt kết quả xuất sắc![/bold green]")
                break

if __name__ == "__main__":
    main()
