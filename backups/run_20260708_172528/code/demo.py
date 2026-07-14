import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk


MODEL_CHOICES = {
    "BiLSTM": "lstm",
    "Logistic Regression": "lr",
    "Tự động chọn theo file so sánh": "auto",
}

SAMPLE_TEXTS = [
    "Hướng dẫn viên rất nhiệt tình, lịch trình hợp lý, cảnh đẹp và đồ ăn ngon.",
    "Xe hơi cũ, khách sạn không sạch, nhưng phong cảnh khá đẹp.",
    "Tour bình thường, đồ ăn tạm ổn, giá cả chấp nhận được.",
]


class DemoApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Demo phân tích bình luận tour")
        self.root.geometry("880x620")
        self.root.minsize(760, 540)
        self.predictor_cache = {}
        self.live_demo = None
        self.preprocess_text = None
        self.sample_index = 0

        self.model_var = tk.StringVar(value="BiLSTM")
        self.status_var = tk.StringVar(value="Sẵn sàng nhập bình luận.")

        self.configure_style()
        self.build_ui()

    def configure_style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#f6f7fb")
        style.configure("Header.TLabel", background="#f6f7fb", foreground="#172033", font=("Arial", 20, "bold"))
        style.configure("Sub.TLabel", background="#f6f7fb", foreground="#4b5563", font=("Arial", 11))
        style.configure("TLabel", background="#f6f7fb", foreground="#172033", font=("Arial", 11))
        style.configure("TButton", font=("Arial", 11), padding=(14, 8))
        style.configure("Accent.TButton", background="#2563eb", foreground="white", font=("Arial", 11, "bold"))
        style.map("Accent.TButton", background=[("active", "#1d4ed8")])
        style.configure("Treeview", font=("Arial", 11), rowheight=30)
        style.configure("Treeview.Heading", font=("Arial", 11, "bold"))

    def build_ui(self):
        main = ttk.Frame(self.root, padding=22)
        main.pack(fill="both", expand=True)

        ttk.Label(main, text="Demo ABSA bình luận tour du lịch", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            main,
            text="Nhập một bình luận, chọn mô hình và xem khía cạnh cùng cảm xúc dự đoán. BiLSTM phù hợp hơn khi demo câu ngắn.",
            style="Sub.TLabel",
        ).pack(anchor="w", pady=(4, 18))

        top = ttk.Frame(main)
        top.pack(fill="x", pady=(0, 12))
        ttk.Label(top, text="Mô hình:").pack(side="left")
        model_box = ttk.Combobox(
            top,
            textvariable=self.model_var,
            values=list(MODEL_CHOICES),
            state="readonly",
            width=32,
        )
        model_box.pack(side="left", padx=(10, 12))
        ttk.Button(top, text="Câu mẫu", command=self.use_sample).pack(side="left", padx=(0, 8))
        ttk.Button(top, text="Xóa", command=self.clear).pack(side="left")

        ttk.Label(main, text="Bình luận cần phân tích:").pack(anchor="w")
        self.input_box = scrolledtext.ScrolledText(
            main,
            height=7,
            wrap="word",
            font=("Arial", 12),
            padx=12,
            pady=12,
            relief="solid",
            borderwidth=1,
        )
        self.input_box.pack(fill="x", pady=(7, 12))
        self.input_box.insert("1.0", SAMPLE_TEXTS[0])

        actions = ttk.Frame(main)
        actions.pack(fill="x", pady=(0, 16))
        ttk.Button(actions, text="Phân tích", style="Accent.TButton", command=self.analyze).pack(side="left")
        ttk.Label(actions, textvariable=self.status_var, style="Sub.TLabel").pack(side="left", padx=(14, 0))

        ttk.Label(main, text="Kết quả dự đoán:").pack(anchor="w")
        columns = ("aspect", "aspect_probability", "sentiment", "sentiment_probability")
        self.result_table = ttk.Treeview(main, columns=columns, show="headings", height=8)
        self.result_table.heading("aspect", text="Khía cạnh")
        self.result_table.heading("aspect_probability", text="Xác suất khía cạnh")
        self.result_table.heading("sentiment", text="Cảm xúc")
        self.result_table.heading("sentiment_probability", text="Xác suất cảm xúc")
        self.result_table.column("aspect", width=300, anchor="w")
        self.result_table.column("aspect_probability", width=150, anchor="center")
        self.result_table.column("sentiment", width=170, anchor="center")
        self.result_table.column("sentiment_probability", width=150, anchor="center")
        self.result_table.pack(fill="both", expand=True, pady=(7, 0))

    def load_demo_modules(self):
        if self.live_demo is None or self.preprocess_text is None:
            self.status_var.set("Đang nạp thư viện và mô hình...")
            self.root.update_idletasks()
            import live_demo
            from preprocess import preprocess_text

            self.live_demo = live_demo
            self.preprocess_text = preprocess_text

    def selected_model_key(self):
        self.load_demo_modules()
        value = MODEL_CHOICES[self.model_var.get()]
        if value != "auto":
            return value
        model_key = self.live_demo.choose_model()
        if model_key is None:
            raise RuntimeError("Chưa có mô hình phù hợp. Hãy huấn luyện mô hình trước.")
        return model_key

    def get_predictor(self, model_key):
        self.load_demo_modules()
        if model_key not in self.predictor_cache:
            self.status_var.set(f"Đang nạp mô hình {self.live_demo.MODEL_INFO[model_key][0]}...")
            self.root.update_idletasks()
            self.predictor_cache[model_key] = self.live_demo.load_predictor(model_key)
        return self.predictor_cache[model_key]

    def analyze(self):
        text = self.input_box.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Thiếu bình luận", "Bạn hãy nhập bình luận trước khi phân tích.")
            return

        for item in self.result_table.get_children():
            self.result_table.delete(item)

        try:
            self.load_demo_modules()
            if not self.preprocess_text(text):
                messagebox.showwarning("Thiếu bình luận", "Bạn hãy nhập bình luận trước khi phân tích.")
                return
            model_key = self.selected_model_key()
            predictor, threshold = self.get_predictor(model_key)
            results = predictor(text)
        except Exception as error:
            self.status_var.set("Không thể phân tích.")
            messagebox.showerror("Lỗi", str(error))
            return

        for result in results:
            self.result_table.insert(
                "",
                "end",
                values=(
                    self.live_demo.ASPECT_DISPLAY.get(result["aspect"], result["aspect"]),
                    f"{result['aspect_probability'] * 100:.2f}%",
                    self.live_demo.SENTIMENT_DISPLAY.get(result["sentiment"], result["sentiment"]),
                    f"{result['sentiment_probability'] * 100:.2f}%",
                ),
            )

        model_name = self.live_demo.MODEL_INFO[model_key][0]
        self.status_var.set(f"Đã phân tích bằng {model_name}, ngưỡng khía cạnh {threshold:.2f}.")

    def use_sample(self):
        self.sample_index = (self.sample_index + 1) % len(SAMPLE_TEXTS)
        self.input_box.delete("1.0", "end")
        self.input_box.insert("1.0", SAMPLE_TEXTS[self.sample_index])

    def clear(self):
        self.input_box.delete("1.0", "end")
        for item in self.result_table.get_children():
            self.result_table.delete(item)
        self.status_var.set("Đã xóa nội dung.")


def main():
    root = tk.Tk()
    DemoApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
