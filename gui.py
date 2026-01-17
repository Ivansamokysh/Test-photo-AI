import sys
import torch
from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QPushButton,
    QCheckBox,
    QMessageBox,
    QLineEdit,
    QLabel,
    QProgressBar,
    QFileDialog
)

# THREAD

from PyQt6.QtCore import QThread, pyqtSignal
class GenerateThread(QThread):
    progress = pyqtSignal(int)
    finished = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, prompt: str, precision: str, lora_path: str | None):
        super().__init__()
        self.prompt = prompt
        self.precision = precision
        self.lora_path = lora_path

    def run(self):
        try:
            from generator import generate_image

            def progress_callback(step, total_steps):
                percent = int(step / total_steps * 100)
                self.progress.emit(percent)

            generate_image(
                prompt=self.prompt,
                precision=self.precision,
                lora_path=self.lora_path,
                progress_callback=progress_callback
            )


            self.progress.emit(100)
            self.finished.emit()

        except Exception as e:
            self.error.emit(str(e))

# GUI

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()

        self.lora_path = None
        self.thread = None

        self.setWindowTitle("Chat Ivan")
        self.resize(420, 460)

        # -------- PROMPT --------
        self.promptLabel = QLabel("Prompt:", self)
        self.promptLabel.move(10, 10)

        self.promptInput = QLineEdit(self)
        self.promptInput.setPlaceholderText(
            "cyberpunk cat, neon lights, ultra detailed"
        )
        self.promptInput.setGeometry(10, 35, 400, 30)

        # -------- BUTTONS --------
        self.startBtn = QPushButton("Створити зображення", self)
        self.startBtn.setGeometry(10, 80, 400, 60)
        self.startBtn.clicked.connect(self.start_clicked)

        self.loraBtn = QPushButton("Завантажити LoRA", self)
        self.loraBtn.setGeometry(10, 150, 400, 50)
        self.loraBtn.clicked.connect(self.load_lora)

        self.infoBtn = QPushButton("Інформація", self)
        self.infoBtn.setGeometry(10, 390, 400, 50)
        self.infoBtn.clicked.connect(self.info_box)

        # -------- PROGRESS --------
        self.progressBar = QProgressBar(self)
        self.progressBar.setGeometry(10, 300, 400, 25)
        self.progressBar.setValue(0)

        # -------- PRECISION --------
        self.checkbox_fp32 = QCheckBox("float32", self)
        self.checkbox_fp32.move(10, 340)

        self.checkbox_fp16 = QCheckBox("float16", self)
        self.checkbox_fp16.move(150, 340)
        self.checkbox_fp16.setChecked(True)

        self.checkbox_bf16 = QCheckBox("bfloat16", self)
        self.checkbox_bf16.move(290, 340)

    def info_box(self):
        QMessageBox.information(
            self,
            "Інформація",
            "Stable Diffusion генерація зображень\nАвтор: Ivan"
        )

    def load_lora(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Вибрати LoRA",
            "",
            "LoRA files (*.safetensors *.pt)"
        )
        if file_path:
            self.lora_path = file_path
            QMessageBox.information(
                self,
                "LoRA",
                f"LoRA завантажено:\n{file_path}"
            )

    def start_clicked(self):
        prompt = self.promptInput.text().strip()
        if not prompt:
            QMessageBox.warning(self, "Помилка", "Введи prompt")
            return

        if self.checkbox_fp32.isChecked():
            precision = "float32"
        elif self.checkbox_fp16.isChecked():
            precision = "float16"
        else:
            precision = "bfloat16"

        self.progressBar.setValue(0)
        self.startBtn.setEnabled(False)

        self.thread = GenerateThread(
            prompt=prompt,
            precision=precision,
            lora_path=self.lora_path
        )

        self.thread.progress.connect(self.progressBar.setValue)
        self.thread.finished.connect(self.generation_done)
        self.thread.error.connect(self.generation_error)

        self.thread.start()

    def generation_done(self):
        self.startBtn.setEnabled(True)
        QMessageBox.information(
            self,
            "Готово",
            "Зображення збережено як result.png"
        )

    def generation_error(self, error_text):
        self.startBtn.setEnabled(True)
        QMessageBox.critical(self, "Помилка", error_text)

#  START

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
