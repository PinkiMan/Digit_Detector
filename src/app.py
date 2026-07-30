__author__ = "Pinkas Matěj"
__maintainer__ = "Pinkas Matěj"
__email__ = "pinkas.matej@gmail.com"
__created__ = "28/07/2026"
__date__ = "28/07/2026"
__status__ = "Prototype"
__version__ = "0.1.0"
__copyright__ = ""
__license__ = ""
__credits__ = []

"""
Project: Digit_Detector
Filename: app.py
Directory: src/
"""

import tkinter as tk
import customtkinter as ctk
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageDraw
from pathlib import Path

from model import MNISTConvNet

ctk.set_appearance_mode("dark")


class DigitRecognizerApp(ctk.CTk):
    """Modern Dashboard GUI for real-time handwritten digit recognition."""
    def __init__(self):
        super().__init__()

        # Color Palette
        self.colors = {
            "bg_main": "#0b0f19",
            "bg_card": "#111622",
            "border": "#1f2937",
            "accent_orange": "#f97316",
            "accent_orange_hover": "#ea580c",
            "accent_blue": "#3b82f6",
            "accent_green": "#10b981",
            "accent_red": "#ef4444",
            "text_main": "#f3f4f6",
            "text_muted": "#9ca3af"
        }

        self.title("Digit Detector Inference")
        self.geometry("720x520")
        self.resizable(False, False)

        self.overrideredirect(True) # remove system title bar

        # rounded corners on Windows
        transparent_color = "#000001"
        self.configure(fg_color=transparent_color)
        self.wm_attributes("-transparentcolor", transparent_color)

        self._drag_x = 0
        self._drag_y = 0

        self.canvas_size = 280
        self.brush_size = 18
        self.last_x = None
        self.last_y = None

        self._init_model()
        self._setup_ui()
        self._reset_canvas_memory()

    def _init_model(self) -> None:
        """Initializes the PyTorch model and loads pre-trained weights."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MNISTConvNet().to(self.device)

        model_path = Path(__file__).resolve().parent.parent / "data" / "model" / "mnist_cnn.pth"
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}. Please run training first.")

        self.model.load_state_dict(torch.load(model_path, weights_only=True))
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

    def _setup_ui(self) -> None:
        """Sets up the dashboard layout and widgets."""

        # main rounded container
        self.main_container = ctk.CTkFrame(
            self, fg_color=self.colors["bg_main"],
            corner_radius=20, border_width=1, border_color=self.colors["border"]
        )
        self.main_container.pack(fill="both", expand=True)

        self.main_container.grid_columnconfigure(0, weight=1)
        self.main_container.grid_rowconfigure(0, weight=0)
        self.main_container.grid_rowconfigure(1, weight=1)

        # custom title bar
        self.title_bar = ctk.CTkFrame(self.main_container, fg_color="transparent", height=40)
        self.title_bar.grid(row=0, column=0, sticky="ew", padx=15, pady=(15, 0))

        self.title_bar.bind("<ButtonPress-1>", self._start_move)
        self.title_bar.bind("<B1-Motion>", self._do_move)

        # main header
        self.header_label = ctk.CTkLabel(
            self.title_bar, text="REAL-TIME MODEL INFERENCE",
            font=ctk.CTkFont(size=20, weight="bold"), text_color=self.colors["text_muted"]
        )
        self.header_label.pack(side="left", padx=5, pady=0)

        self.header_label.bind("<ButtonPress-1>", self._start_move)
        self.header_label.bind("<B1-Motion>", self._do_move)

        # custom close button
        self.btn_close = ctk.CTkButton(
            self.title_bar, text="✕", width=36, height=36,
            fg_color=self.colors["accent_red"],
            text_color="#ffffff",
            hover_color="#b91c1c",
            corner_radius=0,
            font=ctk.CTkFont(size=18, weight="bold"),
            command=self.destroy
        )
        self.btn_close.pack(side="right")

        # main content
        self.content_area = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.content_area.grid(row=1, column=0, sticky="nsew", padx=35, pady=(20, 35))
        self.content_area.grid_columnconfigure(0, weight=1)
        self.content_area.grid_columnconfigure(1, weight=1)

        # draw pad
        self.card_draw = ctk.CTkFrame(
            self.content_area, fg_color=self.colors["bg_card"],
            border_color=self.colors["border"], border_width=1, corner_radius=8
        )
        self.card_draw.grid(row=0, column=0, sticky="nsew", padx=(0, 15))

        # card header
        self.lbl_draw = ctk.CTkLabel(
            self.card_draw, text="DRAWING PAD",
            font=ctk.CTkFont(size=16, weight="bold"), text_color=self.colors["accent_orange"]
        )
        self.lbl_draw.pack(anchor="w", padx=20, pady=(20, 5))

        self.lbl_draw_sub = ctk.CTkLabel(
            self.card_draw, text="Draw a digit (0-9) inside the black canvas.",
            font=ctk.CTkFont(size=12), text_color=self.colors["text_muted"]
        )
        self.lbl_draw_sub.pack(anchor="w", padx=20, pady=(0, 15))

        self.canvas = tk.Canvas(
            self.card_draw, width=self.canvas_size, height=self.canvas_size,
            bg='#000000', highlightthickness=1, highlightbackground=self.colors["border"], cursor="cross"
        )
        self.canvas.pack(padx=20, pady=(0, 20))

        self.canvas.bind("<B1-Motion>", self._draw)
        self.canvas.bind("<Button-1>", self._draw)
        self.canvas.bind("<ButtonRelease-1>", self._reset_coordinates)

        # results
        self.card_res = ctk.CTkFrame(
            self.content_area, fg_color=self.colors["bg_card"],
            border_color=self.colors["border"], border_width=1, corner_radius=8
        )
        self.card_res.grid(row=0, column=1, sticky="nsew", padx=(15, 0))

        # card header
        self.lbl_res = ctk.CTkLabel(
            self.card_res, text="PREDICTION RESULTS",
            font=ctk.CTkFont(size=16, weight="bold"), text_color=self.colors["accent_blue"]
        )
        self.lbl_res.pack(anchor="w", padx=20, pady=(20, 5))

        self.lbl_res_sub = ctk.CTkLabel(
            self.card_res, text="The model evaluates the input instantly.",
            font=ctk.CTkFont(size=12), text_color=self.colors["text_muted"]
        )
        self.lbl_res_sub.pack(anchor="w", padx=20, pady=(0, 20))

        self.pred_label = ctk.CTkLabel(
            self.card_res, text="-",
            font=ctk.CTkFont(size=100, weight="bold"), text_color=self.colors["text_main"]
        )
        self.pred_label.pack(pady=(20, 0))

        self.conf_label = ctk.CTkLabel(
            self.card_res, text="Confidence: 0.0 %",
            font=ctk.CTkFont(size=13), text_color=self.colors["text_muted"]
        )
        self.conf_label.pack(pady=(10, 5))

        self.conf_progressbar = ctk.CTkProgressBar(
            self.card_res, width=200, height=8,
            fg_color=self.colors["border"], progress_color=self.colors["accent_blue"]
        )
        self.conf_progressbar.pack(pady=(0, 30))
        self.conf_progressbar.set(0)

        self.btn_clear = ctk.CTkButton(
            self.card_res, text="CLEAR CANVAS",
            font=ctk.CTkFont(size=14, weight="bold"), text_color="#000000",
            fg_color=self.colors["accent_orange"], hover_color=self.colors["accent_orange_hover"],
            corner_radius=6, height=40, command=self._clear_canvas
        )
        self.btn_clear.pack(padx=30, pady=(0, 30), fill="x", side="bottom")

    # window movement logic
    def _start_move(self, event) -> None:
        """Saves initial coordinates relative to the entire screen."""
        self._drag_x = event.x_root - self.winfo_x()
        self._drag_y = event.y_root - self.winfo_y()

    def _do_move(self, event) -> None:
        """Calculates new window position using screen coordinates."""
        x = event.x_root - self._drag_x
        y = event.y_root - self._drag_y
        self.geometry(f"+{x}+{y}")

    # ===============================================================

    def _reset_canvas_memory(self) -> None:
        """Resets the internal PIL image used for model inference."""
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.last_x, self.last_y = None, None

    def _clear_canvas(self) -> None:
        """Clears both the visible canvas and the internal memory."""
        self.canvas.delete("all")
        self._reset_canvas_memory()
        self.pred_label.configure(text="-", text_color=self.colors["text_main"])
        self.conf_label.configure(text="Confidence: 0.0 %")
        self.conf_progressbar.set(0)
        self.conf_progressbar.configure(progress_color=self.colors["accent_blue"])

    def _draw(self, event) -> None:
        """Handles drawing lines on the canvas and internal PIL image."""
        if self.last_x and self.last_y:
            self.canvas.create_line(
                (self.last_x, self.last_y, event.x, event.y),
                width=self.brush_size, fill='white', capstyle=tk.ROUND, smooth=tk.TRUE
            )
            self.draw.line(
                [self.last_x, self.last_y, event.x, event.y],
                fill=255, width=self.brush_size, joint="curve"
            )

        self.last_x, self.last_y = event.x, event.y
        self._predict()

    def _reset_coordinates(self, event) -> None:
        """Resets mouse coordinates when the mouse button is released."""
        self.last_x, self.last_y = None, None

    def _predict(self) -> None:
        """Performs inference on the current canvas state."""
        input_tensor = self.transform(self.image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(input_tensor)
            prediction = output.argmax(dim=1).item()
            confidence = F.softmax(output, dim=1)[0][prediction].item()

        self._update_results_ui(prediction, confidence)

    def _update_results_ui(self, prediction: int, confidence: float) -> None:
        """Updates the labels and progress bar based on model output."""
        self.pred_label.configure(text=str(prediction))
        self.conf_label.configure(text=f"Confidence: {confidence * 100:.1f} %")
        self.conf_progressbar.set(confidence)

        if confidence > 0.8:
            color = self.colors["accent_green"]
        elif confidence > 0.5:
            color = self.colors["accent_orange"]
        else:
            color = self.colors["accent_red"]

        self.pred_label.configure(text_color=color)
        self.conf_progressbar.configure(progress_color=color)


if __name__ == "__main__":
    app = DigitRecognizerApp()
    app.mainloop()
