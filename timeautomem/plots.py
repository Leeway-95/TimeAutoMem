from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image


def plot_time_series(series, output_path):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(2.24, 2.24), dpi=100)
    canvas = FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.plot(series, color="#1f77b4", linewidth=1.5)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set(xlabel="Time Step", ylabel="Value", xlim=(-1, len(series)))
    figure.subplots_adjust(left=0.22, right=0.96, top=0.94, bottom=0.21)
    canvas.draw()
    image = Image.frombuffer(
        "RGBA", canvas.get_width_height(), canvas.buffer_rgba(), "raw", "RGBA", 0, 1
    )
    image.convert("RGB").save(path, format="PNG")
    return str(path)
