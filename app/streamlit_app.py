"""Launch the multimodal demo from its previous Streamlit entry point."""

from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    script = Path(__file__).resolve().parents[1] / "methods/multimodal/app/streamlit_app.py"
    run_path(str(script), run_name="__main__")
