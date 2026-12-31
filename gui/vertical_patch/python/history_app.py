from __future__ import annotations

import tkinter as tk
from pathlib import Path

from .run_history import RunHistoryWindow


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    root = tk.Tk()
    root.withdraw()
    archive_root = ROOT / "results" / "history"
    window = RunHistoryWindow(root, [archive_root], standalone=True)
    window.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()


if __name__ == "__main__":
    main()
