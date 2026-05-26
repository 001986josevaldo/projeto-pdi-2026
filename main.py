import os
import sys

# Ensure workspace root is on sys.path so the buraco package can be imported.
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    import tkinter as tk
    from buraco.src.ui.ui import SmartCityUI
except ModuleNotFoundError as exc:
    print(f"Erro: módulo não encontrado: {exc.name}")
    print("Instale as dependências com: python3 -m pip install -r requirements.txt")
    sys.exit(1)

if __name__ == "__main__":
    root = tk.Tk()
    app = SmartCityUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()





