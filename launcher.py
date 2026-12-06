"""Double-click launcher with a small native Open/Stop window."""
import json
import threading
import tkinter as tk
import webbrowser
from tkinter import messagebox, ttk
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


def main():
    url = 'http://127.0.0.1:5000'
    try:
        with build_opener(ProxyHandler({})).open(url + '/model-info', timeout=2) as response:
            info = json.load(response)
        if info.get('models', {}).get('pretrained', {}).get('file') == 'yolo11n.pt':
            webbrowser.open(url)
            return
    except (URLError, OSError, ValueError, AttributeError):
        pass

    root = tk.Tk()
    root.title('Object Detector')
    root.resizable(False, False)
    root.geometry('360x185')
    root.withdraw()
    try:
        from app import create_app
        from werkzeug.serving import make_server
        server = make_server('127.0.0.1', 0, create_app())
    except Exception as exc:
        messagebox.showerror('Could not start', f'Check the setup instructions in README.md.\n\n{exc}', parent=root)
        root.destroy()
        raise SystemExit(1)
    url = f'http://127.0.0.1:{server.server_port}'
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()

    def stop():
        server.shutdown()
        server.server_close()
        root.destroy()

    frame = ttk.Frame(root, padding=22)
    frame.pack(fill='both', expand=True)
    ttk.Label(frame, text='Object Detector is running', font=('Segoe UI', 12, 'bold')).pack(anchor='w')
    ttk.Label(frame, text='Use the app in your browser.\nClose this window to stop it.').pack(anchor='w', pady=(8, 14))
    buttons = ttk.Frame(frame)
    buttons.pack(fill='x')
    ttk.Button(buttons, text='Open app', command=lambda: webbrowser.open(url)).pack(side='left')
    ttk.Button(buttons, text='Stop', command=stop).pack(side='right')
    root.protocol('WM_DELETE_WINDOW', stop)
    root.deiconify()
    root.after(100, lambda: webbrowser.open(url))
    root.mainloop()


if __name__ == '__main__':
    main()
