"""Small optional X11 overlay. Exit on EOF, never inject input."""
import queue
import sys
import threading
import tkinter as tk

COLORS = {"WAIT":"#475569","MOVE":"#116655","DRAG":"#a74411",
          "SCROLL":"#1559a4","FROZEN":"#8a254b"}


def main():
    messages = queue.SimpleQueue()
    def read():
        for line in sys.stdin:
            messages.put(line.strip())
        messages.put(None)
    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.geometry("-18+16")
    label = tk.Label(root, text="WAIT", width=9, font=("Sans", 13, "bold"),
                     fg="white", bg=COLORS["WAIT"], pady=6)
    label.pack()
    def poll():
        while not messages.empty():
            mode = messages.get()
            if mode is None:
                root.destroy()
                return
            if mode in COLORS:
                label.configure(text=mode, bg=COLORS[mode])
        root.after(40, poll)
    threading.Thread(target=read, daemon=True).start()
    poll()
    root.mainloop()


if __name__ == "__main__":
    main()
