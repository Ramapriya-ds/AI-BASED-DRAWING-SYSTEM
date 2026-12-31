import tkinter as tk

root = tk.Tk()
root.title("AI Finger Drawing Board")
root.geometry("1000x650")
root.configure(bg="#1e1e2f")

title = tk.Label(
    root,
    text="AI FINGER DRAWING BOARD",
    font=("Arial", 22, "bold"),
    bg="#1e1e2f",
    fg="white"
)
title.pack(pady=20)

toolbar = tk.Frame(root, bg="#292940")
toolbar.pack(side="left", fill="y", padx=15, pady=10)

canvas = tk.Frame(root, bg="white")
canvas.pack(
    side="right",
    expand=True,
    fill="both",
    padx=20,
    pady=20
)

tools = ["DRAW", "ERASE", "UNDO", "SAVE", "CLEAR"]

for tool in tools:
    button = tk.Button(
        toolbar,
        text=tool,
        width=15,
        font=("Arial", 12, "bold"),
        bg="#454568",
        fg="white"
    )
    button.pack(pady=12)

root.mainloop()