from tkinter import Tk, Label, Entry, Button, Text, Scrollbar, Frame, END, NSEW
from threading import Thread

class UIModule:
    def __init__(self):
        self.root = Tk()
        self.root.title("Semantic Search")
        self.root.geometry("900x600")
        self.root.minsize(700, 400)

        # Grid config
        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=0)
        self.root.rowconfigure(2, weight=1)

        # Input label
        Label(self.root, text="Enter your query:", font=("Segoe UI", 12)).grid(
            row=0, column=0, sticky="w", padx=10, pady=(10, 0)
        )

        # Query input field
        self.entry = Entry(self.root, font=("Segoe UI", 12))
        self.entry.grid(row=1, column=0, columnspan=1, sticky="ew", padx=10, pady=(0, 5))

        # Search button
        self.search_button = Button(self.root, text="Search", font=("Segoe UI", 11), command=self.on_search_click)
        self.search_button.grid(row=1, column=1, sticky="ew", padx=10, pady=(0, 5))

        # Output text field with scrollbar
        output_frame = Frame(self.root)
        output_frame.grid(row=2, column=0, columnspan=2, sticky=NSEW, padx=10, pady=10)
        output_frame.columnconfigure(0, weight=1)
        output_frame.rowconfigure(0, weight=1)

        self.output_text = Text(output_frame, wrap="word", font=("Segoe UI", 11), spacing3=6)
        self.output_text.grid(row=0, column=0, sticky=NSEW)

        scrollbar = Scrollbar(output_frame, command=self.output_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.output_text.config(yscrollcommand=scrollbar.set)

        self.search_callback = None

    def set_search_callback(self, callback):
        self.search_callback = callback

    def on_search_click(self):
        query = self.entry.get().strip()
        if query and self.search_callback:
            Thread(target=self.run_search, args=(query,), daemon=True).start()

    def run_search(self, query):
        results, scores = self.search_callback(query)
        self.output_text.delete("1.0", END)

        if not results:
            self.output_text.insert(END, "No relevant results found.\n")
            return

        for i, (doc, score) in enumerate(zip(results, scores), 1):
            sentence = doc["Sentence"].strip()
            self.output_text.insert(END, f"{i}. {sentence}\n   Relevance: {score:.4f}\n\n")

    def run(self):
        self.root.mainloop()
