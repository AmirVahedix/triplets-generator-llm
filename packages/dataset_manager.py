import json

class DatasetManager:
    """
    Manages writing triplet data to a JSONL file.
    JSONL is a format where each line is a valid JSON object, which is
    great for streaming large datasets without loading everything into memory.
    """
    def __init__(self, filepath):
        """
        Initializes the DatasetManager and opens the output file.

        Args:
            filepath (str): The path to the output .jsonl file.
        """
        self.filepath = filepath
        # Open the file in 'append' mode so we can add to it incrementally
        self.file_handle = open(self.filepath, 'a', encoding='utf-8')

    def add_triplet(self, triplet_data):
        """
        Appends a single triplet dictionary to the JSONL file.

        Args:
            triplet_data (dict): The dictionary containing anchor, positive, and negative texts.
        """
        # json.dump writes the dictionary as a JSON string to the file handle
        json.dump(triplet_data, self.file_handle, ensure_ascii=False)
        # Write a newline character to separate JSON objects
        self.file_handle.write('\n')

    def close(self):
        """
        Closes the file handle to ensure all data is written to disk.
        """
        self.file_handle.close()

    def __enter__(self):
        """Allows using the class with a 'with' statement."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Ensures the file is closed when exiting the 'with' block."""
        self.close()
