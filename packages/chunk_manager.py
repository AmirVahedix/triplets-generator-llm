import re

class ChunkManager:
    """
    Handles parsing a markdown file and splitting it into contextual chunks.
    The strategy is to treat each paragraph as a chunk and use the
    markdown headings to provide semantic context for each chunk.
    """
    def process_markdown(self, filepath):
        """
        Parses a markdown file, preserving the structure of headings and paragraphs.
        It returns a list of chunks, where each chunk has content and its heading context.

        Args:
            filepath (str): Path to the markdown file.

        Returns:
            list: A list of dictionaries, each representing a paragraph chunk, or an empty list if file not found.
        """
        chunks = []
        current_headings = {1: "", 2: "", 3: "", 4: ""}
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    # Check for headings (e.g., #, ##, ###)
                    heading_match = re.match(r'^(#+)\s(.*)', line)
                    if heading_match:
                        level = len(heading_match.group(1))
                        title = heading_match.group(2)
                        current_headings[level] = title
                        # Reset any lower-level headings to avoid incorrect context
                        for l in range(level + 1, 5):
                            current_headings[l] = ""
                    else:
                        # If it's not a heading, it's a paragraph (a chunk)
                        context = " -> ".join(filter(None, [
                            current_headings[1], 
                            current_headings[2], 
                            current_headings[3]
                        ]))
                        chunks.append({
                            "content": line,
                            "context": context if context else "Introduction"
                        })
            return chunks
        except FileNotFoundError:
            print(f"Error: The file '{filepath}' was not found.")
            return []
