import os
from tqdm import tqdm
from packages.chunk_manager import ChunkManager
from packages.triplet_generator import TripletGenerator
from packages.dataset_manager import DatasetManager

def main():
    """
    Main function to orchestrate the triplet dataset generation pipeline.
    """
    # --- Configuration ---
    # TODO: Add all 22 of your markdown file paths to this list
    input_md_files = [f for f in os.listdir() if f.endswith('.md')]

    output_jsonl_file = 'triplets_dataset.jsonl'

    chunk_manager = ChunkManager()
    triplet_generator = TripletGenerator()

    print("Step 1: Calculating total number of chunks to process...")
    all_chunks = []
    # Use tqdm to show progress while reading files
    for md_file in tqdm(input_md_files, desc="Reading Markdown Files"):
        if not os.path.exists(md_file):
            print(f"Warning: File not found, skipping: {md_file}")
            continue
        
        chunks_from_file = chunk_manager.process_markdown(md_file)
        if chunks_from_file:
            # Add the source file to each chunk for better tracking
            for chunk in chunks_from_file:
                chunk['source_file'] = md_file
            all_chunks.extend(chunks_from_file)
    
    if not all_chunks:
        print("No content chunks found in any of the files. Exiting.")
        return

    print(f"\nFound a total of {len(all_chunks)} chunks across {len(input_md_files)} files.")

    print(f"\nStep 2: Generating triplets and saving to '{output_jsonl_file}'. This may take a while...")

    # The 'with' statement ensures the output file is properly closed even if errors occur.
    with DatasetManager(output_jsonl_file) as dataset_manager:
        # Use tqdm on the flattened list of all chunks for a single, accurate progress bar
        for chunk in tqdm(all_chunks, desc="Generating Triplets"):
            anchor_text = chunk['content']
            context = chunk['context']
            
            # Filter for chunks of a reasonable length to avoid trivial or overly long anchors
            if 20 < len(anchor_text.split()) < 500:
                llm_result = triplet_generator.generate_triplet(anchor_text, context)
                if llm_result:
                    # Immediately write the generated triplet to the file
                    dataset_manager.add_triplet({
                        "anchor": anchor_text,
                        "positive": llm_result['positive'],
                        "negative": llm_result['negative'],
                        "context": context,
                        "source": chunk['source_file']
                    })

    print("\nDone!")
    print(f"Dataset generation complete. Data saved at: {output_jsonl_file}")


if __name__ == '__main__':
    main()
