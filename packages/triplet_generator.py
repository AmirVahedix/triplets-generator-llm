import os
import google.generativeai as genai
import json
import re
import time

# --- Configuration ---
# This setup is now self-contained within the class that needs it.
try:
    # api_key = os.environ.get("GOOGLE_API_KEY")
    # if not api_key:
        # raise ValueError("GOOGLE_API_KEY environment variable not found.")
    genai.configure(api_key="AIzaSyC62-7DJ4kXpGR-EX5M6wmF8BekjaxEXd0")
except ValueError as e:
    print(e)
    print("Please set your GOOGLE_API_KEY environment variable and restart the script.")
    exit()

class TripletGenerator:
    """
    Handles the generation of triplets using a generative AI model.
    """
    def __init__(self, model_name='gemini-flash-latest'):
        """
        Initializes the TripletGenerator with a specific model.
        Args:
            model_name (str): The name of the Gemini model to use.
        """
        self.model = genai.GenerativeModel(model_name)

    def generate_triplet(self, anchor_text, context, retries=3, delay=5):
        """
        Uses the Gemini model to generate a positive and a hard negative pair for a given anchor text.

        Args:
            anchor_text (str): The paragraph/chunk to use as the anchor.
            context (str): The surrounding context (e.g., chapter/section title).
            retries (int): Number of times to retry on API failure.
            delay (int): Seconds to wait between retries.

        Returns:
            dict: A dictionary with 'positive' and 'negative' keys, or None if generation fails.
        """
        prompt = f"""
        You are an expert in synthetic data generation for training AI embedding models.
        Your task is to create a training example for contrastive learning.
        Given the following 'anchor' text from a book, and its 'context', generate one 'positive' and one 'hard negative' example.

        Context: "{context}"
        Anchor: "{anchor_text}"

        Instructions:
        1.  **Positive Example**: This should be a high-quality paraphrase or a question that the anchor text answers. It must be semantically very close to the anchor.
        2.  **Hard Negative Example**: This is the most important part. The negative example should be plausible and on the same topic as the anchor, but it must be semantically distinct. It could introduce a subtle inaccuracy, a conflicting idea, or a related but different concept. DO NOT simply generate a random, unrelated sentence.
        3.  **Output Format**: Respond with a single JSON object containing two keys: "positive" and "negative". Do not include any other text or formatting.

        Example JSON output:
        {{
            "positive": "A paraphrased version of the anchor text or a relevant question.",
            "negative": "A subtly incorrect or misleading statement related to the anchor's topic."
        }}
        """

        for attempt in range(retries):
            try:
                response = self.model.generate_content(prompt)
                cleaned_response = re.search(r'```json\s*(\{.*?\})\s*```', response.text, re.DOTALL)
                if cleaned_response:
                    json_text = cleaned_response.group(1)
                else:
                    json_text = response.text

                triplet = json.loads(json_text)
                if "positive" in triplet and "negative" in triplet:
                    return triplet
                else:
                    print(f"Warning: LLM response missing keys. Response: {triplet}")
                    return None

            except Exception as e:
                # Making the error message more specific
                print(f"Error processing LLM response for anchor. Attempt {attempt + 1}/{retries}. Error: {e}")
                if attempt < retries - 1:
                    print(f"Retrying in {delay} seconds...")
                    time.sleep(delay)
                else:
                    print("Max retries reached. Skipping this anchor.")
        return None

