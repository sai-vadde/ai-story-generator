import sys
import json
import urllib.request
from urllib.error import URLError
from rag_retriever import StoryRetriever

def generate_story_with_ollama(prompt, model="gemma4:e4b"):
    print(f"\n[AI is generating your story using {model}...]\n")
    url = "http://localhost:11434/api/generate"
    data = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": True
    }).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as response:
            for line in response:
                if line:
                    chunk = json.loads(line.decode("utf-8"))
                    print(chunk.get("response", ""), end="", flush=True)
        print("\n")
    except URLError as e:
        print(f"\nError communicating with Ollama: {e}")
        print("Make sure Ollama is running (`ollama serve`) and the model is downloaded.")
    except Exception as e:
        print(f"\nUnexpected error: {e}")

def main():
    print("========================================")
    print("          AI STORY GENERATOR            ")
    print("========================================\n")

    data_path = "Data/cleaned_merged_fairy_tales_without_eos.txt"
    print(f"Loading knowledge base from {data_path}...")
    print("(This might take a moment to compute TF-IDF features)")

    try:
        retriever = StoryRetriever(data_path)
        if not retriever.chunks:
            print("Failed to load knowledge base. Please ensure the dataset exists.")
            return
        print(f"Knowledge base loaded successfully! ({len(retriever.chunks)} excerpts)\n")
    except Exception as e:
        print(f"Error loading retriever: {e}")
        return

    print("Please provide the core elements of your story:")
    character = input("Character (e.g., dragon, knight, orphan): ").strip()
    place = input("Place     (e.g., forest, space station, castle): ").strip()
    theme = input("Theme     (e.g., adventure, betrayal, friendship): ").strip()

    if not character or not place or not theme:
        print("\nAll fields are required. Exiting...")
        return

    print("\n[Retrieving inspiration from knowledge base...]")
    excerpts = retriever.retrieve(character, place, theme, top_n=3)

    context = ""
    if excerpts:
        context = "Use the following excerpts from fairy tales as inspiration for the style and tone:\n"
        for i, excerpt in enumerate(excerpts):
            context += f"\nExcerpt {i+1}:\n{excerpt}\n"
    else:
        context = "No relevant fairy tale excerpts found in the dataset for these keywords."

    prompt = f"""You are a creative storyteller. Write a short story based on the following inputs:
Character: {character}
Place: {place}
Theme: {theme}

{context}

Now, write the story:
"""

    generate_story_with_ollama(prompt, model="gemma4:e4b")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nStory generation cancelled by user. Goodbye!")
