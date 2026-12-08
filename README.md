# AI Story Generator

AI Story Generator is a small Python project that creates children-friendly stories with help from a local Ollama model. It is designed to do two things:

- provide engaging story ideas for children
- give creative writers inspiration when they feel stuck

The project uses a fairy-tale text collection as a lightweight knowledge base. It retrieves relevant excerpts with TF-IDF similarity and uses them as inspiration for the final story prompt.

Repository: https://github.com/sai-vadde/ai-story-generator

## How It Works

1. The app loads the fairy-tale dataset from `Data/cleaned_merged_fairy_tales_without_eos.txt`.
2. It splits the text into overlapping chunks.
3. It uses TF-IDF and cosine similarity to find excerpts related to the user's inputs.
4. It sends the retrieved context to a local Ollama model to generate a story.

## Project Structure

```text
.
|-- Data/
|   `-- cleaned_merged_fairy_tales_without_eos.txt
|-- main.py
|-- rag_retriever.py
|-- requirements.txt
`-- README.md
```

## Requirements

- Python 3.10+
- Ollama installed and running locally
- An Ollama model available locally, currently `gemma4:e4b`

## Setup

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Make sure Ollama is running:

```powershell
ollama serve
```

If needed, pull the model used by the app:

```powershell
ollama pull gemma4:e4b
```

## Run The App

```powershell
python main.py
```

You will be asked for:

- a character
- a place
- a theme

The program then retrieves matching fairy-tale excerpts and generates a short story inspired by that context.

## Notes

- The first run may take a little longer because TF-IDF features are created from the dataset.
- A cache file is generated automatically for faster later runs, and it is ignored by git.
- If Ollama is not running, the app will show an error message and suggest how to fix it.

## Future Improvements

- add support for choosing different Ollama models
- save generated stories to files
- add a simple web UI
- support different datasets and story styles

## License

This project is licensed under the Apache License 2.0.

Copyright 2026 Vadde Sai Hrushikesh

Built by Hrushikesh Vadde · [LinkedIn](https://www.linkedin.com/in/vadde-sai-hrushikesh/)
