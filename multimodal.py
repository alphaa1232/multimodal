import os
import faiss
import whisper
import numpy as np
import pandas as pd

from PIL import Image
from pypdf import PdfReader

from sentence_transformers import SentenceTransformer

from transformers import (
    CLIPProcessor,
    CLIPModel
)

####################################################
# MODELS
####################################################

print("Loading models...")

text_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

clip_model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32"
)

clip_processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)

audio_model = whisper.load_model(
    "base"
)

print("Models loaded.")

####################################################
# VECTOR DB
####################################################

DIMENSION = 384

index = faiss.IndexFlatL2(
    DIMENSION
)

metadata = []

####################################################
# PDF PROCESSING
####################################################

def process_pdf(path):

    print(f"Processing PDF: {path}")

    reader = PdfReader(path)

    text = ""

    for page in reader.pages:

        content = page.extract_text()

        if content:
            text += content + "\n"

    chunk_size = 500

    for i in range(0, len(text), chunk_size):

        chunk = text[i:i + chunk_size]

        emb = text_model.encode(chunk)

        index.add(
            np.array([emb]).astype("float32")
        )

        metadata.append({
            "type": "pdf",
            "source": path,
            "content": chunk
        })

####################################################
# IMAGE PROCESSING
####################################################

def process_image(path):

    print(f"Processing Image: {path}")

    image = Image.open(path).convert("RGB")

    inputs = clip_processor(
        images=image,
        return_tensors="pt"
    )

    features = clip_model.get_image_features(
        **inputs
    )

    emb = features.detach().numpy()[0]

    emb = emb[:384]

    index.add(
        np.array([emb]).astype("float32")
    )

    metadata.append({
        "type": "image",
        "source": path,
        "content": f"Image File: {os.path.basename(path)}"
    })

####################################################
# EXCEL PROCESSING
####################################################

def process_excel(path):

    print(f"Processing Excel: {path}")

    df = pd.read_excel(path)

    text = df.astype(str).to_string()

    emb = text_model.encode(text)

    index.add(
        np.array([emb]).astype("float32")
    )

    metadata.append({
        "type": "excel",
        "source": path,
        "content": text[:5000]
    })

####################################################
# AUDIO PROCESSING
####################################################

def process_audio(path):

    print(f"Processing Audio: {path}")

    result = audio_model.transcribe(path)

    transcript = result["text"]

    emb = text_model.encode(
        transcript
    )

    index.add(
        np.array([emb]).astype("float32")
    )

    metadata.append({
        "type": "audio",
        "source": path,
        "content": transcript
    })

####################################################
# INGEST DIRECTORY
####################################################

def ingest(folder):

    for file in os.listdir(folder):

        path = os.path.join(
            folder,
            file
        )

        try:

            if file.lower().endswith(".pdf"):

                process_pdf(path)

            elif file.lower().endswith(
                (
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".webp"
                )
            ):

                process_image(path)

            elif file.lower().endswith(
                (
                    ".xlsx",
                    ".xls"
                )
            ):

                process_excel(path)

            elif file.lower().endswith(
                (
                    ".mp3",
                    ".wav"
                )
            ):

                process_audio(path)

        except Exception as e:

            print(
                f"Error processing {file}: {e}"
            )

####################################################
# SEARCH
####################################################

def search(query, k=5):

    query_embedding = text_model.encode(
        query
    )

    D, I = index.search(
        np.array(
            [query_embedding]
        ).astype("float32"),
        k
    )

    results = []

    for idx in I[0]:

        if idx < len(metadata):

            results.append(
                metadata[idx]
            )

    return results

####################################################
# SIMPLE RAG
####################################################

def ask(question):

    docs = search(question)

    context = ""

    print("\n==============================")
    print("RETRIEVED DOCUMENTS")
    print("==============================")

    for doc in docs:

        print(
            f"\nTYPE: {doc['type']}"
        )

        print(
            f"SOURCE: {doc['source']}"
        )

        context += (
            doc["content"]
            + "\n"
        )

    print("\n==============================")
    print("CONTEXT")
    print("==============================")

    print(context[:5000])

    print("\n==============================")
    print("FINAL ANSWER")
    print("==============================")

    print(
        "Pass the above context to an LLM "
        "(Llama/Qwen/Gemma/OpenAI) "
        "for answer generation."
    )

####################################################
# MAIN
####################################################

if __name__ == "__main__":

    DATA_FOLDER = r"C:\Users\Lenovo\Downloads\RAGpy"

    ingest(DATA_FOLDER)

    print(
        f"\nTotal vectors stored: {len(metadata)}"
    )

    while True:

        q = input(
            "\nAsk Question (exit to quit): "
        )

        if q.lower() == "exit":
            break

        ask(q)