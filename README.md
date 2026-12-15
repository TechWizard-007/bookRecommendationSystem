# Semantic Book Recommender

A lightweight book recommendation system that finds books by **meaning,
not just keywords**. Describe the kind of story you're looking for,
optionally narrow it by category or emotional tone, and get a shortlist
of matching books.

## How it works

``` mermaid
flowchart TD
    A["Book metadata dataset"] --> B["Data exploration & cleaning"]
    B --> C["Prepared book records"]
    C --> D["ISBN + description text"]
    D --> E["LangChain Documents"]
    E --> F["BGE-M3 embeddings<br/>(via Ollama)"]
    F --> G[("ChromaDB<br/>persistent vector store")]

    Q["Natural-language query"] --> H["Query embedding"]
    H --> G
    G --> I["Retrieve top 50 matches"]
    I --> J["Extract ISBN-13"]
    J --> K["Match book metadata"]
    K --> L["Category filter"]
    L --> M["Emotion-score ranking"]
    M --> N["Top recommendations"]
    N --> O["Gradio gallery"]
```

## Pipeline

1.  **Explore and clean the data**\
    Started with the Kaggle *7k Books with Metadata* dataset. Used
    Pandas and Sweetviz to inspect the data, explored missing values and
    correlations, removed records missing selected key fields, and
    retained descriptions with at least 25 words. The cleaned working
    set contained **5,197 books**.

2.  **Prepare book text**\
    Combined ISBN-13 with each book description to create a tagged text
    record. The ISBN acts as a lookup key, allowing a retrieved text
    result to be matched back to its structured book metadata.

3.  **Create semantic vectors**\
    Converted each book record into a LangChain `Document`, generated
    embeddings locally with **BGE-M3 through Ollama**, and stored them
    in a persistent **ChromaDB** collection.

4.  **Retrieve and rank recommendations**\
    Embedded the user's natural-language query and retrieved up to 50
    semantically similar records. Their ISBNs were used to locate book
    metadata, after which the application applied an optional category
    filter and ranked results using precomputed emotion scores.

5.  **Display results**\
    Built a small **Gradio** interface with a query textbox, category
    and tone dropdowns, and a gallery showing book covers and short
    descriptions.

## Tech stack

-   Python, Pandas, NumPy
-   Sweetviz, Seaborn
-   Hugging Face Transformers (emotion-classification experiment)
-   Ollama + BGE-M3
-   LangChain
-   ChromaDB
-   Gradio

## Notes

-   The emotion classifier was explored as an additional signal, but its
    reported accuracy in testing was around **61%**. Treat emotion-based
    ranking as experimental rather than a reliable measure of a book's
    emotional content.
-   The current retrieval implementation is a practical prototype, not a
    production-grade ranking system.
-   Embeddings and vector storage run locally; the project uses a
    persistent ChromaDB directory so the collection can be reused
    between runs.
