import streamlit as st
import chromadb
from chromadb.utils import embedding_functions
import hashlib
from pathlib import Path

DB_PATH = Path("./chroma_db")
COLLECTION_NAME = "documents"
MODEL_NAME = "all-MiniLM-L6-v2"

SEED_DOCUMENTS = [
    # Technology & AI
    (
        "Transformer architectures revolutionized natural language processing by introducing self-attention mechanisms. "
        "Unlike recurrent neural networks, transformers process all tokens in parallel, enabling much faster training "
        "and better handling of long-range dependencies. BERT, GPT, and T5 are all based on the transformer architecture, "
        "which has become the foundation of modern NLP.",
        {"category": "technology", "source": "AI Overview"},
    ),
    (
        "Quantum computing leverages quantum mechanical phenomena like superposition and entanglement to perform "
        "computations. While classical computers use bits (0 or 1), quantum computers use qubits that can exist "
        "in multiple states simultaneously. This enables exponential speedup for certain problems like factoring "
        "large numbers and simulating molecular interactions.",
        {"category": "technology", "source": "Computing Overview"},
    ),
    (
        "Blockchain is a distributed ledger technology where data is stored in blocks that are cryptographically "
        "linked together. Each block contains a timestamp, transaction data, and a hash of the previous block. "
        "This design makes it extremely difficult to alter historical records, which is why blockchain is the "
        "foundation of cryptocurrencies like Bitcoin and Ethereum.",
        {"category": "technology", "source": "Blockchain Overview"},
    ),
    (
        "The CRISPR-Cas9 gene editing system allows scientists to modify DNA sequences with unprecedented precision. "
        "It works like molecular scissors, guided by RNA to cut specific DNA sequences. This technology has enormous "
        "potential for treating genetic disorders, improving crop yields, and understanding gene function.",
        {"category": "biology", "source": "Biotech Overview"},
    ),
    # Science
    (
        "Photosynthesis is the process by which plants convert light energy into chemical energy. Chlorophyll in "
        "chloroplasts absorbs sunlight and uses it to split water molecules, producing oxygen. The hydrogen is then "
        "combined with carbon dioxide to form glucose. This process is the foundation of almost all life on Earth "
        "and the primary source of atmospheric oxygen.",
        {"category": "science", "source": "Biology Textbook"},
    ),
    (
        "General relativity, proposed by Albert Einstein in 1915, describes gravity as the curvature of spacetime "
        "caused by mass and energy. Massive objects like stars and planets warp the fabric of spacetime around them, "
        "and this curvature dictates how other objects move. The theory predicted phenomena like black holes, "
        "gravitational waves, and the bending of light around massive objects.",
        {"category": "science", "source": "Physics Overview"},
    ),
    (
        "Evolution by natural selection, first described by Charles Darwin, is the process by which species change "
        "over time. Individuals with traits better suited to their environment are more likely to survive and reproduce, "
        "passing those advantageous traits to future generations. Over millions of years, this drives the adaptation "
        "and diversification of all life on Earth.",
        {"category": "science", "source": "Biology Overview"},
    ),
    (
        "Plate tectonics explains the movement of Earth's lithosphere, which is divided into several large plates "
        "that float on the semi-fluid asthenosphere below. These plates move due to convection currents in the mantle, "
        "causing earthquakes, volcanic activity, and the formation of mountain ranges. The theory unified our "
        "understanding of continental drift, seafloor spreading, and seismic activity.",
        {"category": "science", "source": "Geology Overview"},
    ),
    # History
    (
        "The Roman Empire, at its height, controlled territory spanning from Britain to North Africa and from Spain "
        "to the Middle East. Roman innovations in law, engineering, architecture, and governance have profoundly "
        "influenced Western civilization. The empire's systems of roads, aqueducts, and centralized administration "
        "set standards that endured for centuries after its fall in 476 CE.",
        {"category": "history", "source": "History Encyclopedia"},
    ),
    (
        "The Industrial Revolution began in Britain in the late 18th century and transformed society through "
        "mechanization, factory systems, and technological innovation. Key developments included the steam engine, "
        "spinning jenny, and Bessemer process for steel production. This era saw massive urbanization, population "
        "growth, and profound changes in working conditions and social structures.",
        {"category": "history", "source": "World History"},
    ),
    (
        "The Renaissance was a period of cultural, artistic, and intellectual revival in Europe from the 14th to "
        "the 17th century. It began in Italy and spread across the continent, marked by renewed interest in classical "
        "learning, humanism, and scientific inquiry. Figures like Leonardo da Vinci, Michelangelo, and Galileo "
        "exemplified the Renaissance spirit of innovation and discovery.",
        {"category": "history", "source": "Art History"},
    ),
    (
        "The Internet originated from ARPANET, a US Department of Defense project in the 1960s designed to create "
        "a decentralized communication network. Tim Berners-Lee invented the World Wide Web in 1989, making the "
        "internet accessible through browsers and hyperlinks. This revolution transformed communication, commerce, "
        "education, and virtually every aspect of modern life.",
        {"category": "history", "source": "Technology History"},
    ),
    # Literature & Philosophy
    (
        "Stoicism is a Hellenistic philosophy founded in Athens by Zeno of Citium. It teaches that virtue is the "
        "highest good and that we should focus only on what is within our control — our judgments, choices, and "
        "actions. External events, wealth, health, and reputation are indifferent. Stoicism has influenced cognitive "
        "behavioral therapy and modern self-help. Key figures include Seneca, Epictetus, and Marcus Aurelius.",
        {"category": "philosophy", "source": "Philosophy Overview"},
    ),
    (
        "Machine learning is a subset of artificial intelligence where systems learn patterns from data without "
        "being explicitly programmed. Supervised learning uses labeled training data, unsupervised learning finds "
        "hidden patterns in unlabeled data, and reinforcement learning uses rewards and punishments to teach agents "
        "optimal behavior. Deep learning uses multi-layer neural networks for complex tasks like image recognition.",
        {"category": "technology", "source": "ML Overview"},
    ),
    (
        "Climate change refers to long-term shifts in global temperatures and weather patterns, primarily driven "
        "by human activities like burning fossil fuels, deforestation, and industrial agriculture. The greenhouse "
        "effect traps heat in the atmosphere, leading to rising sea levels, more extreme weather events, and "
        "disruption of ecosystems. International efforts like the Paris Agreement aim to limit global warming.",
        {"category": "science", "source": "Climate Science"},
    ),
    (
        "The human brain contains approximately 86 billion neurons, each connected to thousands of others via "
        "synapses. Neural plasticity allows the brain to reorganize itself by forming new connections throughout "
        "life. The cerebral cortex handles higher functions like language and reasoning, while the limbic system "
        "regulates emotion and memory. Understanding the brain remains one of science's greatest challenges.",
        {"category": "biology", "source": "Neuroscience Overview"},
    ),
    (
        "The COVID-19 pandemic, caused by the SARS-CoV-2 virus, emerged in late 2019 and spread globally. "
        "It led to widespread lockdowns, economic disruption, and over 6 million deaths worldwide. mRNA vaccines "
        "were developed at unprecedented speed and proved highly effective. The pandemic accelerated adoption of "
        "remote work, telemedicine, and digital transformation across industries.",
        {"category": "health", "source": "Public Health Overview"},
    ),
    (
        "Ancient Greek democracy in Athens around 500 BCE is considered the first known democracy in the world. "
        "Citizens could directly participate in decision-making through the Assembly, which met regularly to debate "
        "and vote on laws. However, this democracy was limited — only adult male citizens could participate, "
        "excluding women, slaves, and foreigners. The concept profoundly influenced modern democratic systems.",
        {"category": "history", "source": "Political History"},
    ),
    (
        "Ecosystems are communities of living organisms interacting with each other and their physical environment. "
        "Energy flows through ecosystems via food chains — from producers (plants) to consumers (animals) to "
        "decomposers (fungi and bacteria). Nutrient cycles like the carbon and nitrogen cycles recycle essential "
        "elements. Biodiversity strengthens ecosystem resilience and provides vital services to humanity.",
        {"category": "science", "source": "Ecology Overview"},
    ),
    (
        "Metaverse refers to persistent, shared virtual worlds where people interact through digital avatars. "
        "It combines virtual reality (VR), augmented reality (AR), and blockchain technologies. Companies like "
        "Meta, Microsoft, and Epic Games are investing heavily in metaverse platforms, envisioning a future "
        "where digital and physical realities merge for work, entertainment, and social interaction.",
        {"category": "technology", "source": "Tech Trends"},
    ),
]

DEFAULT_TOP_K = 5


def init_resources():
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)
    client = chromadb.PersistentClient(path=str(DB_PATH))

    collection_name = COLLECTION_NAME
    existing = client.list_collections()
    existing_names = {c.name for c in existing}

    if collection_name in existing_names:
        collection = client.get_collection(name=collection_name, embedding_function=embedding_fn)
    else:
        collection = client.create_collection(name=collection_name, embedding_function=embedding_fn)

    count = collection.count()
    return client, collection, count


def seed_collection(collection):
    if collection.count() > 0:
        return False

    ids = []
    texts = []
    metadatas = []

    for i, (text, meta) in enumerate(SEED_DOCUMENTS):
        doc_id = hashlib.md5(text.encode()).hexdigest()[:12]
        ids.append(doc_id)
        texts.append(text)
        metadatas.append(meta)

    collection.add(
        documents=texts,
        metadatas=metadatas,
        ids=ids,
    )
    return True


def search_collection(collection, query: str, n_results: int):
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    return results


def add_document(collection, text: str, metadata: dict | None = None):
    doc_id = hashlib.md5(text.encode()).hexdigest()[:12]
    metadata = metadata or {}
    collection.add(
        documents=[text],
        metadatas=[metadata],
        ids=[doc_id],
    )
    return doc_id


def delete_collection(client):
    try:
        client.delete_collection(COLLECTION_NAME)
        return True
    except Exception:
        return False


def main():
    st.set_page_config(
        page_title="Semantic Search",
        page_icon="🔍",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        .block-container { max-width: 56rem; padding-top: 2rem; }
        .result-card {
            padding: 1.25rem 1.5rem;
            margin-bottom: 0.75rem;
            border-radius: 0.75rem;
            border: 1px solid #e0e0e0;
            background: white;
        }
        .result-card:hover { border-color: #aaa; }
        .score-badge {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            background: #e8f0fe;
            color: #1a73e8;
        }
        .meta-tag {
            display: inline-block;
            font-size: 0.7rem;
            padding: 0.1rem 0.5rem;
            border-radius: 4px;
            background: #f1f3f4;
            color: #5f6368;
            margin-right: 0.35rem;
        }
        .doc-text { line-height: 1.6; font-size: 0.95rem; color: #202124; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    client, collection, doc_count = init_resources()

    if "doc_count" not in st.session_state:
        st.session_state.doc_count = doc_count
    if "seeded" not in st.session_state:
        st.session_state.seeded = doc_count > 0

    if not st.session_state.seeded:
        seeded = seed_collection(collection)
        if seeded:
            refreshed = collection.count()
            st.session_state.seeded = True
            st.session_state.doc_count = refreshed

    if collection.count() != st.session_state.doc_count:
        st.session_state.doc_count = collection.count()

    st.title("🔍 Semantic Similarity Search")
    st.markdown(
        "Search documents using natural language. Results are ranked by semantic similarity using "
        "embeddings from `all-MiniLM-L6-v2` stored in ChromaDB."
    )

    col_search, col_config = st.columns([3, 1], gap="large")

    with col_config:
        st.subheader("⚙️ Settings")
        top_k = st.slider(
            "Results to show",
            min_value=1,
            max_value=20,
            value=min(DEFAULT_TOP_K, st.session_state.doc_count),
        )

        st.metric("📄 Documents", st.session_state.doc_count)

        with st.expander("➕ Add Document"):
            with st.form("add_doc", clear_on_submit=True):
                new_text = st.text_area("Document text", height=120, placeholder="Paste or type a document...")
                cat = st.text_input("Category (optional)", placeholder="e.g. science, tech")
                added = st.form_submit_button("Add", use_container_width=True)
                if added and new_text.strip():
                    meta = {"category": cat.strip()} if cat.strip() else {}
                    add_document(collection, new_text.strip(), meta)
                    st.session_state.doc_count = collection.count()
                    st.success("Document added!")
                    st.rerun()

        with st.expander("🗑️ Reset"):
            st.warning("This deletes all documents and the collection.")
            if st.button("Delete collection & re-seed", use_container_width=True, type="secondary"):
                delete_collection(client)
                st.session_state.seeded = False
                st.session_state.doc_count = 0
                st.rerun()

    with col_search:
        query = st.text_input(
            "Enter your search query",
            placeholder="e.g. How do plants convert sunlight into energy?",
            label_visibility="collapsed",
        )

        col_query_btn, col_clear_btn = st.columns([1, 5])
        with col_query_btn:
            search_clicked = st.button("🔍 Search", type="primary")
        with col_clear_btn:
            clear_clicked = st.button("Clear")

        if clear_clicked:
            st.rerun()

        if search_clicked and query.strip():
            with st.spinner("Searching..."):
                results = search_collection(collection, query.strip(), top_k)

            st.subheader(f"Results for: _{query.strip()}_")

            if not results["documents"][0]:
                st.info("No results found. Try adding documents or a different query.")
            else:
                for i, (doc, meta, dist) in enumerate(
                    zip(results["documents"][0], results["metadatas"][0], results["distances"][0])
                ):
                    similarity = 1 - dist
                    score_pct = similarity * 100

                    if similarity > 0.7:
                        score_color = "#1e7e34"
                    elif similarity > 0.4:
                        score_color = "#e37400"
                    else:
                        score_color = "#9e9e9e"

                    category = meta.get("category", "uncategorized") if meta else "uncategorized"
                    source = meta.get("source", "") if meta else ""

                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                                <span>
                                    <span class="meta-tag">{category}</span>
                                    {f'<span class="meta-tag">{source}</span>' if source else ''}
                                </span>
                                <span class="score-badge" style="color:{score_color}">{
                                    f"{score_pct:.1f}% match"
                                }</span>
                            </div>
                            <div class="doc-text">{doc}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.caption(f"Model: {MODEL_NAME}  ·  Retrieved {len(results['documents'][0])} of {st.session_state.doc_count} documents")

        elif not query.strip():
            st.info("Enter a query above to search across documents using semantic similarity.")


if __name__ == "__main__":
    main()
