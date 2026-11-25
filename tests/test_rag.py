from app.rag import CorpusRetriever


def test_rag_retrieves_relevant_korea_regulation():
    retriever = CorpusRetriever.from_default_corpus()
    results = retriever.retrieve("aturan kirim baterai lithium ke Korea", top_k=3)
    assert len(results) > 0
    assert any("korea" in r.source.lower() or "lithium" in r.content.lower() for r in results)
    assert all(r.source for r in results)


def test_rag_retrieves_faq_shipping():
    retriever = CorpusRetriever.from_default_corpus()
    results = retriever.retrieve("berapa lama estimasi pengiriman ke Malaysia?", top_k=3)
    assert len(results) > 0


def test_rag_returns_empty_for_unrelated_query():
    retriever = CorpusRetriever.from_default_corpus()
    results = retriever.retrieve("tolong buatkan fungsi python untuk mengurutkan list", top_k=3)
    assert results == []
