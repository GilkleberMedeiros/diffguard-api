from unittest.mock import MagicMock, patch
import pytest
from langchain_core.documents import Document as LCDocument
from pydantic import ValidationError

from app.dtos import Document, DocumentChunk
from app.services.contradiction_analysis import (
  ChunkPair,
  ContradictionAnalysisService,
  ContradictionResultParser,
  DocumentsRevision,
)


def _make_conflict_dict(
  severity: str = "high",
  changed_section: str = "Seção alterada",
  intact_section: str = "Seção intacta",
  description: str = "Descrição do conflito",
  recommendation: str = "Recomendação de ajuste",
) -> dict:
  return {
    "severity": severity,
    "changed_section": changed_section,
    "intact_section": intact_section,
    "description": description,
    "recommendation": recommendation,
  }


class TestContradictionResultParser:
  """Testes unitários para ContradictionResultParser."""

  def test_parse_model_result_valid_list(self):
    """Testa conversão de lista válida de conflitos com IDs sequenciais."""
    model_result = [
      _make_conflict_dict(severity="high", changed_section="A1"),
      _make_conflict_dict(severity="low", changed_section="A2"),
    ]

    parsed = ContradictionResultParser.parse_model_result(model_result)

    assert parsed["total_conflicts"] == 2
    assert len(parsed["items"]) == 2
    assert parsed["items"][0]["conflict_id"] == "c1"
    assert parsed["items"][0]["changed_section"] == "A1"
    assert parsed["items"][1]["conflict_id"] == "c2"
    assert parsed["items"][1]["severity"] == "low"

  def test_parse_model_result_custom_start_id(self):
    """Testa geração de conflict_id iniciando em índice customizado."""
    model_result = [_make_conflict_dict()]

    parsed = ContradictionResultParser.parse_model_result(
      model_result, conflict_id_starts=5
    )

    assert parsed["total_conflicts"] == 1
    assert parsed["items"][0]["conflict_id"] == "c5"

  def test_parse_model_result_empty_list(self):
    """Testa parsing quando o modelo retorna lista vazia."""
    parsed = ContradictionResultParser.parse_model_result([])

    assert parsed == {"total_conflicts": 0, "items": []}

  def test_parse_model_result_ignores_extra_keys(self):
    """Testa que chaves extras nos itens do modelo não causam erro e são descartadas."""
    item = _make_conflict_dict()
    item["extra_field"] = "ignorado"

    parsed = ContradictionResultParser.parse_model_result([item])

    assert parsed["total_conflicts"] == 1
    assert "extra_field" not in parsed["items"][0]

  def test_parse_model_result_not_a_list_raises_value_error(self):
    """Testa erro quando model_result não é uma lista."""
    with pytest.raises(ValueError, match="deve ser uma lista"):
      ContradictionResultParser.parse_model_result({"severity": "high"})

  def test_parse_model_result_item_not_dict_raises_value_error(self):
    """Testa erro quando algum item da lista não é um dicionário."""
    with pytest.raises(ValueError, match="devem ser dicionários"):
      ContradictionResultParser.parse_model_result(["invalido"])

  def test_parse_model_result_missing_keys_raises_value_error(self):
    """Testa erro quando um item não possui todas as chaves obrigatórias."""
    incomplete_item = {"severity": "high", "changed_section": "A1"}

    with pytest.raises(ValueError, match="deve ter as seguintes chaves"):
      ContradictionResultParser.parse_model_result([incomplete_item])

  def test_from_model_result_success(self):
    """Testa instanciação de ContradictionResultParser a partir do resultado do modelo."""
    model_result = [_make_conflict_dict(severity="medium")]

    result = ContradictionResultParser.from_model_result(
      model_result, conflict_id_starts=3
    )

    assert isinstance(result, ContradictionResultParser)
    assert result.total_conflicts == 1
    assert len(result.items) == 1
    assert result.items[0].conflict_id == "c3"
    assert result.items[0].severity.value == "medium"

  def test_from_model_result_invalid_severity_raises_validation_error(self):
    """Testa que severidade inválida falha na validação do Pydantic."""
    model_result = [_make_conflict_dict(severity="critical")]

    with pytest.raises(ValidationError):
      ContradictionResultParser.from_model_result(model_result)

  def test_extend_appends_items_and_updates_ids(self):
    """Testa que extend incrementa total_conflicts e continua a numeração de conflict_id."""
    result = ContradictionResultParser(total_conflicts=0)

    result.extend([_make_conflict_dict(changed_section="S1")])
    result.extend(
      [
        _make_conflict_dict(changed_section="S2"),
        _make_conflict_dict(changed_section="S3"),
      ]
    )

    assert result.total_conflicts == 3
    assert len(result.items) == 3
    assert [item["conflict_id"] for item in result.items] == ["c1", "c2", "c3"]
    assert [item["changed_section"] for item in result.items] == ["S1", "S2", "S3"]


class TestContradictionAnalysisService:
  """Testes unitários para o serviço ContradictionAnalysisService."""

  # ── structurally_split_document ────────────────────────────────────────── #

  def test_structurally_split_document_single_chunk(self):
    """Testa divisão de documento curto que cabe em um único chunk."""
    doc = Document(page_content="CLÁUSULA 1: O prazo de entrega é de 10 dias.")

    result = ContradictionAnalysisService.structurally_split_document(doc)

    assert result is doc
    assert result.chunks is not None
    assert len(result.chunks) == 1
    assert isinstance(result.chunks[0], DocumentChunk)
    assert result.chunks[0].metadata == {"chunk_index": 0}
    assert result.chunks[0].page_content == doc.page_content

  def test_structurally_split_document_multiple_chunks_with_separators(self):
    """Testa divisão de documento longo respeitando separadores estruturais."""
    clausula_1 = "CLÁUSULA 1: " + ("Texto contratual detalhado. " * 40)
    clausula_2 = "CLÁUSULA 2: " + ("Obrigações das partes envolvidas. " * 40)
    clausula_3 = "ARTIGO 3: " + ("Penalidades e multas aplicáveis. " * 40)
    doc = Document(page_content=f"{clausula_1}\n\n{clausula_2}\n\n{clausula_3}")

    result = ContradictionAnalysisService.structurally_split_document(doc)

    assert result.chunks is not None
    assert len(result.chunks) >= 3
    for idx, chunk in enumerate(result.chunks):
      assert isinstance(chunk, DocumentChunk)
      assert chunk.metadata == {"chunk_index": idx}
      assert len(chunk.page_content) <= 1500

  def test_structurally_split_document_empty_content(self):
    """Testa divisão de documento com conteúdo vazio."""
    doc = Document(page_content="")

    result = ContradictionAnalysisService.structurally_split_document(doc)

    assert result.chunks == []

  # ── classify_chunks ────────────────────────────────────────────────────── #

  def test_classify_chunks_raises_when_original_chunks_none(self):
    """Testa erro quando original_doc não possui chunks."""
    original = Document(page_content="A", chunks=None)
    revised = Document(page_content="A", chunks=[DocumentChunk(page_content="A")])

    with pytest.raises(Exception, match="precisa que os documentos contenham"):
      ContradictionAnalysisService.classify_chunks(original, revised)

  def test_classify_chunks_raises_when_revised_chunks_none(self):
    """Testa erro quando revised_doc não possui chunks."""
    original = Document(page_content="A", chunks=[DocumentChunk(page_content="A")])
    revised = Document(page_content="A", chunks=None)

    with pytest.raises(Exception, match="precisa que os documentos contenham"):
      ContradictionAnalysisService.classify_chunks(original, revised)

  def test_classify_chunks_identical_and_slightly_modified_pairs(self):
    """Testa pareamento de chunks idênticos e levemente modificados."""
    c1_orig = DocumentChunk(
      page_content=(
        "A contratada deve entregar o relatório mensal de atividades até o "
        "quinto dia útil de cada mês subsequente ao período de referência."
      ),
      metadata={"chunk_index": 0},
    )
    c2_orig = DocumentChunk(
      page_content=(
        "O pagamento será efetuado mediante apresentação de nota fiscal "
        "devidamente atestada pelo gestor responsável pelo contrato vigente."
      ),
      metadata={"chunk_index": 1},
    )
    c2_rev = DocumentChunk(
      page_content=(
        "O pagamento será efetuado mediante apresentação de nota fiscal "
        "devidamente atestada pelo gestor responsável pelo contrato atual."
      ),
      metadata={"chunk_index": 1},
    )

    original = Document(page_content="", chunks=[c1_orig, c2_orig])
    revised = Document(page_content="", chunks=[c1_orig, c2_rev])

    revision = ContradictionAnalysisService.classify_chunks(original, revised)

    assert isinstance(revision, DocumentsRevision)
    assert len(revision.pairs) == 2
    assert revision.added == []
    assert revision.removed == []
    assert revision.pairs[0] == ChunkPair(c1_orig, c1_orig)
    assert revision.pairs[1] == ChunkPair(c2_orig, c2_rev)

  def test_classify_chunks_detects_added_and_removed(self):
    """Testa detecção de chunks adicionados e removidos com textos completamente distintos."""
    c_removed = DocumentChunk(
      page_content=(
        "Disposições sobre arbitragem internacional na câmara de comércio "
        "de Genebra aplicando legislação suíça exclusiva."
      )
    )
    c_added = DocumentChunk(
      page_content=(
        "Especificação técnica de infraestrutura em nuvem Kubernetes com "
        "escalonamento automático de réplicas e monitoramento Prometheus."
      )
    )

    original = Document(page_content="", chunks=[c_removed])
    revised = Document(page_content="", chunks=[c_added])

    with patch("app.services.contradiction_analysis.Simhash") as mock_simhash:
      hash_orig = MagicMock()
      hash_rev = MagicMock()
      # Distância máxima (64 bits) => 0% de similaridade
      hash_orig.distance.return_value = 64
      mock_simhash.side_effect = [hash_orig, hash_rev]

      revision = ContradictionAnalysisService.classify_chunks(original, revised)

    assert revision.pairs == []
    assert revision.removed == [c_removed]
    assert revision.added == [c_added]

  def test_classify_chunks_selects_most_similar_pair(self):
    """Testa que, entre múltiplos candidatos >= 70%, o algoritmo escolhe o mais similar."""
    c_orig = DocumentChunk(page_content="texto original")
    c_rev_good = DocumentChunk(page_content="texto revisado 1")
    c_rev_best = DocumentChunk(page_content="texto revisado 2")

    original = Document(page_content="", chunks=[c_orig])
    revised = Document(page_content="", chunks=[c_rev_good, c_rev_best])

    with patch("app.services.contradiction_analysis.Simhash") as mock_simhash:
      hash_orig = MagicMock()
      hash_rev_good = MagicMock()
      hash_rev_best = MagicMock()
      # distance=16 => 75% similaridade; distance=2 => ~96.8% similaridade
      hash_orig.distance.side_effect = [16, 2]
      mock_simhash.side_effect = [hash_orig, hash_rev_good, hash_rev_best]

      revision = ContradictionAnalysisService.classify_chunks(original, revised)

    assert revision.pairs == [ChunkPair(c_orig, c_rev_best)]
    assert revision.added == [c_rev_good]
    assert revision.removed == []

  # ── delta_filter ───────────────────────────────────────────────────────── #

  def test_delta_filter_raises_on_different_lengths(self):
    """Testa erro quando listas possuem tamanhos diferentes."""
    orig = [DocumentChunk(page_content="A")]
    rev = [DocumentChunk(page_content="A"), DocumentChunk(page_content="B")]

    with pytest.raises(Exception, match="tamanhos diferentes"):
      ContradictionAnalysisService.delta_filter(orig, rev)

  def test_delta_filter_returns_indices_of_modified_chunks(self):
    """Testa retorno apenas dos índices cujos textos divergem."""
    orig = [
      DocumentChunk(page_content="igual 1"),
      DocumentChunk(page_content="antigo 2"),
      DocumentChunk(page_content="igual 3"),
      DocumentChunk(page_content="antigo 4"),
    ]
    rev = [
      DocumentChunk(page_content="igual 1"),
      DocumentChunk(page_content="novo 2"),
      DocumentChunk(page_content="igual 3"),
      DocumentChunk(page_content="novo 4"),
    ]

    result = ContradictionAnalysisService.delta_filter(orig, rev)

    assert result == [1, 3]

  def test_delta_filter_no_differences_returns_empty(self):
    """Testa retorno vazio quando todos os chunks são idênticos."""
    chunks = [DocumentChunk(page_content="A"), DocumentChunk(page_content="B")]

    assert ContradictionAnalysisService.delta_filter(chunks, chunks) == []

  def test_delta_filter_empty_lists(self):
    """Testa retorno vazio para listas vazias."""
    assert ContradictionAnalysisService.delta_filter([], []) == []

  # ── get_chunks_references ──────────────────────────────────────────────── #

  @patch("langchain_chroma.Chroma")
  @patch("app.services.contradiction_analysis.MLModelsService.get_main_embeddings_model")
  def test_get_chunks_references_excludes_modified_and_maps_results(
    self, mock_get_embedder, mock_chroma
  ):
    """Testa criação do vector store sem chunks modificados e mapeamento de referências."""
    mock_embedder = MagicMock()
    mock_get_embedder.return_value = mock_embedder

    mock_vstore = MagicMock()
    mock_chroma.from_texts.return_value = mock_vstore

    lc_ref = LCDocument(page_content="Trecho intacto 1", metadata={"chunk_index": 0})
    mock_vstore.similarity_search_with_score.return_value = [(lc_ref, 0.15)]

    intact_1 = DocumentChunk(page_content="Trecho intacto 1", metadata={"chunk_index": 0})
    modified_1 = DocumentChunk(page_content="Trecho alterado", metadata={"chunk_index": 1})
    intact_2 = DocumentChunk(page_content="Trecho intacto 2", metadata={"chunk_index": 2})

    revised_chunks = [intact_1, modified_1, intact_2]
    mod_chunks = [modified_1]

    result = ContradictionAnalysisService.get_chunks_references(
      revised_chunks, mod_chunks
    )

    mock_get_embedder.assert_called_once()
    mock_chroma.from_texts.assert_called_once_with(
      texts=["Trecho intacto 1", "Trecho intacto 2"],
      embedding=mock_embedder,
      metadatas=[{"chunk_index": 0}, {"chunk_index": 2}],
    )
    mock_vstore.similarity_search_with_score.assert_called_once_with(
      "Trecho alterado", 7
    )

    assert len(result) == 1
    chunk, refs = result[0]
    assert chunk == modified_1
    assert len(refs) == 1
    assert isinstance(refs[0], DocumentChunk)
    assert refs[0].page_content == "Trecho intacto 1"
    assert refs[0].metadata == {"chunk_index": 0}

  @patch("langchain_chroma.Chroma")
  @patch("app.services.contradiction_analysis.MLModelsService.get_main_embeddings_model")
  def test_get_chunks_references_empty_mod_chunks(
    self, mock_get_embedder, mock_chroma
  ):
    """Testa comportamento quando não há chunks modificados ou adicionados."""
    mock_vstore = MagicMock()
    mock_chroma.from_texts.return_value = mock_vstore

    revised_chunks = [DocumentChunk(page_content="Intacto", metadata={"chunk_index": 0})]

    result = ContradictionAnalysisService.get_chunks_references(revised_chunks, [])

    assert result == []
    mock_vstore.similarity_search_with_score.assert_not_called()

  # ── build_context_windows ──────────────────────────────────────────────── #

  def test_build_context_windows_single_item_default_window(self):
    """Testa formatação de janela de contexto com um único trecho alterado e referências."""
    changed = DocumentChunk(page_content="Prazo alterado para 30 dias.")
    ref1 = DocumentChunk(page_content="Multa aplicada após 15 dias.")
    ref2 = DocumentChunk(page_content="Vigência de 60 dias.")

    windows = ContradictionAnalysisService.build_context_windows(
      [(changed, [ref1, ref2])]
    )

    assert len(windows) == 1
    window = windows[0]
    assert "## Trecho Alterado #1\nPrazo alterado para 30 dias.\n\n" in window
    assert "##### Referência #1\nMulta aplicada após 15 dias.\n\n" in window
    assert "##### Referência #2\nVigência de 60 dias.\n\n" in window
    assert "========================================" not in window

  def test_build_context_windows_multiple_items_with_window_size_gt_1(self):
    """Testa agrupamento em múltiplas janelas quando window_size > 1."""
    mapped = [
      (DocumentChunk(page_content="Alt 1"), [DocumentChunk(page_content="Ref 1")]),
      (DocumentChunk(page_content="Alt 2"), [DocumentChunk(page_content="Ref 2")]),
      (DocumentChunk(page_content="Alt 3"), [DocumentChunk(page_content="Ref 3")]),
    ]

    windows = ContradictionAnalysisService.build_context_windows(mapped, window_size=2)

    assert len(windows) == 2
    assert "## Trecho Alterado #1\nAlt 1" in windows[0]
    assert "## Trecho Alterado #2\nAlt 2" in windows[0]
    assert "========================================" in windows[0]

    assert "## Trecho Alterado #1\nAlt 3" in windows[1]
    assert "========================================" not in windows[1]

  def test_build_context_windows_without_references(self):
    """Testa formatação quando o trecho alterado não possui referências."""
    changed = DocumentChunk(page_content="Trecho isolado.")

    windows = ContradictionAnalysisService.build_context_windows([(changed, [])])

    assert len(windows) == 1
    assert "## Trecho Alterado #1\nTrecho isolado.\n\n" in windows[0]
    assert "##### Referência" not in windows[0]

  # ── analysis ───────────────────────────────────────────────────────────── #

  @patch("app.services.contradiction_analysis.JsonOutputParser")
  @patch("app.services.contradiction_analysis.ChatPromptTemplate")
  @patch("app.services.contradiction_analysis.MLModelsService.get_main_llm_model")
  @patch.object(ContradictionAnalysisService, "build_context_windows")
  @patch.object(ContradictionAnalysisService, "get_chunks_references")
  @patch.object(ContradictionAnalysisService, "delta_filter")
  @patch.object(ContradictionAnalysisService, "classify_chunks")
  @patch.object(ContradictionAnalysisService, "structurally_split_document")
  def test_analysis_success_aggregates_multiple_windows(
    self,
    mock_split,
    mock_classify,
    mock_delta,
    mock_get_refs,
    mock_build_windows,
    mock_get_llm,
    mock_prompt_cls,
    mock_parser_cls,
  ):
    """Testa fluxo completo de analysis agregando conflitos de múltiplas janelas."""
    orig_chunk = DocumentChunk(page_content="original")
    rev_chunk = DocumentChunk(page_content="revisado")
    added_chunk = DocumentChunk(page_content="adicionado")

    orig_doc = Document(page_content="original", chunks=[orig_chunk])
    rev_doc = Document(page_content="revisado adicionado", chunks=[rev_chunk, added_chunk])

    mock_split.side_effect = [orig_doc, rev_doc]
    mock_classify.return_value = DocumentsRevision(
      pairs=[ChunkPair(orig_chunk, rev_chunk)],
      added=[added_chunk],
      removed=[],
    )
    mock_delta.return_value = [0]
    mock_get_refs.return_value = [
      (rev_chunk, [DocumentChunk(page_content="ref1")]),
      (added_chunk, [DocumentChunk(page_content="ref2")]),
    ]
    mock_build_windows.return_value = ["janela_1", "janela_2"]

    mock_chain = MagicMock()
    mock_chain.invoke.side_effect = [
      [_make_conflict_dict(changed_section="Alt 1")],
      [_make_conflict_dict(changed_section="Alt 2", severity="low")],
    ]
    mock_prompt = MagicMock()
    mock_prompt.__or__.return_value.__or__.return_value = mock_chain
    mock_prompt_cls.from_messages.return_value = mock_prompt

    result = ContradictionAnalysisService.analysis(orig_doc, rev_doc, "pt-BR")

    assert isinstance(result, ContradictionResultParser)
    assert result.total_conflicts == 2
    assert len(result.items) == 2
    assert result.items[0]["conflict_id"] == "c1"
    assert result.items[1]["conflict_id"] == "c2"
    assert mock_chain.invoke.call_count == 2
    mock_chain.invoke.assert_any_call({"context_window": "janela_1"})
    mock_chain.invoke.assert_any_call({"context_window": "janela_2"})
    mock_get_llm.assert_called_once()
    mock_parser_cls.assert_called_once()

  @patch("app.services.contradiction_analysis.JsonOutputParser")
  @patch("app.services.contradiction_analysis.ChatPromptTemplate")
  @patch("app.services.contradiction_analysis.MLModelsService.get_main_llm_model")
  @patch.object(ContradictionAnalysisService, "build_context_windows")
  @patch.object(ContradictionAnalysisService, "get_chunks_references")
  @patch.object(ContradictionAnalysisService, "delta_filter")
  @patch.object(ContradictionAnalysisService, "classify_chunks")
  @patch.object(ContradictionAnalysisService, "structurally_split_document")
  def test_analysis_retries_once_when_model_returns_non_list(
    self,
    mock_split,
    mock_classify,
    mock_delta,
    mock_get_refs,
    mock_build_windows,
    mock_get_llm,
    mock_prompt_cls,
    mock_parser_cls,
  ):
    """Testa retry único quando o LLM retorna um tipo diferente de lista na primeira chamada."""
    chunk = DocumentChunk(page_content="texto")
    orig_doc = Document(page_content="texto", chunks=[chunk])
    rev_doc = Document(page_content="texto", chunks=[chunk])

    mock_split.side_effect = [orig_doc, rev_doc]
    mock_classify.return_value = DocumentsRevision(pairs=[], added=[chunk], removed=[])
    mock_delta.return_value = []
    mock_get_refs.return_value = [(chunk, [])]
    mock_build_windows.return_value = ["janela_1"]

    mock_chain = MagicMock()
    mock_chain.invoke.side_effect = [
      {"erro": "formato inesperado"},
      [_make_conflict_dict()],
    ]
    mock_prompt = MagicMock()
    mock_prompt.__or__.return_value.__or__.return_value = mock_chain
    mock_prompt_cls.from_messages.return_value = mock_prompt

    result = ContradictionAnalysisService.analysis(orig_doc, rev_doc, "pt-BR")

    assert result.total_conflicts == 1
    assert mock_chain.invoke.call_count == 2

  @patch("app.services.contradiction_analysis.JsonOutputParser")
  @patch("app.services.contradiction_analysis.ChatPromptTemplate")
  @patch("app.services.contradiction_analysis.MLModelsService.get_main_llm_model")
  @patch.object(ContradictionAnalysisService, "build_context_windows")
  @patch.object(ContradictionAnalysisService, "get_chunks_references")
  @patch.object(ContradictionAnalysisService, "delta_filter")
  @patch.object(ContradictionAnalysisService, "classify_chunks")
  @patch.object(ContradictionAnalysisService, "structurally_split_document")
  def test_analysis_raises_when_model_fails_to_return_list_after_retry(
    self,
    mock_split,
    mock_classify,
    mock_delta,
    mock_get_refs,
    mock_build_windows,
    mock_get_llm,
    mock_prompt_cls,
    mock_parser_cls,
  ):
    """Testa exceção quando o LLM não retorna lista mesmo após o retry."""
    chunk = DocumentChunk(page_content="texto")
    orig_doc = Document(page_content="texto", chunks=[chunk])
    rev_doc = Document(page_content="texto", chunks=[chunk])

    mock_split.side_effect = [orig_doc, rev_doc]
    mock_classify.return_value = DocumentsRevision(pairs=[], added=[chunk], removed=[])
    mock_delta.return_value = []
    mock_get_refs.return_value = [(chunk, [])]
    mock_build_windows.return_value = ["janela_1"]

    mock_chain = MagicMock()
    mock_chain.invoke.side_effect = [{"nao": "lista"}, {"ainda_nao": "lista"}]
    mock_prompt = MagicMock()
    mock_prompt.__or__.return_value.__or__.return_value = mock_chain
    mock_prompt_cls.from_messages.return_value = mock_prompt

    with pytest.raises(Exception, match="Modelo não retornou uma lista"):
      ContradictionAnalysisService.analysis(orig_doc, rev_doc, "pt-BR")

    assert mock_chain.invoke.call_count == 2

  @patch.object(ContradictionAnalysisService, "classify_chunks")
  @patch.object(ContradictionAnalysisService, "structurally_split_document")
  def test_analysis_raises_when_no_pairs_and_no_added(self, mock_split, mock_classify):
    """Testa exceção quando classify_chunks não retorna pares nem adicionados."""
    orig_doc = Document(page_content="A", chunks=[])
    rev_doc = Document(page_content="B", chunks=[])

    mock_split.side_effect = [orig_doc, rev_doc]
    mock_classify.return_value = DocumentsRevision(pairs=[], added=[], removed=[])

    with pytest.raises(Exception, match="não classificou nenhum chunk"):
      ContradictionAnalysisService.analysis(orig_doc, rev_doc, "pt-BR")

  @patch.object(ContradictionAnalysisService, "delta_filter")
  @patch.object(ContradictionAnalysisService, "classify_chunks")
  @patch.object(ContradictionAnalysisService, "structurally_split_document")
  def test_analysis_raises_when_no_chunks_after_delta_filter(
    self, mock_split, mock_classify, mock_delta
  ):
    """Testa exceção quando nenhum chunk difere após o filtro delta e não há adicionados."""
    chunk = DocumentChunk(page_content="igual")
    orig_doc = Document(page_content="igual", chunks=[chunk])
    rev_doc = Document(page_content="igual", chunks=[chunk])

    mock_split.side_effect = [orig_doc, rev_doc]
    mock_classify.return_value = DocumentsRevision(
      pairs=[ChunkPair(chunk, chunk)], added=[], removed=[]
    )
    mock_delta.return_value = []

    with pytest.raises(Exception, match="após filtragem"):
      ContradictionAnalysisService.analysis(orig_doc, rev_doc, "pt-BR")

  @patch.object(ContradictionAnalysisService, "get_chunks_references")
  @patch.object(ContradictionAnalysisService, "delta_filter")
  @patch.object(ContradictionAnalysisService, "classify_chunks")
  @patch.object(ContradictionAnalysisService, "structurally_split_document")
  def test_analysis_raises_when_no_chunks_after_references_mapping(
    self, mock_split, mock_classify, mock_delta, mock_get_refs
  ):
    """Testa exceção quando get_chunks_references retorna lista vazia."""
    chunk = DocumentChunk(page_content="novo")
    orig_doc = Document(page_content="", chunks=[])
    rev_doc = Document(page_content="novo", chunks=[chunk])

    mock_split.side_effect = [orig_doc, rev_doc]
    mock_classify.return_value = DocumentsRevision(pairs=[], added=[chunk], removed=[])
    mock_delta.return_value = []
    mock_get_refs.return_value = []

    with pytest.raises(Exception, match="após mapeamento das referências"):
      ContradictionAnalysisService.analysis(orig_doc, rev_doc, "pt-BR")
