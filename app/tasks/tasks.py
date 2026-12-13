from app.configs import celery_app
from app.dtos import Document


def _run_contradiction_analysis(original_document: str, revised_document: str, language: str): 
  """
  Executa a análise de contradição entre dois documentos.
  
  Args:
      original_document (Document): Documento original.
      revised_document (Document): Documento revisado.
      language (str): Idioma dos documentos.

  Returns:
      dict: Resultados da análise de contradição.
  """
  from app.services.contradiction_analysis import ContradictionAnalysisService

  service = ContradictionAnalysisService()
  original_document = Document(page_content=original_document)
  revised_document = Document(page_content=revised_document)

  result = service.analysis(original_document, revised_document, language)
  return result.model_dump(mode="json")


run_contradiction_analysis = celery_app.task(_run_contradiction_analysis, name="app.tasks.tasks.run_contradiction_analysis")