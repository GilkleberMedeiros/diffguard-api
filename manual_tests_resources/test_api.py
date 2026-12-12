import httpx as clientx 
from pathlib import Path

URL = "http://localhost:8000/analysis"

base_path = Path(".")
file1 = base_path.joinpath("test_docs/nexus_spec.txt")
file2 = base_path.joinpath("test_docs/nexus_spec-revised.txt")

cnt1 = file1.read_text()
cnt2 = file2.read_text()


res = clientx.post(
  URL, 
  json={
    "base_document": cnt1,
    "language": "pt-BR",
    "modules": [
      "contradiction",
      "devil_advocate"
    ],
    "revised_document": cnt2
  }, 
  timeout=1000
)

print(res.status_code)
if res.headers.get("Content-Type") == "application/json":
  print(res.json())
else:
  print(res.content)