The OCR-Pipeline script produce the json output which you can find at extrshortprezziario2025_ocr.json

The goal here is to write another standalone script which take as input this OCR output json and produce a parquet file with the embeddings.

Here's a practical strategy to build that final table from your OCR-extracted JSON structure.

## Pipeline Strategy

### Step 1 — Parse & Clean the Raw JSON

The OCR output already gives you HTML tables per page. You'd extract rows into a normalized structure, handling the known OCR quirks:

- **Price misalignment**: the OCR sometimes shifts prices one row down (visible in pages 3–4, e.g. Nr. 32 shows price of Nr. 31). You'll need a validation pass.
- **Truncated rows**: some rows split across pages (e.g. Nr. 13/14, Nr. 30/31, Nr. 81/82).
- **Header-only rows**: category headers (e.g. CAL25_01.A 03, CAL25_01.A 04) have no price — filter or mark them.

```python
from bs4 import BeautifulSoup
import json, re

records = []
for page in data["pages"]:
    soup = BeautifulSoup(page["text"], "html.parser")
    for row in soup.select("tbody tr"):
        cells = [td.get_text(" ", strip=True) for td in row.find_all("td")]
        if len(cells) == 4:
            records.append({
                "raw_code": cells[0],
                "raw_description": cells[1],
                "unit": cells[2],
                "raw_price": cells[3],
            })
```

### Step 2 — Normalize Codes & Prices

```python
def extract_code(raw):
    # Extract the CAL25_... tariff code
    match = re.search(r'CAL25_\S+', raw)
    return match.group(0) if match else None

def extract_price(raw_desc, raw_price):
    # Price sometimes lands in description as "euro (X/Y)"
    price_in_desc = re.search(r'euro \([\w/]+\)', raw_desc)
    try:
        return float(raw_price.replace(",", ".")) if raw_price.strip() else None
    except:
        return None
```

### Step 3 — Stitch Cross-Page Fragments

Rows truncated at page boundaries need to be merged. A simple heuristic: if a row has a valid code but empty/partial description, and the *next* row has no code, concatenate them.

```python
merged = []
i = 0
while i < len(records):
    row = records[i]
    if not row["raw_price"] and i + 1 < len(records):
        # likely continues on next row
        row["raw_description"] += " " + records[i+1]["raw_description"]
        row["raw_price"] = records[i+1]["raw_price"]
        i += 2
    else:
        merged.append(row)
        i += 1
```

### Step 4 — Generate Embeddings

Once you have clean `(code, description, price)` rows, batch-embed descriptions. Using the Anthropic embeddings API or any other provider (OpenAI, sentence-transformers locally):


locally with `sentence-transformers` (no API cost, good for Italian text):

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")
vectors = model.encode(descriptions, batch_size=32, show_progress_bar=True)
```

### Step 5 — Assemble & Store the Final Table

```python
import pandas as pd
import numpy as np

df = pd.DataFrame({
    "tariff_code": [r["code"] for r in clean_records],
    "description": [r["description"] for r in clean_records],
    "unit": [r["unit"] for r in clean_records],
    "price": [r["price"] for r in clean_records],
    "text_vector": vectors,   # list of float arrays
})

# For storage: Parquet preserves the array column natively
df.to_parquet("prezziario_2025.parquet", index=False)

# Or if going into pgvector / SQLite-vec:
# store as JSON blob or use the DB's native vector type
```

Here you have to check the already existed agemem embed script --> scripts/embed_document.py and adapt/refactor it to be used for this pipeline. 

---

## Key Decision Points

| Choice | Options | Recommendation |
|---|---|---|
| **Embedding model** | Voyage-3 (Anthropic), text-embedding-3 (OpenAI), multilingual-mpnet (local) | Local multilingual model if privacy matters, Voyage-3 for quality |
| **Storage** | Parquet, PostgreSQL + pgvector, SQLite + sqlite-vec | Parquet for analysis; pgvector if you need similarity search at scale |
| **Price misalignment fix** | Manual rules, LLM-assisted validation | Spot-check ~20 rows, then write rules; the pattern is consistent |

The biggest fragility is the **price-row misalignment** from the OCR — worth a targeted validation pass before embedding, since a corrupt price field is worse than a missing one.