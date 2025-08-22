# metadata_extractor.py

from llama_index.llms.openai import OpenAI

# Initialize LLM
llm = OpenAI(model="gpt-40-mini", temperature=0)

def extract_metadata(text_chunk):
    prompt = f"""
You are a helpful assistant. From the following academic text, extract the following:
- First Author (only the first listed author surname)
- Year Published (four-digit year like 2021)
- Study Modality (choose one: CLEERLY(AI-QCT), CCTA, SPECT, PET, ICA, Other)

If unsure, say 'Unknown'.

Text:
\"\"\"
{text_chunk}
\"\"\"

Return the output in JSON format exactly like:
{{
  "first_author": "...",
  "year_published": "...",
  "modality": "..."
}}
"""

    response = llm.complete(prompt)
    return response.text
