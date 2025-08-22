import requests
from pathlib import Path
from tenacity import retry, stop_after_attempt, wait_fixed
from dotenv import load_dotenv
import os

load_dotenv()
HF_ACCESS_TOKEN = os.getenv("HF_ACCESS_TOKEN")

url = "https://mnbhatt920-docling-documentconverter.hf.space/tag"



file_path = Path("data/test/AI-guided quantitative plaque staging predicts long-term cv outcomes in patients at risk for atherosclerotic CVD_Nurmohamed 2024.pdf")
@retry(stop=stop_after_attempt(3), wait=wait_fixed(5))
def call_docling_api(url, file_path: Path) -> str:
    headers = {
        "Authorization": f"Bearer {HF_ACCESS_TOKEN}"
    }
    with open(str(file_path), "rb") as f:
        files = {"file": (file_path.name, f, "application/pdf")}
        response = requests.post(url=url, headers=headers, files=files)

    print(response.request.headers)
    print(response.request.body[:500])
    print(f"Status: {response.status_code}")
    print(response.text[:300])
    if response.status_code == 200:
        print("File uploaded successfully.")
    return response.text

call_docling_api(url, file_path)

        
        
    