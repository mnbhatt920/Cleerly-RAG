import os
import requests
from zipfile import ZipFile

CORPUS_URL = "https://drive.google.com/file/d/1Vsqft4vxxyK3pQfW7GCLjYvsPTVDenns/view?usp=drive_link"
CORPUS_URL = "https://drive.google.com/uc?export=download&id=1Vsqft4vxxyK3pQfW7GCLjYvsPTVDenns"
def download_full_corpus(data_path="data/full_corpus"):
    if os.path.exists(data_path):
        return
    
    os.makedirs(data_path, exist_ok=True)
    zip_path = "full_corpus.zip"
    response = requests.get(CORPUS_URL)
    with open(zip_path, "wb")  as f:
        f.write(response.content)
    with ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall("data/full_corpus")
        
    os.remove(zip_path)
    