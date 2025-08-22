from fastapi import FastAPI, UploadFile, File, HTTPException
import traceback
from docling.document_converter import DocumentConverter
import tempfile

app = FastAPI()
converter = DocumentConverter()  # Uses default ONNX/VLM pipeline

@app.post("/tag")
async def tag_pdf(file: UploadFile = File(...)):
    try:
        # Write uploaded file to a temporary file
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(await file.read())
            tmp.flush()

            # Convert PDF to tagged XML
            result = converter.convert(tmp.name)
            tagged = result.document.export_to_doctags()
            return tagged

    except Exception as e:
        print("Exception during tagging:", traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Tagging failed: {e}")
