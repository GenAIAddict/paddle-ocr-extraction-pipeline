"""
FastAPI application entry point for Paddle OCR Extraction Pipeline
"""

from fastapi import FastAPI

app = FastAPI(
    title="Paddle OCR Extraction Pipeline",
    description="Document intelligence system using PaddleOCR and VLM processing",
    version="1.0.0"
)

@app.get("/")
async def root():
    return {"message": "Paddle OCR Extraction Pipeline API"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)