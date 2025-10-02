# Design Document

## Overview

The Paddle OCR Extraction Pipeline is a document intelligence system that combines layout analysis, OCR, and VLM processing to extract structured content from documents. The system uses PaddleOCR's PP-Structure for layout detection, PaddleOCR for text extraction, and configurable VLM services (local or hosted) for understanding complex visual elements.

The architecture follows a pipeline pattern where documents flow through sequential processing stages, with each stage enriching the extracted data. The system is designed to be GPU-accelerated using CUDA 12.6 and provides both API and web interface access.

## Architecture

### High-Level Architecture

```mermaid
graph TB
    A[User Upload] --> B[Document Processor]
    B --> C[Layout Analyzer PP-Structure]
    C --> D{Region Type}
    D -->|Text| E[PaddleOCR Text Extraction]
    D -->|Table/Chart/Image| F[Image Region Extractor]
    F --> G[VLM Processor]
    G --> H[Result Aggregator]
    E --> H
    H --> I[Structured Output]
    I --> J[API Response]
    I --> K[Web UI Display]
```

### Technology Stack

- **Backend Framework**: FastAPI (Python) - for REST API and async processing
- **OCR Engine**: PaddleOCR with PP-Structure v2
- **GPU Support**: PaddlePaddle GPU version for CUDA 12.6
- **VLM Integration**: 
  - Local: Support for models via transformers/llama.cpp
  - Hosted: Google Gemini API
- **Document Processing**: PyMuPDF (fitz) for PDF handling, Pillow for images
- **Frontend**: Simple HTML/JavaScript with file upload and results display
- **Storage**: Temporary file storage with cleanup

### System Components

1. **API Layer** - FastAPI endpoints for upload, status, and results
2. **Document Processor** - Handles file validation and format conversion
3. **Layout Analyzer** - PP-Structure integration for document layout detection
4. **OCR Engine** - PaddleOCR for text extraction
5. **VLM Processor** - Abstraction layer for local/hosted VLM services
6. **Pipeline Orchestrator** - Coordinates the extraction workflow
7. **Result Aggregator** - Combines outputs into structured format

## Components and Interfaces

### 1. Document Processor

**Responsibility**: Handle document uploads, validation, and conversion to processable format.

**Interface**:
```python
class DocumentProcessor:
    def validate_document(self, file: UploadFile) -> bool
    def convert_pdf_to_images(self, pdf_path: str) -> List[np.ndarray]
    def load_image(self, image_path: str) -> np.ndarray
    def cleanup_temp_files(self, file_paths: List[str]) -> None
```

**Key Details**:
- Accepts PDF, PNG, JPG, JPEG, TIFF formats
- Converts PDF pages to images for processing
- Maximum file size: 50MB (configurable)
- Temporary storage in `/tmp` directory with UUID-based naming

### 2. Layout Analyzer

**Responsibility**: Detect document layout regions using PP-Structure.

**Interface**:
```python
class LayoutAnalyzer:
    def __init__(self, use_gpu: bool = True, gpu_mem: int = 8000)
    def analyze_layout(self, image: np.ndarray) -> List[LayoutRegion]
    
class LayoutRegion:
    type: str  # 'text', 'table', 'figure', 'title', 'list'
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    image_crop: np.ndarray
```

**Key Details**:
- Uses PP-StructureV2 model
- GPU-accelerated inference
- Returns regions sorted by reading order (top-to-bottom, left-to-right)
- Confidence threshold: 0.5 (configurable)

### 3. OCR Engine

**Responsibility**: Extract text from text regions using PaddleOCR.

**Interface**:
```python
class OCREngine:
    def __init__(self, use_gpu: bool = True, lang: str = 'en')
    def extract_text(self, image: np.ndarray) -> List[TextResult]
    
class TextResult:
    text: str
    bbox: List[List[int]]  # polygon coordinates
    confidence: float
```

**Key Details**:
- Uses PaddleOCR v2.7+ with GPU support
- Multi-language support (default: English)
- Returns text with bounding boxes and confidence scores
- Handles rotated text

### 4. VLM Processor

**Responsibility**: Process visual elements (tables, charts, images) using VLM.

**Interface**:
```python
class VLMProcessor:
    def __init__(self, provider: str, config: Dict)
    def process_table(self, image: np.ndarray) -> TableResult
    def process_chart(self, image: np.ndarray) -> ChartResult
    def process_image(self, image: np.ndarray) -> ImageDescription
    def detect_nested_images(self, image: np.ndarray) -> List[np.ndarray]

class TableResult:
    structured_data: List[List[str]]  # 2D array
    markdown: str
    confidence: float

class ChartResult:
    description: str
    data_points: Optional[Dict]
    chart_type: str

class ImageDescription:
    description: str
    objects: List[str]
    nested_images: List[ImageDescription]
```

**Key Details**:
- Supports multiple VLM providers (Gemini, local models)
- Provider-specific prompts for optimal extraction
- Retry logic with exponential backoff for API calls
- Base64 image encoding for API transmission

### 5. Pipeline Orchestrator

**Responsibility**: Coordinate the extraction workflow and manage processing state.

**Interface**:
```python
class PipelineOrchestrator:
    def process_document(self, document_id: str, file_path: str) -> ProcessingResult
    def get_status(self, document_id: str) -> ProcessingStatus
    
class ProcessingResult:
    document_id: str
    pages: List[PageResult]
    processing_time: float
    errors: List[str]

class PageResult:
    page_number: int
    text_regions: List[TextRegion]
    visual_elements: List[VisualElement]
    
class TextRegion:
    text: str
    bbox: Tuple[int, int, int, int]
    confidence: float

class VisualElement:
    type: str  # 'table', 'chart', 'image'
    bbox: Tuple[int, int, int, int]
    content: Union[TableResult, ChartResult, ImageDescription]
```

**Key Details**:
- Async processing with status tracking
- In-memory status storage (can be extended to Redis)
- Error handling with partial results
- Processing timeout: 5 minutes per document

### 6. API Layer

**Endpoints**:

```python
POST /api/upload
    - Accepts: multipart/form-data with document file
    - Returns: {"document_id": str, "status": "processing"}

GET /api/status/{document_id}
    - Returns: {"status": str, "progress": int, "message": str}

GET /api/results/{document_id}
    - Returns: ProcessingResult as JSON

POST /api/configure
    - Accepts: VLM configuration (provider, API keys, etc.)
    - Returns: {"status": "configured"}
```

### 7. Web Interface

**Components**:
- Upload form with drag-and-drop support
- Progress indicator during processing
- Results viewer with tabs for different content types
- Error display with retry option

**Technology**: Vanilla JavaScript with Fetch API, no framework dependencies

## Data Models

### Configuration Model

```python
class AppConfig:
    # PaddleOCR Settings
    use_gpu: bool = True
    gpu_mem: int = 8000
    ocr_lang: str = 'en'
    
    # VLM Settings
    vlm_provider: str = 'gemini'  # 'gemini' or 'local'
    gemini_api_key: Optional[str] = None
    local_model_path: Optional[str] = None
    
    # Processing Settings
    max_file_size_mb: int = 50
    processing_timeout_seconds: int = 300
    confidence_threshold: float = 0.5
    
    # Storage
    temp_dir: str = '/tmp/paddle_ocr_pipeline'
```

### Document Processing State

```python
class ProcessingState:
    document_id: str
    status: str  # 'uploaded', 'processing', 'completed', 'failed'
    progress: int  # 0-100
    current_stage: str
    result: Optional[ProcessingResult]
    error: Optional[str]
    created_at: datetime
    updated_at: datetime
```

## CUDA 12.6 Setup Strategy

### Installation Approach

The key challenge with PaddleOCR and CUDA 12.6 is ensuring compatible versions. Here's the recommended setup:

1. **CUDA 12.6 Installation**:
   - Install CUDA Toolkit 12.6 from NVIDIA
   - Set environment variables: `CUDA_HOME`, `LD_LIBRARY_PATH`

2. **PaddlePaddle GPU Installation**:
   - Use PaddlePaddle 2.6.0+ which supports CUDA 12.x
   - Install command: `python -m pip install paddlepaddle-gpu==2.6.0.post126 -f https://www.paddlepaddle.org.cn/whl/linux/mkl/avx/stable.html`
   - Note: The `.post126` suffix indicates CUDA 12.6 compatibility

3. **PaddleOCR Installation**:
   - Install after PaddlePaddle: `pip install paddleocr>=2.7.0`
   - Install PP-Structure dependencies: `pip install paddleocr[structure]`

4. **Verification**:
   ```python
   import paddle
   print(paddle.device.cuda.device_count())  # Should show GPU count
   print(paddle.device.get_device())  # Should show 'gpu:0'
   ```

### Docker Alternative

For easier deployment, provide a Dockerfile with pre-configured CUDA 12.6 environment:

```dockerfile
FROM nvidia/cuda:12.6.0-cudnn8-runtime-ubuntu22.04

# Install Python and dependencies
RUN apt-get update && apt-get install -y python3.10 python3-pip

# Install PaddlePaddle GPU
RUN pip install paddlepaddle-gpu==2.6.0.post126 -f https://www.paddlepaddle.org.cn/whl/linux/mkl/avx/stable.html

# Install PaddleOCR and dependencies
RUN pip install paddleocr[structure]>=2.7.0

# Application setup
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

## Error Handling

### Error Categories

1. **Upload Errors**:
   - Invalid file format → Return 400 with supported formats
   - File too large → Return 413 with size limit
   - Corrupted file → Return 422 with validation error

2. **Processing Errors**:
   - GPU out of memory → Fall back to CPU, log warning
   - OCR failure on region → Skip region, continue processing
   - VLM API timeout → Retry 3 times, then return raw image
   - Layout detection failure → Return error, suggest image quality issues

3. **System Errors**:
   - CUDA not available → Fall back to CPU with warning
   - VLM service unavailable → Queue for retry or return partial results
   - Disk space full → Clean up old temp files, return 507

### Error Response Format

```json
{
  "error": {
    "code": "OCR_PROCESSING_FAILED",
    "message": "Failed to process page 3",
    "details": "GPU memory exceeded",
    "recoverable": true,
    "partial_results": {...}
  }
}
```

## Testing Strategy

### Unit Tests

1. **Document Processor Tests**:
   - Test file validation with various formats
   - Test PDF to image conversion
   - Test cleanup of temporary files

2. **Layout Analyzer Tests**:
   - Test with sample documents containing different layouts
   - Test region type classification accuracy
   - Test bounding box extraction

3. **OCR Engine Tests**:
   - Test text extraction accuracy with known samples
   - Test confidence score thresholds
   - Test multi-language support

4. **VLM Processor Tests**:
   - Mock VLM API responses
   - Test table structure extraction
   - Test nested image detection

### Integration Tests

1. **End-to-End Pipeline**:
   - Upload sample documents and verify complete extraction
   - Test with multi-page PDFs
   - Test with documents containing all element types

2. **API Tests**:
   - Test all endpoints with valid/invalid inputs
   - Test concurrent uploads
   - Test status polling

3. **GPU Tests**:
   - Verify GPU utilization during processing
   - Test CPU fallback when GPU unavailable
   - Test memory management

### Performance Tests

1. **Throughput**: Process 100 single-page documents in < 5 minutes
2. **Latency**: Single page processing < 3 seconds (GPU)
3. **Memory**: Peak GPU memory < 6GB for typical documents
4. **Concurrency**: Handle 10 concurrent uploads without degradation

## Deployment Considerations

### Environment Variables

```bash
# CUDA
CUDA_VISIBLE_DEVICES=0

# Application
APP_ENV=production
MAX_FILE_SIZE_MB=50
TEMP_DIR=/tmp/paddle_ocr_pipeline

# VLM Configuration
VLM_PROVIDER=gemini
GEMINI_API_KEY=your_api_key_here

# Optional: Local VLM
LOCAL_MODEL_PATH=/models/llava-v1.5-7b
```

### Resource Requirements

- **GPU**: NVIDIA GPU with 8GB+ VRAM (RTX 3070 or better)
- **RAM**: 16GB minimum
- **Storage**: 10GB for models + temp space for processing
- **CPU**: 4+ cores recommended

### Scaling Considerations

- Use task queue (Celery/RQ) for async processing at scale
- Implement result caching for repeated documents
- Consider model serving with Triton for high throughput
- Add Redis for distributed status tracking
