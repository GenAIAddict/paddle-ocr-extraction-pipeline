# Implementation Plan

- [x] 1. Set up project structure and dependencies
  - Create FastAPI project structure with directories for models, services, and API routes
  - Create requirements.txt with PaddlePaddle GPU (CUDA 12.6), PaddleOCR, FastAPI, and other dependencies
  - Create .env.example file for configuration template
  - Create README.md with CUDA 12.6 setup instructions
  - _Requirements: 2.5, 10.1_

- [ ] 2. Implement configuration management
  - Create config.py with Pydantic settings for GPU, VLM, and processing parameters
  - Implement environment variable loading with validation
  - Add GPU detection and fallback logic
  - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5, 2.2, 2.3_

- [ ] 3. Create data models and schemas
  - Define Pydantic models for LayoutRegion, TextResult, TableResult, ChartResult, ImageDescription
  - Create ProcessingResult, PageResult, TextRegion, and VisualElement models
  - Define API request/response schemas for upload, status, and results endpoints
  - _Requirements: 8.1, 8.2_

- [ ] 4. Implement document processor
  - Create DocumentProcessor class with file validation for PDF and image formats
  - Implement PDF to image conversion using PyMuPDF
  - Add image loading functionality with Pillow
  - Implement temporary file management with UUID-based naming and cleanup
  - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 7.5_

- [ ] 5. Implement layout analyzer with PP-Structure
  - Create LayoutAnalyzer class with PaddleOCR PP-Structure initialization
  - Implement GPU/CPU detection and initialization with proper error handling
  - Add layout analysis method that returns regions with type, bbox, and confidence
  - Implement reading order sorting for detected regions
  - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 2.1, 2.2, 2.3, 2.4_

- [ ] 6. Implement OCR engine
  - Create OCREngine class with PaddleOCR initialization for GPU
  - Implement text extraction method that processes image regions
  - Add confidence score filtering and bounding box extraction
  - Implement error handling for failed OCR operations
  - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_

- [ ] 7. Implement VLM processor base and Gemini provider
  - Create abstract VLMProcessor base class with methods for table, chart, and image processing
  - Implement GeminiVLMProcessor with API integration
  - Add image encoding to base64 for API transmission
  - Implement retry logic with exponential backoff for API calls
  - Create provider-specific prompts for table extraction, chart interpretation, and image description
  - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7_

- [ ] 8. Implement picture-in-picture detection
  - Add nested image detection logic to VLMProcessor
  - Implement image region extraction for detected nested images
  - Add relationship tracking between parent and nested images
  - Integrate nested image processing into VLM workflow
  - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5_

- [ ] 9. Implement pipeline orchestrator
  - Create PipelineOrchestrator class with document processing workflow
  - Implement sequential processing: layout analysis → OCR → VLM processing
  - Add in-memory status tracking with ProcessingState model
  - Implement error handling with partial results support
  - Add processing timeout and cleanup logic
  - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5_

- [ ] 10. Implement result aggregator
  - Create ResultAggregator class to combine outputs from all stages
  - Implement JSON serialization for ProcessingResult
  - Add bounding box coordinate normalization
  - Ensure all confidence scores and metadata are included
  - _Requirements: 8.1, 8.2_

- [ ] 11. Create FastAPI endpoints
  - Implement POST /api/upload endpoint with file upload handling
  - Create GET /api/status/{document_id} endpoint for status polling
  - Implement GET /api/results/{document_id} endpoint for result retrieval
  - Add POST /api/configure endpoint for VLM configuration updates
  - Implement proper error responses with status codes
  - _Requirements: 8.3, 8.4, 8.5_

- [ ] 12. Create simple web interface
  - Create HTML page with file upload form and drag-and-drop support
  - Implement JavaScript for file upload with progress tracking
  - Add status polling logic with visual progress indicator
  - Create results display with tabs for text, tables, and visual elements
  - Implement error display with user-friendly messages
  - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5_

- [ ] 13. Add Docker support
  - Create Dockerfile with CUDA 12.6 base image
  - Add PaddlePaddle GPU and PaddleOCR installation steps
  - Configure environment variables and volume mounts
  - Create docker-compose.yml for easy deployment
  - _Requirements: 2.5_

- [ ] 14. Create setup and documentation
  - Write comprehensive README with installation instructions for CUDA 12.6
  - Document API endpoints with example requests/responses
  - Add troubleshooting guide for common GPU setup issues
  - Create example usage scripts
  - _Requirements: 2.5, 10.1_

- [ ] 15. Integration and end-to-end testing
  - Create sample documents (PDF with text, tables, charts, images)
  - Test complete pipeline with multi-page PDF
  - Verify GPU utilization during processing
  - Test CPU fallback when GPU unavailable
  - Validate output format and data accuracy
  - _Requirements: 1.5, 2.3, 7.1, 7.2, 7.3, 8.1_
