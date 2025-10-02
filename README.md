# Paddle OCR Extraction Pipeline

A document intelligence system that combines layout analysis, OCR, and VLM processing to extract structured content from documents using PaddleOCR with CUDA 12.6 GPU acceleration.

## Features

- **Document Upload**: Support for PDF and image formats (PNG, JPG, JPEG, TIFF)
- **Layout Analysis**: PP-Structure for intelligent document layout detection
- **OCR Processing**: PaddleOCR with GPU acceleration for text extraction
- **VLM Integration**: Support for both local and hosted VLM services (Gemini)
- **Picture-in-Picture**: Detection and processing of nested images
- **REST API**: FastAPI-based endpoints for integration
- **Web Interface**: Simple upload and results viewing interface

## Prerequisites

### CUDA 12.6 Setup

This application requires NVIDIA GPU with CUDA 12.6 support for optimal performance.

#### 1. Install CUDA Toolkit 12.6

**Ubuntu/Debian:**
```bash
# Download and install CUDA 12.6
wget https://developer.download.nvidia.com/compute/cuda/12.6.0/local_installers/cuda_12.6.0_560.28.03_linux.run
sudo sh cuda_12.6.0_560.28.03_linux.run
```

**Alternative - Using Package Manager:**
```bash
# Add NVIDIA package repository
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update

# Install CUDA 12.6
sudo apt-get install cuda-toolkit-12-6
```

#### 2. Set Environment Variables

Add to your `~/.bashrc` or `~/.zshrc`:
```bash
export CUDA_HOME=/usr/local/cuda-12.6
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

Reload your shell:
```bash
source ~/.bashrc  # or ~/.zshrc
```

#### 3. Verify CUDA Installation

```bash
nvcc --version
nvidia-smi
```

### Python Environment

- Python 3.8 or higher
- pip package manager

## Installation

### 1. Clone Repository

```bash
git clone <repository-url>
cd paddle-ocr-extraction-pipeline
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: The PaddlePaddle GPU installation may take several minutes as it downloads CUDA-specific binaries.

### 4. Configure Environment

```bash
cp .env.example .env
# Edit .env with your configuration
```

### 5. Verify GPU Setup

```python
python -c "
import paddle
print(f'CUDA available: {paddle.device.cuda.device_count() > 0}')
print(f'GPU device: {paddle.device.get_device()}')
print(f'GPU count: {paddle.device.cuda.device_count()}')
"
```

Expected output:
```
CUDA available: True
GPU device: gpu:0
GPU count: 1
```

## Usage

### Start the API Server

```bash
python main.py
```

Or using uvicorn directly:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### API Endpoints

- `POST /api/upload` - Upload document for processing
- `GET /api/status/{document_id}` - Check processing status
- `GET /api/results/{document_id}` - Retrieve extraction results
- `POST /api/configure` - Update VLM configuration

### Web Interface

Access the web interface at: `http://localhost:8000`

## Docker Deployment

### Build Docker Image

```bash
docker build -t paddle-ocr-pipeline .
```

### Run with Docker Compose

```bash
docker-compose up -d
```

## Troubleshooting

### Common CUDA Issues

**1. "CUDA out of memory" error:**
- Reduce `GPU_MEMORY_MB` in .env file
- Process smaller documents
- Enable CPU fallback: `USE_GPU=false`

**2. "No CUDA-capable device" error:**
- Verify GPU is detected: `nvidia-smi`
- Check CUDA installation: `nvcc --version`
- Ensure correct NVIDIA drivers are installed

**3. PaddlePaddle installation issues:**
- Verify CUDA version compatibility
- Try CPU version first: `pip install paddlepaddle`
- Check Python version compatibility (3.8-3.11)

### Performance Optimization

**GPU Memory Management:**
- Monitor GPU usage: `nvidia-smi -l 1`
- Adjust batch sizes in configuration
- Use mixed precision if available

**Processing Speed:**
- Enable GPU acceleration: `USE_GPU=true`
- Increase `GPU_MEMORY_MB` if you have sufficient VRAM
- Process multiple documents concurrently

## Development

### Project Structure

```
paddle-ocr-extraction-pipeline/
├── app/
│   ├── models/          # Data models and schemas
│   ├── services/        # Business logic and processing
│   └── api/            # API routes and endpoints
├── main.py             # FastAPI application entry point
├── requirements.txt    # Python dependencies
├── .env.example       # Environment configuration template
└── README.md          # This file
```

### Running Tests

```bash
# Install test dependencies
pip install pytest pytest-asyncio

# Run tests
pytest
```

## License

[Your License Here]

## Contributing

[Contributing Guidelines Here]