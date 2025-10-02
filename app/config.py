"""
Configuration management for Paddle OCR Extraction Pipeline.

This module provides Pydantic-based configuration management with environment
variable loading, validation, and GPU detection capabilities.
"""

import os
import logging
from typing import Optional, Literal
from pathlib import Path

try:
    # Try new pydantic-settings package first
    from pydantic_settings import BaseSettings
    from pydantic import Field, validator
except ImportError:
    # Fall back to older pydantic version
    try:
        from pydantic import BaseSettings, Field, validator
    except ImportError:
        # If neither works, create a minimal BaseSettings for basic functionality
        from pydantic import BaseModel, Field, validator
        
        class BaseSettings(BaseModel):
            """Minimal BaseSettings implementation for compatibility."""
            
            class Config:
                env_file = ".env"
                env_file_encoding = "utf-8"
                case_sensitive = False
            
            def __init__(self, **kwargs):
                # Load from environment variables
                env_values = {}
                for field_name, field_info in self.__fields__.items():
                    env_var = getattr(field_info, 'env', field_name.upper())
                    if env_var and env_var in os.environ:
                        env_values[field_name] = os.environ[env_var]
                
                # Merge with provided kwargs
                env_values.update(kwargs)
                super().__init__(**env_values)

logger = logging.getLogger(__name__)


class AppConfig(BaseSettings):
    """
    Application configuration with environment variable support and validation.
    
    Supports configuration for PaddleOCR, VLM providers, processing parameters,
    and GPU settings with automatic fallback logic.
    """
    
    # Application Settings
    app_env: str = Field(default="development", env="APP_ENV")
    debug: bool = Field(default=False, env="DEBUG")
    
    # PaddleOCR Settings
    use_gpu: bool = Field(default=True, env="USE_GPU", description="Enable GPU acceleration for PaddleOCR")
    gpu_mem: int = Field(default=8000, env="GPU_MEM", description="GPU memory allocation in MB")
    ocr_lang: str = Field(default="en", env="OCR_LANG", description="OCR language code")
    confidence_threshold: float = Field(default=0.5, env="CONFIDENCE_THRESHOLD", description="Minimum confidence for OCR results")
    
    # VLM Settings
    vlm_provider: Literal["gemini", "local"] = Field(default="gemini", env="VLM_PROVIDER")
    gemini_api_key: Optional[str] = Field(default=None, env="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-1.5-flash", env="GEMINI_MODEL")
    local_model_path: Optional[str] = Field(default=None, env="LOCAL_MODEL_PATH")
    vlm_timeout_seconds: int = Field(default=30, env="VLM_TIMEOUT_SECONDS")
    vlm_max_retries: int = Field(default=3, env="VLM_MAX_RETRIES")
    
    # Processing Settings
    max_file_size_mb: int = Field(default=50, env="MAX_FILE_SIZE_MB")
    processing_timeout_seconds: int = Field(default=300, env="PROCESSING_TIMEOUT_SECONDS")
    max_concurrent_jobs: int = Field(default=5, env="MAX_CONCURRENT_JOBS")
    
    # Storage Settings
    temp_dir: str = Field(default="/tmp/paddle_ocr_pipeline", env="TEMP_DIR")
    cleanup_temp_files: bool = Field(default=True, env="CLEANUP_TEMP_FILES")
    
    # CUDA Settings
    cuda_visible_devices: Optional[str] = Field(default=None, env="CUDA_VISIBLE_DEVICES")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
    
    @validator("vlm_provider")
    def validate_vlm_provider(cls, v):
        """Validate VLM provider configuration."""
        if v not in ["gemini", "local"]:
            raise ValueError("VLM provider must be 'gemini' or 'local'")
        return v
    
    @validator("gemini_api_key")
    def validate_gemini_config(cls, v, values):
        """Validate Gemini API configuration when using Gemini provider."""
        if values.get("vlm_provider") == "gemini" and not v:
            logger.warning("Gemini API key not provided. VLM processing may fail.")
        return v
    
    @validator("local_model_path")
    def validate_local_model_config(cls, v, values):
        """Validate local model configuration when using local provider."""
        if values.get("vlm_provider") == "local":
            if not v:
                raise ValueError("Local model path is required when using local VLM provider")
            if not Path(v).exists():
                logger.warning(f"Local model path does not exist: {v}")
        return v
    
    @validator("temp_dir")
    def validate_temp_dir(cls, v):
        """Ensure temp directory exists or can be created."""
        temp_path = Path(v)
        try:
            temp_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Temp directory configured: {v}")
        except Exception as e:
            logger.error(f"Cannot create temp directory {v}: {e}")
            raise ValueError(f"Invalid temp directory: {v}")
        return v
    
    @validator("max_file_size_mb")
    def validate_file_size(cls, v):
        """Validate file size limits."""
        if v <= 0 or v > 1000:  # Max 1GB
            raise ValueError("File size must be between 1MB and 1000MB")
        return v
    
    @validator("confidence_threshold")
    def validate_confidence_threshold(cls, v):
        """Validate confidence threshold range."""
        if not 0.0 <= v <= 1.0:
            raise ValueError("Confidence threshold must be between 0.0 and 1.0")
        return v


class GPUDetector:
    """
    GPU detection and configuration utility.
    
    Provides methods to detect GPU availability, validate CUDA setup,
    and implement fallback logic for CPU processing.
    """
    
    def __init__(self):
        self._gpu_available = None
        self._gpu_count = None
        self._cuda_version = None
    
    def detect_gpu_availability(self) -> bool:
        """
        Detect if GPU is available for PaddlePaddle.
        
        Returns:
            bool: True if GPU is available and properly configured
        """
        if self._gpu_available is not None:
            return self._gpu_available
        
        try:
            import paddle
            
            # Check if CUDA is available
            if not paddle.device.is_compiled_with_cuda():
                logger.warning("PaddlePaddle was not compiled with CUDA support")
                self._gpu_available = False
                return False
            
            # Check GPU device count
            gpu_count = paddle.device.cuda.device_count()
            self._gpu_count = gpu_count
            
            if gpu_count == 0:
                logger.warning("No CUDA devices found")
                self._gpu_available = False
                return False
            
            # Try to get CUDA version
            try:
                import paddle.device.cuda as cuda
                self._cuda_version = cuda.get_device_properties().major
                logger.info(f"CUDA detected: {gpu_count} GPU(s) available")
            except Exception as e:
                logger.warning(f"Could not get CUDA version: {e}")
            
            # Test GPU initialization
            try:
                paddle.device.set_device('gpu:0')
                test_tensor = paddle.to_tensor([1.0])
                logger.info(f"GPU test successful on device: {paddle.device.get_device()}")
                self._gpu_available = True
                return True
                
            except Exception as e:
                logger.error(f"GPU initialization failed: {e}")
                self._gpu_available = False
                return False
                
        except ImportError:
            logger.error("PaddlePaddle not installed")
            self._gpu_available = False
            return False
        except Exception as e:
            logger.error(f"GPU detection failed: {e}")
            self._gpu_available = False
            return False
    
    def get_gpu_info(self) -> dict:
        """
        Get detailed GPU information.
        
        Returns:
            dict: GPU information including count, CUDA version, and availability
        """
        self.detect_gpu_availability()
        
        return {
            "gpu_available": self._gpu_available,
            "gpu_count": self._gpu_count,
            "cuda_version": self._cuda_version,
            "device": self._get_current_device()
        }
    
    def _get_current_device(self) -> str:
        """Get current PaddlePaddle device."""
        try:
            import paddle
            return paddle.device.get_device()
        except:
            return "unknown"
    
    def configure_gpu_settings(self, config: AppConfig) -> AppConfig:
        """
        Configure GPU settings based on detection results.
        
        Args:
            config: Application configuration
            
        Returns:
            AppConfig: Updated configuration with GPU settings
        """
        gpu_available = self.detect_gpu_availability()
        
        if config.use_gpu and not gpu_available:
            logger.warning("GPU requested but not available. Falling back to CPU.")
            config.use_gpu = False
        elif not config.use_gpu:
            logger.info("GPU disabled by configuration. Using CPU.")
        else:
            logger.info("GPU enabled and available.")
            
            # Set CUDA visible devices if specified
            if config.cuda_visible_devices:
                os.environ["CUDA_VISIBLE_DEVICES"] = config.cuda_visible_devices
                logger.info(f"CUDA_VISIBLE_DEVICES set to: {config.cuda_visible_devices}")
        
        return config


def load_config() -> AppConfig:
    """
    Load and validate application configuration.
    
    Performs GPU detection and applies fallback logic automatically.
    
    Returns:
        AppConfig: Validated configuration instance
    """
    try:
        # Load base configuration
        config = AppConfig()
        
        # Detect and configure GPU settings
        gpu_detector = GPUDetector()
        config = gpu_detector.configure_gpu_settings(config)
        
        # Log configuration summary
        logger.info("Configuration loaded successfully")
        logger.info(f"Environment: {config.app_env}")
        logger.info(f"GPU enabled: {config.use_gpu}")
        logger.info(f"VLM provider: {config.vlm_provider}")
        logger.info(f"Temp directory: {config.temp_dir}")
        
        # Log GPU information
        gpu_info = gpu_detector.get_gpu_info()
        logger.info(f"GPU info: {gpu_info}")
        
        return config
        
    except Exception as e:
        logger.error(f"Configuration loading failed: {e}")
        raise


def get_config() -> AppConfig:
    """
    Get singleton configuration instance.
    
    Returns:
        AppConfig: Application configuration
    """
    if not hasattr(get_config, "_config"):
        get_config._config = load_config()
    return get_config._config


# Global configuration instance
config = get_config()