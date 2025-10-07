from fastapi import FastAPI, APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Dict, Optional
import uuid
from datetime import datetime, timezone
import base64
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import io
from PIL import Image, ImageOps
import json

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Global variables for ML model
model = None

def get_model():
    """Load model on-demand to save memory"""
    global model
    if model is None:
        model_path = ROOT_DIR / 'pretrained_model.h5'
        
        if model_path.exists():
            try:
                model = keras.models.load_model(model_path)
                logging.info("Pre-trained model loaded successfully")
            except Exception as e:
                logging.error(f"Failed to load pre-trained model: {e}")
                # Create a simple model if loading fails
                model = create_simple_model()
        else:
            # Create a simple model for demonstration
            model = create_simple_model()
    
    return model

def create_simple_model():
    """Create a simple CNN model with fewer parameters"""
    model = keras.Sequential([
        layers.Flatten(input_shape=(28, 28, 1)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(10, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Set some reasonable weights for demonstration
    # In a real scenario, this would be trained
    logging.info("Simple model created")
    return model

def load_mnist_samples():
    """Load a small subset of MNIST data for samples only"""
    try:
        (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
        
        # Only load first 50 samples to save memory
        sample_images = x_test[:50].astype('float32') / 255.0
        sample_labels = y_test[:50]
        
        return sample_images, sample_labels
    except Exception as e:
        logging.error(f"Failed to load MNIST samples: {e}")
        return None, None

def create_cnn_model():
    """Create and compile CNN model"""
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def load_pretrained_model():
    """Load or create pre-trained model"""
    global model
    model_path = ROOT_DIR / 'pretrained_model.h5'
    
    try:
        if model_path.exists():
            model = keras.models.load_model(model_path)
            logging.info("Pre-trained model loaded successfully")
        else:
            # Create and train a quick model
            logging.info("Training new model...")
            model = create_cnn_model()
            
            if mnist_data is not None:
                # Quick training with subset of data for speed
                subset_size = 10000
                history = model.fit(
                    mnist_data['x_train'][:subset_size],
                    mnist_data['y_train'][:subset_size],
                    epochs=3,
                    batch_size=128,
                    validation_split=0.1,
                    verbose=1
                )
                
                # Save the model
                model.save(model_path)
                logging.info("Model trained and saved successfully")
            else:
                logging.error("MNIST data not available for training")
                return False
                
    except Exception as e:
        logging.error(f"Failed to load/train model: {e}")
        return False
    
    return True

def preprocess_image(image_data):
    """Preprocess image for prediction"""
    try:
        # Decode base64 image
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to grayscale and resize to 28x28
        image = image.convert('L')
        image = ImageOps.invert(image)  # Invert colors (white background to black)
        image = image.resize((28, 28), Image.Resampling.LANCZOS)
        
        # Convert to numpy array and normalize
        img_array = np.array(image, dtype=np.float32) / 255.0
        img_array = img_array.reshape(1, 28, 28, 1)
        
        return img_array
    except Exception as e:
        logging.error(f"Error preprocessing image: {e}")
        return None

# Define Models
class PredictionRequest(BaseModel):
    image_data: str  # base64 encoded image

class PredictionResponse(BaseModel):
    predicted_digit: int
    confidence: float
    all_probabilities: Dict[str, float]
    prediction_id: str

class PredictionHistory(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    predicted_digit: int
    confidence: float
    all_probabilities: Dict[str, float]
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    image_data: str

class TrainingRequest(BaseModel):
    epochs: Optional[int] = 5
    batch_size: Optional[int] = 128

class TrainingResponse(BaseModel):
    status: str
    message: str
    training_id: str
    epochs_completed: Optional[int] = None
    final_accuracy: Optional[float] = None

class MNISTSample(BaseModel):
    image_data: str  # base64 encoded
    label: int
    index: int

# Initialize ML components on startup
@app.on_event("startup")
async def startup_event():
    """Initialize ML components"""
    logging.info("Starting ML initialization...")
    
    if load_mnist_data():
        if load_pretrained_model():
            logging.info("ML components initialized successfully")
        else:
            logging.error("Failed to initialize model")
    else:
        logging.error("Failed to initialize MNIST data")

# Routes
@api_router.get("/")
async def root():
    return {"message": "Handwritten Digit Recognition API"}

@api_router.get("/health")
async def health_check():
    """Check if ML components are ready"""
    return {
        "status": "healthy" if model is not None and mnist_data is not None else "unhealthy",
        "model_loaded": model is not None,
        "mnist_loaded": mnist_data is not None
    }

@api_router.post("/predict", response_model=PredictionResponse)
async def predict_digit(request: PredictionRequest):
    """Predict digit from image"""
    global model
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Preprocess image
    processed_image = preprocess_image(request.image_data)
    if processed_image is None:
        raise HTTPException(status_code=400, detail="Failed to process image")
    
    try:
        # Make prediction
        predictions = model.predict(processed_image, verbose=0)
        probabilities = predictions[0]
        
        predicted_digit = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_digit])
        
        # Create probability dictionary
        all_probabilities = {str(i): float(prob) for i, prob in enumerate(probabilities)}
        
        prediction_id = str(uuid.uuid4())
        
        # Save to database
        prediction_doc = {
            "id": prediction_id,
            "predicted_digit": predicted_digit,
            "confidence": confidence,
            "all_probabilities": all_probabilities,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "image_data": request.image_data
        }
        
        await db.predictions.insert_one(prediction_doc)
        
        return PredictionResponse(
            predicted_digit=predicted_digit,
            confidence=confidence,
            all_probabilities=all_probabilities,
            prediction_id=prediction_id
        )
        
    except Exception as e:
        logging.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@api_router.get("/predictions", response_model=List[PredictionHistory])
async def get_prediction_history():
    """Get prediction history"""
    try:
        predictions = await db.predictions.find({}, {"_id": 0}).sort("timestamp", -1).limit(50).to_list(length=None)
        
        # Convert ISO string timestamps back to datetime objects
        for pred in predictions:
            if isinstance(pred['timestamp'], str):
                pred['timestamp'] = datetime.fromisoformat(pred['timestamp'])
        
        return predictions
    except Exception as e:
        logging.error(f"Error fetching predictions: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch predictions")

@api_router.get("/mnist-samples", response_model=List[MNISTSample])
async def get_mnist_samples(count: int = 20, start: int = 0):
    """Get MNIST sample images"""
    global mnist_data
    
    if mnist_data is None:
        raise HTTPException(status_code=503, detail="MNIST data not loaded")
    
    try:
        end_idx = min(start + count, len(mnist_data['sample_images']))
        samples = []
        
        for i in range(start, end_idx):
            # Convert image to base64
            img_array = mnist_data['sample_images'][i]
            img_array = (img_array * 255).astype(np.uint8).squeeze()
            img = Image.fromarray(img_array, mode='L')
            
            buffer = io.BytesIO()
            img.save(buffer, format='PNG')
            img_base64 = base64.b64encode(buffer.getvalue()).decode()
            
            samples.append(MNISTSample(
                image_data=f"data:image/png;base64,{img_base64}",
                label=int(mnist_data['sample_labels'][i]),
                index=i
            ))
        
        return samples
    except Exception as e:
        logging.error(f"Error fetching MNIST samples: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch MNIST samples")

@api_router.post("/train", response_model=TrainingResponse)
async def train_model(request: TrainingRequest):
    """Train or retrain the model"""
    global model, mnist_data
    
    if mnist_data is None:
        raise HTTPException(status_code=503, detail="MNIST data not loaded")
    
    training_id = str(uuid.uuid4())
    
    try:
        logging.info(f"Starting training session {training_id}")
        
        # Create new model
        model = create_cnn_model()
        
        # Train model
        history = model.fit(
            mnist_data['x_train'],
            mnist_data['y_train'],
            epochs=request.epochs,
            batch_size=request.batch_size,
            validation_data=(mnist_data['x_test'], mnist_data['y_test']),
            verbose=1
        )
        
        # Evaluate model
        test_loss, test_accuracy = model.evaluate(mnist_data['x_test'], mnist_data['y_test'], verbose=0)
        
        # Save trained model
        model_path = ROOT_DIR / 'pretrained_model.h5'
        model.save(model_path)
        
        logging.info(f"Training completed. Test accuracy: {test_accuracy:.4f}")
        
        return TrainingResponse(
            status="completed",
            message=f"Model trained successfully with {test_accuracy:.4f} accuracy",
            training_id=training_id,
            epochs_completed=request.epochs,
            final_accuracy=test_accuracy
        )
        
    except Exception as e:
        logging.error(f"Training error: {e}")
        return TrainingResponse(
            status="failed",
            message=f"Training failed: {str(e)}",
            training_id=training_id
        )

@api_router.get("/model-info")
async def get_model_info():
    """Get model information"""
    global model
    
    if model is None:
        return {"status": "no_model", "message": "No model loaded"}
    
    try:
        # Get model summary as string
        summary_lines = []
        model.summary(print_fn=lambda x: summary_lines.append(x))
        
        return {
            "status": "loaded",
            "total_params": model.count_params(),
            "input_shape": model.input_shape,
            "output_shape": model.output_shape,
            "summary": "\n".join(summary_lines)
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()