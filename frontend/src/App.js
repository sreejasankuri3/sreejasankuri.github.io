import React, { useState, useRef, useEffect } from 'react';
import './App.css';

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL || 'http://localhost:8001';

function App() {
  const [prediction, setPrediction] = useState(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const [activeTab, setActiveTab] = useState('draw');
  const [history, setHistory] = useState([]);
  const [mnistSamples, setMnistSamples] = useState([]);
  const [trainingStatus, setTrainingStatus] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const canvasRef = useRef(null);

  // Canvas drawing functions
  const startDrawing = (e) => {
    setIsDrawing(true);
    draw(e);
  };

  const stopDrawing = () => {
    setIsDrawing(false);
  };

  const draw = (e) => {
    if (!isDrawing) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;

    const x = (e.clientX - rect.left) * scaleX;
    const y = (e.clientY - rect.top) * scaleY;

    ctx.lineWidth = 12;
    ctx.lineCap = 'round';
    ctx.strokeStyle = 'white';

    ctx.lineTo(x, y);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x, y);
  };

  const clearCanvas = () => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = 'black';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    setPrediction(null);
  };

  const predictFromCanvas = async () => {
    const canvas = canvasRef.current;
    const imageData = canvas.toDataURL('image/png');
    
    try {
      const response = await fetch(`${BACKEND_URL}/api/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          image_data: imageData
        })
      });

      if (response.ok) {
        const result = await response.json();
        setPrediction(result);
        fetchHistory(); // Refresh history
      } else {
        console.error('Prediction failed');
      }
    } catch (error) {
      console.error('Error:', error);
    }
  };

  const handleImageUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = async (event) => {
      try {
        const response = await fetch(`${BACKEND_URL}/api/predict`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            image_data: event.target.result
          })
        });

        if (response.ok) {
          const result = await response.json();
          setPrediction(result);
          fetchHistory();
        }
      } catch (error) {
        console.error('Error:', error);
      }
    };
    reader.readAsDataURL(file);
  };

  const fetchHistory = async () => {
    try {
      const response = await fetch(`${BACKEND_URL}/api/predictions`);
      if (response.ok) {
        const data = await response.json();
        setHistory(data);
      }
    } catch (error) {
      console.error('Error fetching history:', error);
    }
  };

  const fetchMnistSamples = async () => {
    try {
      const response = await fetch(`${BACKEND_URL}/api/mnist-samples?count=20`);
      if (response.ok) {
        const data = await response.json();
        setMnistSamples(data);
      }
    } catch (error) {
      console.error('Error fetching MNIST samples:', error);
    }
  };

  const trainModel = async () => {
    setTrainingStatus({ status: 'training', message: 'Training in progress...' });
    
    try {
      const response = await fetch(`${BACKEND_URL}/api/train`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          epochs: 5,
          batch_size: 128
        })
      });

      if (response.ok) {
        const result = await response.json();
        setTrainingStatus(result);
        if (result.status === 'completed') {
          fetchModelInfo();
        }
      }
    } catch (error) {
      console.error('Training error:', error);
      setTrainingStatus({ status: 'failed', message: 'Training failed' });
    }
  };

  const fetchModelInfo = async () => {
    try {
      const response = await fetch(`${BACKEND_URL}/api/model-info`);
      if (response.ok) {
        const data = await response.json();
        setModelInfo(data);
      }
    } catch (error) {
      console.error('Error fetching model info:', error);
    }
  };

  const predictFromSample = async (sampleImageData) => {
    try {
      const response = await fetch(`${BACKEND_URL}/api/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          image_data: sampleImageData
        })
      });

      if (response.ok) {
        const result = await response.json();
        setPrediction(result);
        fetchHistory();
      }
    } catch (error) {
      console.error('Error:', error);
    }
  };

  // Initialize canvas and fetch data
  useEffect(() => {
    clearCanvas();
    fetchHistory();
    fetchMnistSamples();
    fetchModelInfo();
  }, []);

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100">
      <div className="container mx-auto px-4 py-8">
        {/* Header */}
        <div className="text-center mb-8">
          <h1 className="text-4xl font-bold text-gray-800 mb-2">
            🤖 Handwritten Digit Recognition
          </h1>
          <p className="text-gray-600">
            Draw a digit or upload an image to see AI predictions in real-time
          </p>
        </div>

        {/* Main Content */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
          {/* Left Panel - Input Methods */}
          <div className="lg:col-span-2">
            <div className="bg-white rounded-xl shadow-lg p-6">
              {/* Tab Navigation */}
              <div className="flex space-x-4 mb-6 border-b">
                {[
                  { id: 'draw', label: '✏️ Draw', icon: '✏️' },
                  { id: 'upload', label: '📁 Upload', icon: '📁' },
                  { id: 'samples', label: '🔢 MNIST Samples', icon: '🔢' },
                  { id: 'train', label: '🏋️ Train Model', icon: '🏋️' }
                ].map(tab => (
                  <button
                    key={tab.id}
                    className={`px-4 py-2 font-medium rounded-t-lg transition-colors ${
                      activeTab === tab.id
                        ? 'bg-blue-500 text-white'
                        : 'text-gray-600 hover:text-blue-500'
                    }`}
                    onClick={() => setActiveTab(tab.id)}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              {/* Tab Contents */}
              {activeTab === 'draw' && (
                <div className="text-center">
                  <div className="mb-4">
                    <canvas
                      ref={canvasRef}
                      width={280}
                      height={280}
                      className="border-2 border-gray-300 rounded-lg mx-auto cursor-crosshair bg-black"
                      onMouseDown={startDrawing}
                      onMouseUp={stopDrawing}
                      onMouseMove={draw}
                      onMouseLeave={stopDrawing}
                    />
                  </div>
                  <div className="flex justify-center space-x-4">
                    <button
                      onClick={clearCanvas}
                      className="bg-red-500 hover:bg-red-600 text-white px-4 py-2 rounded-lg transition-colors"
                    >
                      Clear
                    </button>
                    <button
                      onClick={predictFromCanvas}
                      className="bg-blue-500 hover:bg-blue-600 text-white px-4 py-2 rounded-lg transition-colors"
                    >
                      Predict
                    </button>
                  </div>
                  <p className="text-sm text-gray-500 mt-2">
                    Draw a digit (0-9) in the black area above
                  </p>
                </div>
              )}

              {activeTab === 'upload' && (
                <div className="text-center">
                  <div className="border-2 border-dashed border-gray-300 rounded-lg p-8 mb-4">
                    <input
                      type="file"
                      accept="image/*"
                      onChange={handleImageUpload}
                      className="hidden"
                      id="image-upload"
                    />
                    <label
                      htmlFor="image-upload"
                      className="cursor-pointer text-blue-500 hover:text-blue-600"
                    >
                      <div className="text-4xl mb-2">📁</div>
                      <div className="text-lg font-medium">Click to upload an image</div>
                      <div className="text-sm text-gray-500">PNG, JPG up to 10MB</div>
                    </label>
                  </div>
                </div>
              )}

              {activeTab === 'samples' && (
                <div>
                  <h3 className="text-lg font-semibold mb-4">MNIST Dataset Samples</h3>
                  <div className="grid grid-cols-5 sm:grid-cols-8 md:grid-cols-10 gap-2">
                    {mnistSamples.map((sample, index) => (
                      <div
                        key={index}
                        className="border rounded-lg p-2 hover:bg-gray-50 cursor-pointer transition-colors"
                        onClick={() => predictFromSample(sample.image_data)}
                      >
                        <img
                          src={sample.image_data}
                          alt={`Digit ${sample.label}`}
                          className="w-full h-auto"
                        />
                        <div className="text-center text-sm font-medium text-gray-600 mt-1">
                          {sample.label}
                        </div>
                      </div>
                    ))}
                  </div>
                  <p className="text-sm text-gray-500 mt-4">
                    Click on any sample to see how the model predicts it
                  </p>
                </div>
              )}

              {activeTab === 'train' && (
                <div>
                  <h3 className="text-lg font-semibold mb-4">Train New Model</h3>
                  <div className="bg-yellow-50 border border-yellow-200 rounded-lg p-4 mb-4">
                    <div className="flex items-center">
                      <div className="text-yellow-600 mr-2">⚠️</div>
                      <div>
                        <div className="font-medium text-yellow-800">Training Notice</div>
                        <div className="text-sm text-yellow-700">
                          Training will create a new CNN model from scratch. This may take a few minutes.
                        </div>
                      </div>
                    </div>
                  </div>
                  
                  {modelInfo && (
                    <div className="bg-blue-50 border border-blue-200 rounded-lg p-4 mb-4">
                      <h4 className="font-medium text-blue-800 mb-2">Current Model Info</h4>
                      <div className="text-sm text-blue-700">
                        <div>Status: {modelInfo.status}</div>
                        <div>Total Parameters: {modelInfo.total_params?.toLocaleString()}</div>
                        <div>Input Shape: {JSON.stringify(modelInfo.input_shape)}</div>
                      </div>
                    </div>
                  )}

                  {trainingStatus && (
                    <div className={`border rounded-lg p-4 mb-4 ${
                      trainingStatus.status === 'completed' ? 'bg-green-50 border-green-200' :
                      trainingStatus.status === 'failed' ? 'bg-red-50 border-red-200' :
                      'bg-blue-50 border-blue-200'
                    }`}>
                      <div className="font-medium">Training Status: {trainingStatus.status}</div>
                      <div className="text-sm mt-1">{trainingStatus.message}</div>
                      {trainingStatus.final_accuracy && (
                        <div className="text-sm mt-1">
                          Final Accuracy: {(trainingStatus.final_accuracy * 100).toFixed(2)}%
                        </div>
                      )}
                    </div>
                  )}

                  <button
                    onClick={trainModel}
                    disabled={trainingStatus?.status === 'training'}
                    className={`w-full py-3 px-4 rounded-lg font-medium transition-colors ${
                      trainingStatus?.status === 'training'
                        ? 'bg-gray-300 text-gray-500 cursor-not-allowed'
                        : 'bg-green-500 hover:bg-green-600 text-white'
                    }`}
                  >
                    {trainingStatus?.status === 'training' ? 'Training...' : 'Start Training'}
                  </button>
                </div>
              )}
            </div>
          </div>

          {/* Right Panel - Results */}
          <div className="space-y-6">
            {/* Prediction Results */}
            {prediction && (
              <div className="bg-white rounded-xl shadow-lg p-6">
                <h3 className="text-xl font-semibold mb-4 text-center">🎯 Prediction</h3>
                <div className="text-center">
                  <div className="text-6xl font-bold text-blue-600 mb-2">
                    {prediction.predicted_digit}
                  </div>
                  <div className="text-lg text-gray-600 mb-4">
                    Confidence: {(prediction.confidence * 100).toFixed(1)}%
                  </div>
                </div>
                
                <div className="mt-6">
                  <h4 className="font-medium text-gray-700 mb-3">All Probabilities</h4>
                  <div className="space-y-2">
                    {Object.entries(prediction.all_probabilities).map(([digit, prob]) => (
                      <div key={digit} className="flex items-center">
                        <div className="w-6 text-center font-mono">{digit}:</div>
                        <div className="flex-1 mx-2 bg-gray-200 rounded-full h-2">
                          <div
                            className="bg-blue-500 h-2 rounded-full transition-all duration-500"
                            style={{ width: `${prob * 100}%` }}
                          />
                        </div>
                        <div className="w-12 text-xs text-gray-600 text-right">
                          {(prob * 100).toFixed(1)}%
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {/* Prediction History */}
            <div className="bg-white rounded-xl shadow-lg p-6">
              <h3 className="text-xl font-semibold mb-4">📊 Recent Predictions</h3>
              <div className="space-y-3 max-h-60 overflow-y-auto">
                {history.slice(0, 10).map((item, index) => (
                  <div key={index} className="flex items-center justify-between p-3 bg-gray-50 rounded-lg">
                    <div className="flex items-center space-x-3">
                      <div className="text-2xl font-bold text-blue-600">
                        {item.predicted_digit}
                      </div>
                      <div className="text-sm text-gray-600">
                        {(item.confidence * 100).toFixed(1)}% confidence
                      </div>
                    </div>
                    <div className="text-xs text-gray-400">
                      {new Date(item.timestamp).toLocaleTimeString()}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;