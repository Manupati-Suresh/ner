# 🤖 AI Entity Extractor

A sophisticated Named Entity Recognition (NER) application with multiple AI models, beautiful UI, and advanced features for extracting people, organizations, locations, and other entities from text.

## ✨ Features

### 🎯 Multiple AI Models
- **Rule-based NER**: Lightning-fast pattern matching (offline)
- **SpaCy NER**: Balanced speed and accuracy 
- **BERT NER**: State-of-the-art transformer model (best quality)

### 🎨 Beautiful Interface
- Modern gradient design with custom CSS
- Responsive layout that works on all devices
- Interactive sidebar with real-time controls
- Color-coded entity highlighting

### 📊 Advanced Analytics
- Real-time processing metrics
- Confidence score analysis
- Session statistics and history
- Entity type distribution

### 💾 Export Capabilities
- JSON format for developers
- CSV format for data analysis
- TXT format for reports
- One-click download buttons

### 🛡️ Robust Architecture
- Multiple model fallbacks for reliability
- SSL error handling
- Graceful degradation when models fail
- Comprehensive error handling

## Quick Start

### 🚀 Live Demo
**[Try the live app on Streamlit Cloud!](https://your-app-url.streamlit.app)**

### 💻 Local Development

1. **Clone the Repository**
```bash
git clone <your-repo-url>
cd ner_wnut17_project
```

2. **Install Dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the Streamlit App**
```bash
streamlit run streamlit_app.py
```

### ☁️ Deploy to Streamlit Cloud

1. Fork this repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account
4. Select this repository
5. Set main file path: `streamlit_app.py`
6. Click "Deploy!"

## Usage

### Interactive Demo
The Streamlit app provides an immediate way to test NER predictions:
- Enter any text in the input area
- Click "Predict Entities" to see results
- Try the provided example sentences
- View entities with confidence scores and color coding

### 🏷️ Entity Types
The AI models recognize:
- **👤 PERSON** (blue): Names of people, celebrities, historical figures
- **🏢 ORGANIZATION** (green): Companies, institutions, government bodies
- **📍 LOCATION** (orange): Places, countries, cities, landmarks
- **🏷️ MISCELLANEOUS** (pink): Other named entities, events, products

### 🎛️ Interactive Controls
- **Model Selection**: Choose between speed and accuracy
- **Confidence Scores**: Toggle confidence display
- **Entity Highlighting**: Visual text highlighting
- **Case Sensitivity**: Control pattern matching
- **Real-time Stats**: Session analytics

### 📈 Performance Metrics
- **Processing Time**: Real-time analysis speed
- **Confidence Scores**: AI model certainty
- **Entity Count**: Total entities found
- **Type Distribution**: Entity category breakdown

### Custom Training (Optional)
To train your own model on WNUT-17 dataset:
```bash
python train_ner_model.py
```

Note: Training takes significant time. The pretrained model provides excellent results for most use cases.

## Files

- `streamlit_app.py`: Interactive web application
- `train_ner_model.py`: Custom model training script
- `requirements.txt`: Python dependencies
- `README.md`: Project documentation

## Model Details

**Pretrained Model**: `dbmdz/bert-large-cased-finetuned-conll03-english`
- Fine-tuned BERT-large model
- Trained on CoNLL-03 NER dataset
- High accuracy on standard entity types

## Examples

Try these sample sentences:
- "Apple Inc. was founded by Steve Jobs in Cupertino, California."
- "Barack Obama was the 44th President of the United States."
- "Google's headquarters are located in Mountain View, California."

## Requirements

- Python 3.7+
- PyTorch
- Transformers
- Streamlit
- Datasets
- seqeval

## License

MIT License