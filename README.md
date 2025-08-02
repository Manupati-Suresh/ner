# Named Entity Recognition (NER) Project

A Named Entity Recognition application using BERT models with both training capabilities and a Streamlit web interface for interactive predictions.

## Features

- **Pretrained Model Demo**: Interactive Streamlit app using a pretrained BERT model
- **Custom Training**: Train your own NER model on the WNUT-17 dataset
- **Web Interface**: User-friendly interface for testing NER predictions
- **Entity Highlighting**: Color-coded entity visualization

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

### Entity Types
The pretrained model recognizes:
- **PERSON** (blue): Names of people
- **ORGANIZATION** (green): Companies, institutions
- **LOCATION** (red): Places, countries, cities
- **MISCELLANEOUS** (orange): Other named entities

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