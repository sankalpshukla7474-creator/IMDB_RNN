# 🎬 IMDb Sentiment Analysis using SimpleRNN

## 📌 Project Overview

This project demonstrates how to build and train a **Simple Recurrent Neural Network (SimpleRNN)** using **TensorFlow and Keras** to perform sentiment analysis on movie reviews from the IMDb dataset.

The goal of the model is to classify movie reviews as either:

- 👍 **Positive**
- 👎 **Negative**

Recurrent Neural Networks are particularly effective for **Natural Language Processing (NLP)** tasks because they process sequential data and capture contextual relationships between words.

---

# 📊 Dataset

The project uses the **IMDb Movie Review Dataset**, which is available directly in **TensorFlow Keras**.

## Dataset Details

| Property | Value |
|--------|--------|
| Training Samples | 25,000 |
| Testing Samples | 25,000 |
| Vocabulary Size | 10,000 most frequent words |
| Input Type | Integer encoded sequences |

Each review is represented as a **sequence of integers**, where each integer corresponds to a word index in the dataset vocabulary.

### Preprocessing

Reviews are standardized using padding to ensure all sequences have the same length.

```python
⚙️ Methodology
1️⃣ Data Loading and Preprocessing

The dataset is loaded using TensorFlow's built-in IMDb loader.

Key preprocessing steps
Load dataset using:
imdb.load_data()
Limit vocabulary to the 10,000 most frequent words
Pad sequences to fixed length using:
pad_sequences()

This ensures the input sequences have consistent dimensions for the RNN model.

🧠 Model Architecture

A Sequential Neural Network is created using Keras.

Model Layers
1️⃣ Embedding Layer

Transforms word indices into dense vector representations.

Vocabulary Size: 10,000
Embedding Dimension: 32

This layer converts discrete word indices into continuous word embeddings.

2️⃣ SimpleRNN Layer

Processes the sequential data and captures dependencies between words.

Parameters used:

32 RNN units
dropout = 0.2
recurrent_dropout = 0.2

These dropout techniques help reduce overfitting.

3️⃣ Dense Output Layer

A fully connected output layer used for classification.

Units: 1
Activation: Sigmoid

The sigmoid function outputs a probability between 0 and 1, representing the likelihood of positive sentiment.

🧠 Model Training
Compilation

The model is compiled using:

Optimizer: Adam
Loss Function: Binary Crossentropy
Metric: Accuracy
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
Training Configuration
Initial Model
Epochs: 5
Batch Size: 64
Validation Split: 0.2
Improved Model

Enhancements added:

Dropout
Recurrent Dropout
EarlyStopping

Early stopping monitors validation loss and stops training when improvement stops.

patience = 2

This prevents the model from overfitting.

📈 Results
Initial Model Performance
Epoch	Training Accuracy	Validation Accuracy
1	~0.71	~0.81
3	~0.91	~0.85
5	~0.96	~0.83

⚠️ Observation

Training accuracy increased significantly while validation accuracy slightly dropped, indicating overfitting.

Improved Model Performance

After applying dropout and early stopping, the model became more stable.

Epoch	Training Accuracy	Validation Accuracy
1	~0.51	~0.56
8	~0.75	~0.69
10	~0.80	~0.72
Key Improvements
Reduced overfitting
Better generalization to unseen data
📊 Model Training Visualization

Training and validation performance are visualized using Matplotlib.

Plots include:

Training Accuracy vs Epochs
Validation Accuracy vs Epochs

These graphs help evaluate model learning behavior.

🛠️ Technologies Used
Technology	Purpose
Python	Programming language
NumPy	Numerical operations
TensorFlow	Deep learning framework
Keras	High-level API for neural networks
Matplotlib	Data visualization
Pandas	Data manipulation (optional support)
▶️ How to Run the Project
1️⃣ Clone the Repository
git clone https://github.com/yourusername/imdb-sentiment-rnn.git
cd imdb-sentiment-rnn
2️⃣ Install Dependencies
pip install -r requirements.txt
3️⃣ Run the Notebook

Open the notebook in:

Google Colab
Jupyter Notebook
JupyterLab

Then run all cells sequentially.

📂 Project Structure
imdb-sentiment-rnn
│
├── imdb_sentiment_rnn.ipynb
├── requirements.txt
└── README.md
🤝 Contributing

Contributions are welcome!

If you would like to improve this project:

Fork the repository
Create a new branch
Make your changes
Submit a pull request
📄 License

This project is licensed under the MIT License.

See the LICENSE file for more details.

👨‍💻 Author

Sankalp Shukla
