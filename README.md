SimpleRNN for IMDb Sentiment Analysis
📌 Project Overview
This project demonstrates how to build and train a Simple Recurrent Neural Network (SimpleRNN) using TensorFlow and Keras to perform sentiment analysis on the IMDb movie review dataset. The goal is to classify movie reviews as either positive or negative.

📊 Dataset
The project uses the IMDb movie review dataset, which comes pre-loaded with TensorFlow Keras. It consists of 25,000 training samples and 25,000 testing samples. Each sample is a sequence of integers representing words in a movie review, where words are indexed by their overall frequency in the dataset. Only the top vocab_size (10,000) most frequent words are considered.

Reviews are preprocessed by padding them to a fixed max_length of 200 words to ensure uniform input size for the RNN model.

⚙️ Methodology
1. Data Loading and Preprocessing
The IMDb dataset is loaded using imdb.load_data() with a specified vocab_size.
Review sequences (x_train, x_test) are padded to a max_length of 200 using pad_sequences().
2. Model Architecture
A Sequential Keras model is constructed with the following layers:

Embedding Layer: Converts word indices into dense vectors of fixed size (32 dimensions in this case). Input vocab_size and input_length are specified.
SimpleRNN Layer: A recurrent layer with 32 units. In the improved version, dropout=0.2 and recurrent_dropout=0.2 are added to mitigate overfitting.
Dense Layer: A final fully connected layer with a single unit and sigmoid activation for binary classification (positive/negative sentiment).
3. Model Compilation and Training
Compilation: The model is compiled with the adam optimizer, binary_crossentropy loss function (suitable for binary classification), and accuracy as a metric.
Training: The model is trained using model.fit() on the training data (x_train, y_train).
Initial Training: Trained for 5 epochs with a batch_size of 64 and a validation_split of 0.2.
Improved Training: Trained for 10 epochs (or until early stopping) with dropout and recurrent_dropout added to the SimpleRNN layer. EarlyStopping callback is used to monitor val_loss with a patience of 2, stopping training if validation loss does not improve for 2 consecutive epochs.
4. Evaluation and Visualization
The training history (accuracy and validation accuracy) is plotted using matplotlib to visualize model performance over epochs.
📈 Results
Initial Model Performance
Epoch 1/5: Accuracy: ~0.71, Validation Accuracy: ~0.81
Epoch 3/5: Accuracy: ~0.91, Validation Accuracy: ~0.85
Epoch 5/5: Accuracy: ~0.96, Validation Accuracy: ~0.83 (showing signs of overfitting as validation accuracy started to decrease while training accuracy increased significantly).
Improved Model Performance (with Dropout and Early Stopping)
The improved model with dropout layers and early stopping shows a more stable training process.
Epoch 1/10: Accuracy: ~0.51, Validation Accuracy: ~0.56
Epoch 8/10: Accuracy: ~0.75, Validation Accuracy: ~0.69
Epoch 10/10: Accuracy: ~0.80, Validation Accuracy: ~0.72
The EarlyStopping callback helps prevent overfitting by monitoring val_loss and stopping training when improvement ceases. This leads to a more generalized model, albeit with potentially lower peak training accuracy compared to the overfitted model.
🛠️ Technologies Used
Python
numpy (for numerical operations)
pandas (though not explicitly used for DataFrame operations in the sentiment analysis core, often used in data science projects)
tensorflow (for building and training the neural network)
keras (high-level API for TensorFlow)
matplotlib (for plotting training history)
▶️ How to Run the Notebook
Clone the repository:

git clone <repo-link> # Replace with the actual repository link
cd <repo-name>
Install dependencies:

pip install -r requirements.txt
Open and run: Open the .ipynb file in Google Colab or Jupyter Notebook and run all cells.

📂 Project Structure
This project consists of a single Jupyter notebook (.ipynb file) containing all the code for data loading, preprocessing, model definition, training, and evaluation.

🤝 Contributing
Contributions are welcome! Please feel free to open issues or submit pull requests.

📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
