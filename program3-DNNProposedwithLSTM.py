# import pandas as pd
# import numpy as np
# import tensorflow as tf
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Flatten, Dense, Dropout, BatchNormalization
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import accuracy_score, confusion_matrix
# import matplotlib.pyplot as plt
# import seaborn as sns

# # Step 1: Load the dataset
# # dataset = pd.read_csv('LiverDatasetForSVMKNN.csv')  # Replace with your dataset path
# dataset = pd.read_csv('LiverDataset_Expanded.csv')

# # Step 2: Preprocessing
# # Drop 'sno' and 'id' columns since they are not useful for classification
# dataset = dataset.drop(columns=['sno', 'id'])

# # Features (X) and target (y)
# X = dataset.drop(columns=['classfactor'])
# y = dataset['classfactor']

# # Standardizing the features (you can experiment with other scalers)
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)

# # Reshape X to be 3D for CNN input: [samples, time_steps, features]
# X_reshaped = X_scaled.reshape((X_scaled.shape[0], X_scaled.shape[1], 1))  # (samples, time_steps=features, 1)

# # Step 3: Split the dataset into training and test sets
# X_train, X_test, y_train, y_test = train_test_split(X_reshaped, y, test_size=0.2, random_state=42)
# X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
# X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# # Step 4: Construct the CNN-LSTM model
# def cnn_lstm_model(input_shape):
#     model = Sequential()
    
#     # CNN layers
#     model.add(Conv1D(32, 2, activation='relu', input_shape=input_shape))
#     model.add(MaxPooling1D(pool_size=2))
#     model.add(Dropout(0.25))
    
#     model.add(Conv1D(64, 2, activation='relu'))
#     model.add(MaxPooling1D(pool_size=2))
#     model.add(Dropout(0.25))

#     # LSTM layer
#     model.add(LSTM(100, return_sequences=False))
#     model.add(Dropout(0.5))

#     # Fully connected layers
#     model.add(Dense(1, activation='sigmoid'))  # Binary classification (0 or 1)
    
#     # Compile the model
#     model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
#     return model

# # Define the model
# model = cnn_lstm_model((X_train.shape[1], 1))

# # Step 5: Train the model
# history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test), verbose=1)

# # Step 6: Evaluate the model
# y_pred = (model.predict(X_test) > 0.5).astype(int)  # Binary prediction (0 or 1)

# # Step 7: Calculate accuracy and confusion matrix
# accuracy = accuracy_score(y_test, y_pred)
# print(f"Accuracy Score: {accuracy:.4f}")

# # Confusion Matrix
# cm = confusion_matrix(y_test, y_pred)

# # Plot confusion matrix
# plt.figure(figsize=(6, 6))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Trojan Free', 'Trojan Infected'], yticklabels=['Trojan Free', 'Trojan Infected'])
# plt.title('Confusion Matrix')
# plt.xlabel('Predicted Label')
# plt.ylabel('True Label')
# plt.show()










import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from keras.models import Sequential
from keras.layers import Dense, LSTM, Dropout

# Load the dataset
file_path = 'E:/PythonLiverDisease/LiverDataset_Expanded.csv'
df = pd.read_csv(file_path)

# Handle missing values if any
df = df.dropna()

# Split features and target
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Reshape input for LSTM
X_train_reshaped = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test_reshaped = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# Build the DNN + LSTM Model
model = Sequential()
model.add(LSTM(64, input_shape=(X_train.shape[1], 1), return_sequences=True))
model.add(Dropout(0.2))
model.add(LSTM(32, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

# Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
history = model.fit(X_train_reshaped, y_train, epochs=200, batch_size=32, validation_data=(X_test_reshaped, y_test))

# Predictions
y_pred = (model.predict(X_test_reshaped) > 0.5).astype(int)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)

# Print Results
print("Accuracy: ", accuracy)
print("Confusion Matrix:\n", conf_matrix)
print("Classification Report:\n", class_report)

# Save the model
model.save('E:\PythonLiverDisease/DNN_LSTM_Model.keras')

# print("Model trained and saved successfully.")