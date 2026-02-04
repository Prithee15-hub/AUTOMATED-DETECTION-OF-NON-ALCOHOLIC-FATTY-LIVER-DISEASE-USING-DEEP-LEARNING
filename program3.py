import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt 
import keras 
import os
from sklearn.model_selection import train_test_split 
from tensorflow.keras.utils import to_categorical 

from keras.models import Sequential 
from keras.layers import Conv2D, MaxPooling2D 
from keras.layers import Dense, Dropout 
from keras.layers import Flatten, BatchNormalization


import plotly.graph_objs as go
import plotly.figure_factory as ff
from plotly import tools
from sklearn.metrics import confusion_matrix
from plotly.offline import download_plotlyjs, init_notebook_mode, plot, iplot


from google.colab import files
uploaded = files.upload()
train_df = pd.read_csv('LiverDatasetForCNN-train.csv')
uploaded = files.upload()
test_df = pd.read_csv('LiverDatasetForCNN-test.csv')
train_df =train_df.iloc[1:11001,:]
#test_df =test_df.iloc[1:500,:]

df = df.dropna() 
#colcnt=len()
df= df.drop(columns=['id','first_name','last_name','email','gender'], axis=1)
for i in range(0,len(df.columns.values)): 
 
 if i!=len(df.columns.values)-1:
    df[df.columns.values[i]]= pd.to_numeric(df[df.columns.values[i]], errors='coerce')
 
train_df.head()


train_data = np.array(train_df.iloc[:, 1:])
test_data = np.array(test_df.iloc[:, 1:])


train_labels = to_categorical(train_df.iloc[:, 0])
test_labels = to_categorical(test_df.iloc[:, 0])


rows, cols = 3, 3

train_data = train_data.reshape(train_data.shape[0], rows, cols, 1)
test_data = test_data.reshape(test_data.shape[0], rows, cols, 1)

train_data = train_data.astype('float32')
test_data = test_data.astype('float32')

#train_data /= 255.0
#test_data /= 255.0
"""
files=os.listdir('./dataset')
for obj in os.listdir('./dataset'):
    print("Folder : " + obj)
"""
files=["Yes","No"]
labels=files
labels.append('Unknown')
print(len(labels))

NUM_CLASSES=3  #Yes,No,Unknown #len(labels) #6#10#9#len(files)
train_x, val_x, train_y, val_y = train_test_split(train_data, train_labels, test_size=0.2)

batch_size = 32# 256#32#256
epochs = 10
input_shape = (rows, cols, 1)

def baseline_model():
    model = Sequential()
    model.add(BatchNormalization(input_shape=input_shape))
    model.add(Conv2D(32, (3, 3), padding='same', activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2,2)))
    model.add(Dropout(0.25))
    
    """
    model.add(BatchNormalization())
    model.add(Conv2D(32, (3, 3), padding='same', activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    """
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(NUM_CLASSES, activation='softmax'))
    return model


model = baseline_model()
model.compile(loss='categorical_crossentropy', optimizer='sgd', metrics=['accuracy'])

history = model.fit(train_x, train_y,
          batch_size=batch_size,
          epochs=epochs,
          verbose=1,
          validation_data=(val_x, val_y))

predictions= model.predict(test_data)
def create_trace(x,y,ylabel,color):
        trace = go.Scatter(
            x = x,y = y,
            name=ylabel,
            marker=dict(color=color),
            mode = "markers+lines",
            text=x
        )
        return trace


def plot_accuracy_and_loss(train_model):
    hist = train_model.history
    acc = hist['accuracy']
    val_acc = hist['val_accuracy']
    loss = hist['loss']
    val_loss = hist['val_loss']
    epochs = list(range(1,len(acc)+1))

    trace_ta = create_trace(epochs,acc,"Training accuracy", "Green")
    trace_va = create_trace(epochs,val_acc,"Validation accuracy", "Red")
    trace_tl = create_trace(epochs,loss,"Training loss", "Blue")
    trace_vl = create_trace(epochs,val_loss,"Validation loss", "Magenta")

    fig = tools.make_subplots(rows=1,cols=2, subplot_titles=('Training and validation accuracy',
                                                             'Training and validation loss'))
    fig.append_trace(trace_ta,1,1)
    fig.append_trace(trace_va,1,1)
    fig.append_trace(trace_tl,1,2)
    fig.append_trace(trace_vl,1,2)
    fig['layout']['xaxis'].update(title = 'Epoch')
    fig['layout']['xaxis2'].update(title = 'Epoch')
    fig['layout']['yaxis'].update(title = 'Accuracy', range=[0,1])
    fig['layout']['yaxis2'].update(title = 'Loss', range=[0,1])


    iplot(fig, filename='accuracy-loss')

#plot_accuracy_and_loss(history)


score = model.evaluate(val_x, val_y, verbose=0)
print('Test loss:', score[0])
print('Test accuracy:', score[1])
model.save('./_models/my_liver_model.keras')

import torch
torch.save(model,"liver.pt")
#model.save_state_dict("mushroomdict.pt")
print("Model Saved")




#To load the model from .pt file use this code
""" 
model = baseline_model()
#model.compile(loss='categorical_crossentropy', optimizer='sgd', metrics=['accuracy'])
model2=torch.load("braintumor.pt")
history2 = model2.fit(train_x, train_y,
          batch_size=batch_size,
          epochs=epochs,
          verbose=1,
          validation_data=(val_x, val_y))

predictions2= model2.predict(test_data)
print(predictions2)
"""
#---------------END---------------------

#model = CNN.CNN(39)    
#https://drive.google.com/drive/folders/1ewJWAiduGuld_9oGSrTuLumg9y62qS6A
#model.load_state_dict(torch.load("plant_disease_model_1_latest.pt"))
#model.eval()

"""
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
target_names = ["Class {} ({}) :".format(i,labels[i]) for i in range(NUM_CLASSES)]
print(classification_report(val_y, predictions, target_names=target_names))
"""
"""# The confusion matrix(both numpy array type and pictoral representation)"""
"""
#labels = [ "T-shirt/top", "Trouser", "Pullover",  "Dress", "Coat",           "Sandal", "Shirt",  "Sneaker",  "Bag",  "Ankle Boot"]
cm = confusion_matrix(val_y, predictions)
fig, ax = plot_confusion_matrix(conf_mat=cm,
                                colorbar=True,
                                show_absolute=False,
                                show_normed=True,
                                class_names=labels)
plt.show()
cm
"""