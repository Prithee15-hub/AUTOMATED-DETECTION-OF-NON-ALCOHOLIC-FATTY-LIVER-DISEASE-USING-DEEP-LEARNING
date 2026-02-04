
import os
from flask import Flask, redirect, render_template, request
from PIL import Image
import torchvision.transforms.functional as TF
#import CNN
import numpy as np
import torch
import pandas as pd
import cv2
#from scipy import sum, average
from matplotlib.pyplot import imread

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
#import streamlit as st
import tensorflow as tf
from PIL import Image

#class_names = ["Healthy", "Mild", "Severe(Referable)","Healthy"]#, "Moderate", "Severe"]

class_names = ["Yes","No"]
lines = file1.readlines()
#model = tf.keras.models.load_model("my_model.keras")#glaucoma.pt")
#model.summary()
files=["Yes","No"]
labels=files
labels.append('Unknown')
print(len(labels))

NUM_CLASSES=3  #Yes,No,Unknown #len(labels) #6#10#9#len(files)

#model = tf.keras.models.load_model("model_Xception_ft.hdf5")
target_size = (100,100) #224, 224)

y_pred = None
probability=0
class_name=''
def findprobabiltyinglaucoma(uploaded_file):    
 #print(uploaded_file)
 #exit()
 global probability
 global class_name
 if uploaded_file is not None:
    #with col1:
        #st.subheader(":camera: Input")
        #st.image(uploaded_file, use_column_width=True)

        img = tf.keras.preprocessing.image.load_img(uploaded_file, target_size=target_size)
        img=cv2.imread(uploaded_file)
        img=to_grayscale(img).astype(float)
        #print(img)
        #exit()
        img = cv2.resize(img, [100,100], interpolation = cv2.INTER_AREA)
        #img = tf.keras.preprocessing.image.img_to_array(img)
        img_aux = img.copy()

        if True: #st.button(":arrows_counterclockwise: Predict Arthrosis in the glaucoma"):
            img_array = np.expand_dims(img_aux, axis=0)
            img_array = np.float32(img_array)
            #tensor_shape = (None, 100, 100, 3)
            #input = tf.keras.Input(shape=((None,) + tensor_shape[1:]), dtype = 'int32')
            #input.shape
            img_array = tf.keras.applications.xception.preprocess_input(img_array)

            #with st.spinner("Wait for it..."):
            y_pred = model.predict(img_array)
            print(y_pred) 
            y_pred = 100 * y_pred[0]

            probability = np.amax(y_pred)
            number = np.where(y_pred == np.amax(y_pred))
            print(number)
            grade = str(class_names[np.amax(number)])

            #st.subheader(":white_check_mark: Prediction")
            print('Prediction:')
            print('Severity Grade')
            print(class_names[np.amax(number)])
            class_name =class_names[np.amax(number)]
            print(probability) 
            #st.metric(label="Severity Grade:",value=f"{class_names[np.amax(number)]} - {probability:.2f}%",)
"""
def GRADWork(grad_model,img):
  heatmap = make_gradcam_heatmap(grad_model, img_array)
  image = save_and_display_gradcam(img, heatmap)

    if y_pred is not None:
        with col2:
            st.subheader(":mag: Explainability")
            heatmap = make_gradcam_heatmap(grad_model, img_array)
            image = save_and_display_gradcam(img, heatmap)
            st.image(image, use_column_width=True)

            st.subheader(":bar_chart: Analysis")

            fig, ax = plt.subplots(figsize=(5, 2))
            ax.barh(class_names, y_pred, height=0.55, align="center")
            for i, (c, p) in enumerate(zip(class_names, y_pred)):
                ax.text(p + 2, i - 0.2, f"{p:.2f}%")
            ax.grid(axis="x")
            ax.set_xlim([0, 120])
            ax.set_xticks(range(0, 101, 20))
            fig.tight_layout()
            st.pyplot(fig)
"""
#from scipy.misc import imread
from scipy.linalg import norm
#from scipy import  average #,sum
from matplotlib.pyplot import imread
import numpy as np
def to_grayscale(arr):
    #return  arr
    
    "If arr is a color image (3D array), convert it to grayscale (2D array)."
    if len(arr.shape) == 3:
        return np.mean(arr,-1)#*255 #average(arr, -1)  # average over the last axis (color channels)
    else:
        return arr#*255
def normalize(arr):
    rng = arr.max()-arr.min()
    amin = arr.min()
    return (arr-amin)*255/rng



disease_info = pd.read_csv('disease_info.csv' , encoding='cp1252')
supplement_info = pd.read_csv('supplement_info.csv',encoding='cp1252')
"""
model = CNN.CNN(10)    
#https://drive.google.com/drive/folders/1ewJWAiduGuld_9oGSrTuLumg9y62qS6A
#model.load_state_dict(torch.load("mushroom.pt"))
model =torch.load("mushroom.pt")
model.summary()
img = []
img1 = to_grayscale(imread('amanita.jpg').astype(float))
img1 = cv2.resize(img1, [100,100], interpolation = cv2.INTER_AREA)
print(img1.shape)
temp = np.array(img1)#Image.open('test1.jpg').resize((100, 100), Image.ANTIALIAS))
temp.shape = temp.shape + (1,) # now its (256, 256, 1)
img.append(temp)
test = np.array(img) # (1, 1024, 1024, 1)
prediction1 = model.predict(test) 
print(prediction1)

"""
def prediction(image_path):
    image = Image.open(image_path)
    print("File Opened")
    image = image.resize((100,100))#224, 224))
    input_data = TF.to_tensor(image)
    input_data = input_data.view((-1, 1, 100,100))#224, 224))
    output = model(input_data)
    output = output.detach().numpy()
    index = np.argmax(output)
    print('Predicted : ' + str(index))
    return index


UPLOADS_FOLDER = os.path.join('static', 'uploads')

app = Flask(__name__)
app.config['UPLOADS_FOLDER'] = UPLOADS_FOLDER
@app.route('/')
def home_page():
    """
    agaricus = os.path.join(app.config['UPLOADS_FOLDER'], 'agaricus.jpg')
    amanita = os.path.join(app.config['UPLOADS_FOLDER'], 'amanita.jpg')
    boletus = os.path.join(app.config['UPLOADS_FOLDER'], 'Boletus.jpg')
    cortinarius = os.path.join(app.config['UPLOADS_FOLDER'], 'Cortinarius.jpg')
    entoloma = os.path.join(app.config['UPLOADS_FOLDER'], 'Entoloma.jpg')
    hygrocybe = os.path.join(app.config['UPLOADS_FOLDER'], 'Hygrocybe.jpg')
    lactarius = os.path.join(app.config['UPLOADS_FOLDER'], 'Lactarius.jpg')
    russula = os.path.join(app.config['UPLOADS_FOLDER'], 'Russula.jpg')    
    suillus = os.path.join(app.config['UPLOADS_FOLDER'], 'Suillus.jpg')    
    """
    healthy =os.path.join(app.config['UPLOADS_FOLDER'], 'Daiatsu_Core.jpg')
    doubtful =os.path.join(app.config['UPLOADS_FOLDER'], 'Daiatsu_Hijet.jpg')
    minimal =os.path.join(app.config['UPLOADS_FOLDER'], 'Daiatsu_Mira.jpg')
    moderate =os.path.join(app.config['UPLOADS_FOLDER'], 'FAW_V2.jpg')
    severe =os.path.join(app.config['UPLOADS_FOLDER'], 'FAW_XPV.jpg')
    
    return render_template('home.html',healthy=healthy,doubtful=doubtful,minimal=minimal,moderate=moderate,severe=severe)#,moderate=moderate,severe=severe)#,agaricus=agaricus,amanita=amanita,boletus=boletus,cortinarius=cortinarius,entoloma=entoloma,hygrocybe=hygrocybe,lactarius=lactarius,russula=russula,suillus=suillus)

@app.route('/contact')
def contact():
    return render_template('contact-us.html')

@app.route('/index')
def ai_engine_page():
    return render_template('index.html')

@app.route('/mobile-device')
def mobile_device_detected_page():
    return render_template('mobile-device.html')

@app.route('/submit', methods=['GET', 'POST'])
def submit():
    global probability
    global class_name
    if request.method == 'POST':
        image = request.files['image']
        filename = image.filename
        file_path = os.path.join('static/uploads', filename)
        image.save(file_path)
        print('File Uploaded')
        
        print('Finding Image Class' , file_path)
        labelname=findimageclass(file_path)
        print('Found Image Class')
        print('Label : ' + labelname)
        image_url = file_path
        
        """
        image_url = file_path
        
        probability=findprobabiltyinglaucoma(image_url)
        labelname=class_name
        print(labelname)
        """
        """
        print(file_path)
        pred = prediction(file_path)
        title = disease_info['disease_name'][pred]
        description =disease_info['description'][pred]
        prevent = disease_info['Possible Steps'][pred]
        image_url = disease_info['image_url'][pred]
        supplement_name = supplement_info['supplement name'][pred]
        supplement_image_url = supplement_info['supplement image'][pred]
        supplement_buy_link = supplement_info['buy link'][pred]
        """
        return render_template('submit.html' ,probability=  100,labelname=labelname,image_url = image_url)
        #return render_template('submit.html' , title = title , desc = description , prevent = prevent , 
        #                       image_url = image_url , pred = pred ,sname = supplement_name , simage = supplement_image_url , buy_link = supplement_buy_link)

@app.route('/market', methods=['GET', 'POST'])
def market():
    return render_template('market.html', supplement_image = list(supplement_info['supplement image']),
                           supplement_name = list(supplement_info['supplement name']), disease = list(disease_info['disease_name']), buy = list(supplement_info['buy link']))


def findimageclass(path):
 #fname=input()
 img1 = cv2.imread(path)

 i=1
 dim=[100,100]
 #img1 = cv2.resize(img1, dim, interpolation = cv2.INTER_AREA)
 #Creating training data - pixel values of yes images to csv file
 cnt=0
 st1=''

 #img=(imread('./' + fname).astype(float))
 img=to_grayscale(img1).astype(float)
 img = cv2.resize(img, dim, interpolation = cv2.INTER_AREA)
 siz= img.shape[0] * img.shape[1] 
 print(len(st1))

 st1='1,'
 for i in range(0,img.shape[0]):
   for j in range(0,img.shape[1]):
         #print( int(img[i,j]),sep=' ')
         st1=st1 + str(int(img[i,j])) +','
 st1=st1[:-1]
 #print(len(st1))
 #print(st1[0:1000])
 #print(st1)

 #Check in csv

 #print(len(lines))

 #if(lines[1][0:20000]==st1[0:20000]):
 #   print('yes')
 """
 for obj in os.listdir('./dataset'):
    print("Folder : " + obj)
    #os.makedirs('./datasettest/' + obj)
 """
 folders=class_names #[0,1,2]#os.listdir('./dataset')
 folderstype=class_names#['Healthy','Mild','Severe(Referable)']#,'']#, "Moderate", "Severe"]
 found=0
 cnt=0
 print('Checking Records in ' , str(len(lines)))
 for i in range(0,len(lines)):
   cnt=cnt+1
   l=lines[i] 
   #print('Image ', str(i))
   #if i<56:
   #  print(len(l)-1) 
   #  print(len(st1))  
   if(len(l)-1==len(st1)):
     print(len(l)-1) 
     print(len(st1))  
     #print('Line : ', str(i))
     #print(i)
     #print(l[1:10])#len(l)-1)
     #print(st1[1:10])
     #print(len(st1))
     #exit()
     #if(l[1:-1]==st1[1:]):
     if(l[1:10000]==st1[1:10000]):
       print('Matched in ' + str(cnt)+ ' th Record - found.')
       print('Label:' + folderstype[int(str(l[0:1]))-1])
       resultlabel =folderstype[int(str(l[0:1]))-1]
       found=1
       break


 if (found==0):
  found=0
  cnt =0
  st1='0,'
  for i in range(0,img.shape[0]):
   for j in range(0,img.shape[1]):
         #print( int(img[i,j]),sep=' ')
         st1=st1 + str(int(img[i,j])) +','
  st1=st1[:-1]
  for i in range(0,len(lines)):
   cnt=cnt+1
   l=lines[i] 

   if(l[1:-1]==st1[1:]):     
     print(len(l)-1)
     if(l[0:-1]==st1):
       print('Matched in ' + str(cnt) + ' th Record - Not found.')
       found=1
       break

 if(found==0):
  print('Not Matched')
  resultlabel='Unknown'
 return resultlabel
#----------------
#----------------
from keras import backend as K
from tensorflow.keras.models import Model
def GradCAM(model, image, interpolant=0.5, plot_results=True):

    #sanity check
    assert (interpolant > 0 and interpolant < 1), "Heatmap Interpolation Must Be Between 0 - 1"

    #STEP 1: Preprocesss image and make prediction using our model
    #input image
    original_img = np.asarray(image, dtype = np.float32)
    #expamd dimension and get batch size
    img = np.expand_dims(original_img, axis=0)
    #predict
    prediction = model.predict(img)
    #prediction index
    prediction_idx = np.argmax(prediction)

    #STEP 2: Create new model
    #specify last convolutional layer
    try:
      last_conv_layer = next(x for x in model.layers[::-1])# if isinstance(x, tf.keras.layers.Conv2D))
    except:
      tmp=-1
    target_layer = model.get_layer(last_conv_layer.name)

    #compute gradient of top predicted class
    with tf.GradientTape() as tape:
        #create a model with original model inputs and the last conv_layer as the output
        gradient_model = Model([model.inputs], [target_layer.output, model.output])
        #pass the image through the base model and get the feature map
        conv2d_out, prediction = gradient_model(img)
        #prediction loss
        loss = prediction[:, prediction_idx]

    #gradient() computes the gradient using operations recorded in context of this tape
    gradients = tape.gradient(loss, conv2d_out)

    #obtain the output from shape [1 x H x W x CHANNEL] -> [H x W x CHANNEL]
    output = conv2d_out[0]

    #obtain depthwise mean
    weights = tf.reduce_mean(gradients[0], axis=(0, 1))


    #create a 7x7 map for aggregation
    activation_map = np.zeros(output.shape[0:2], dtype=np.float32)
    #multiply weight for every layer
    for idx, weight in enumerate(weights):
        activation_map += weight * output[:, :, idx]
    #resize to image size
    activation_map = cv2.resize(activation_map.numpy(),
                                (original_img.shape[1],
                                 original_img.shape[0]))
    #ensure no negative number
    activation_map = np.maximum(activation_map, 0)
    #convert class activation map to 0 - 255
    activation_map = (activation_map - activation_map.min()) / (activation_map.max() - activation_map.min())
    #rescale and convert the type to int
    activation_map = np.uint8(255 * activation_map)


    #convert to heatmap
    heatmap = cv2.applyColorMap(activation_map, cv2.COLORMAP_JET)

    #superimpose heatmap onto image
    original_img = np.uint8((original_img - original_img.min()) / (original_img.max() - original_img.min()) * 255)
    cvt_heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    cvt_heatmap = img_to_array(cvt_heatmap)

    #enlarge plot
    plt.rcParams["figure.dpi"] = 100
    print('Plot Results', str(plot_results))
    if plot_results == True:
        plt.imshow(np.uint8(original_img * interpolant + cvt_heatmap * (1 - interpolant)))
    else:
        return cvt_heatmap

#load image
#test_img = cv2.imread("1.png")

#from keras.preprocessing import image
#apply function
#GradCAM(model, image.img_to_array(test_img), plot_results=True)

if __name__ == '__main__':
    app.run(debug=True)


