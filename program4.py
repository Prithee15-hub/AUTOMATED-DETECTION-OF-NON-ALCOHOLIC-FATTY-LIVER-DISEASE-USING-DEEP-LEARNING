import sys
import os
import cv2
#from scipy.misc import imread
from scipy.linalg import norm
#from scipy import sum, average
from matplotlib.pyplot import imread
import numpy as np


def to_grayscale(arr):
    #return  arr
    
    "If arr is a color image (3D array), convert it to grayscale (2D array)."
    if len(arr.shape) == 3:
        return np.mean(arr,-1)*255 #average(arr, -1)  # average over the last axis (color channels)
    else:
        return arr*255
   
def normalize(arr):
    rng = arr.max()-arr.min()
    amin = arr.min()
    return (arr-amin)*255/rng



"""
img = cv2.imread("./dataset/training_set/yes/y1.jpg", 0) #since the image is grayscale, we need only one channel and the value '0' indicates just that

for i in range (img.shape[0]): #traverses through height of the image
    for j in range (img.shape[1]): #traverses through width of the image
        #print (img[i][j])

siz= img.shape[0] * img.shape[1]
print (siz)
"""


import shutil
files=os.listdir('./dataset')
for obj in os.listdir('./dataset'):
    print("Folder : " + obj)
    #os.makedirs('./datasettest/' + obj)

folders=os.listdir('./dataset')
leng=len(folders)
"""
cnt=0
st1=''
filesimg=''
lengfiles=0
for k in range(0,leng):
 files =os.listdir('./dataset/' + folders[k] )
 lengfiles =len(files)
 for m in range (0,lengfiles):
  if m==50:
    break;
  f=files[m]
  shutil.copy('./dataset/' + folders[k] + '/'+ f,'./datasettest/' + folders[k] + '/'+ f)
"""
#exit()


leng =len(folders)
print (folders)

#file1 = 'sample.png'    
#img1 = to_grayscale(imread(file1).astype(float))
i=1
dim=[100,100]
#img1 = cv2.resize(img1, dim, interpolation = cv2.INTER_AREA)


#Creating training data - pixel values of yes images to csv file
file1 = open("vehicle_train.csv","w")
st1 ="label,"
for i in range(1,10001):
 st1=st1+ 'pixel' + str(i) + ","

#Write header line
st1=st1[:-1]
file1.write(st1 + '\n')
#======
cnt=0
st1=''
filesimg=''
lengfiles=0
for k in range(0,leng):
 files =os.listdir('./dataset/' + folders[k] )
 lengfiles =len(files)
 print('Reading ' + folders[k])
 for m in range (0,lengfiles):
  #if m==100:
    #break;
  f= files[m]
  st1=''
  #if (cnt==2):
  #   break
  cnt=cnt+1
  #print(os.path.dirname(__file__) + "/dataset/training_set/yes/" + f)
  #print(i)
  print('./dataset/' + folders[k] + '/'+ f)
  #exit()
  img=cv2.imread('./dataset/' + folders[k] + '/'+ f)#.astype(float)
  #print(img)
  img=to_grayscale(img).astype(float)
  #print(img)
  #exit()
  img = cv2.resize(img, dim, interpolation = cv2.INTER_AREA)
  siz= img.shape[0] * img.shape[1]
  #print(cnt)
  #print('Reading File' + f)
  st1=str(k+1) + ','
  for i in range(0,img.shape[0]):
     for j in range(0,img.shape[1]):
           #print( int(img[i,j]),sep=' ')
           st1=st1 + str(int(img[i,j])) +','
  #print()
  st1=st1[:-1]
  file1.write(st1 + '\n')

file1.close()


#---------WRITE MUSHROOM_TEST.csv---------


leng =len(folders)
print (folders)

#file1 = 'sample.png'    
#img1 = to_grayscale(imread(file1).astype(float))
i=1
dim=[100,100]
#img1 = cv2.resize(img1, dim, interpolation = cv2.INTER_AREA)


#Creating training data - pixel values of yes images to csv file
file1 = open("vehicle_test.csv","w")
st1 ="label,"
for i in range(1,10001):
 st1=st1+ 'pixel' + str(i) + ","

#Write header line
st1=st1[:-1]
file1.write(st1 + '\n')
#======
cnt=0
st1=''
filesimg=''
lengfiles=0
for k in range(0,leng):
 files =os.listdir('./datasettest/' + folders[k] )
 lengfiles =len(files)
 print('Reading ' + folders[k])
 for m in range (0,lengfiles):
  if m==30:
    break;
  f= files[m]
  st1=''
  #if (cnt==2):
  #   break
  cnt=cnt+1
  #print(os.path.dirname(__file__) + "/dataset/training_set/yes/" + f)
  #print(i)
  #print('./dataset/' + folders[k] + '/'+ f)
  img=cv2.imread('./datasettest/' + folders[k] + '/'+ f)
  img=to_grayscale(img).astype(float)
  #print(img)
  img = cv2.resize(img, dim, interpolation = cv2.INTER_AREA)
  siz= img.shape[0] * img.shape[1]
  #print(cnt)
  #print('Reading File' + f)
  st1=str(k+1) + ','
  for i in range(0,img.shape[0]):
     for j in range(0,img.shape[1]):
           #print( int(img[i,j]),sep=' ')
           st1=st1 + str(int(img[i,j])) +','
  #print()
  st1=st1[:-1]
  file1.write(st1 + '\n')

file1.close()

"""

def compare_images(img1, img2):
    # normalize to compensate for exposure difference, this may be unnecessary
    # consider disabling it
    img1 = normalize(img1)
    img2 = normalize(img2)
    # calculate the difference and its norms
    diff = img1 - img2  # elementwise for scipy arrays
    #print('Diff',diff)
    m_norm = sum(abs(diff))  # Manhattan norm
    z_norm = norm(diff.ravel(), 0)  # Zero norm
    return (m_norm, z_norm)

"""