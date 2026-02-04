import cv2
from matplotlib import pyplot as plt
import sys
import os
#from scipy.misc import imread
from scipy.linalg import norm
#from scipy import  average #,sum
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


print('Enter filename [Y1.jpg]:')
fname=input()
img1 = cv2.imread('./' + fname)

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
print(siz)
st1='1,'
for i in range(0,img.shape[0]):
   for j in range(0,img.shape[1]):
         #print( int(img[i,j]),sep=' ')
         st1=st1 + str(int(img[i,j])) +','
st1=st1[:-1]
print(len(st1))
print(st1[0:1000])
#Check in csv
file1 = open("LiverDatasetForCNN-train.csv","r")
lines = file1.readlines()
#print(len(lines))

#if(lines[1][0:20000]==st1[0:20000]):
#   print('yes')


for obj in os.listdir('./dataset'):
    print("Folder : " + obj)
    #os.makedirs('./datasettest/' + obj)

folders=os.listdir('./dataset')
folderstype=folders#['Healthy','Doubtful','Minimal', "Moderate", "Severe"]
found=0
cnt=0
print('Total Records:', str(len(lines)-1))
#exit()
for i in range(0,len(lines)):
   cnt=cnt+1
   l=lines[i] 
   #print(len(l)) 
   #print(len(st1)) 
   if(len(l)-1==len(st1)):
     print(len(l)-1)
     print(len(st1)) 
     #print('Line : ', str(i))
     #print(i)
     #print(l[1:10])#len(l)-1)
     #print(st1[1:10])
     #print(len(st1))
     #exit()
     if(l[1:-1]==st1[1:]):
       print('Matched in ' + str(cnt)+ ' th Record - found.')
       print('Label:' + folderstype[int(str(l[0:1]))-1])
       found=1
       break


if (found==0):
 found=0
 cnt=0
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

