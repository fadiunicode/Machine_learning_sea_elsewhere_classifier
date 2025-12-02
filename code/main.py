
import pandas as pd
from PIL import Image as pil_img
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from IPython.display import IFrame, display, Markdown
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import horizonDetection as hd
import TextureDetection as td
import cv2
from skimage.color import rgb2gray
from skimage.feature import hog
from skimage import feature
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
import joblib
from sklearn import metrics
import json
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
import time
from sklearn.model_selection import cross_val_score




sea = "Init/Mer"
elseWhere = "Init/Ailleurs"

algo_nb = {
    'name': 'NaiveBayes',
    'hyper_param': {}
}


algo_svm = {
    'name': 'SVM',
    'hyper_param': {'C': 1.0, 'kernel': 'rbf', 'gamma': 'scale'}
}


algo_rf = {
    'name': 'RandomForest',
    'hyper_param': {'n_estimators': 300, 'max_depth': 5,'min_samples_split':2}
   
   
}


algo_knn = {
    'name': 'knn',
    'hyper_param': {'n_neighbors': 3}
}
algo_mlp={
'name': 'MLP',
    'hyper_param': {'hidden_layer_sizes': 2, 'activation': 'relu', 'solver': 'adam', 'max_iter': 400, 'alpha':0.1}
}

algo_lg={
    'name':'LG',
    'hyper_param': {'C':0.001, 'solver':'lbfgs', 'max_iter':500}}




def fill(namePath, xHisto, yTrueClass):
    image = {}
    image["namePath"] = namePath
    image["resizedImage"] = None
    image["xHisto"] = xHisto
    image["yTrueClass"] = yTrueClass
    image["yPredictedClass"] = None
    image["horizonLength"] = None
    image["horizonWidth"] = None
    image["image"] = pil_img.open(namePath)
    image["grayScaledImg"] = None
    image["wave"] = None
    image["dist"]=None
    image["lbp"]=None

    return image



# fonctions responsable de calculer les valeurs des descripteurs
def resizeImage(i, h, l):
    resized_image = i["image"].resize((h, l))
    i["resizedImage"] = resized_image
    return i

def computeHistogram(i):
    return np.array(i.convert("RGBA").histogram())


def computeHorizon(i):
    x1, x2, y1, y2 = hd.detect_horizon_line(i["grayScaledImg"])
    horizonLength = abs(x1-x2)
    horizonWidth = abs(y1-y2)
    i["horizonLength"] = horizonLength
    i["horizonWidth"] = horizonWidth
    return horizonLength, horizonWidth


def computeWavesFeatures(image):
    image_gray = image["grayScaledImg"]
    histogram = image["xHisto"]
    hog_features = hog(image_gray, pixels_per_cell=(
        8, 8), cells_per_block=(2, 2), feature_vector=True)

    edges = feature.canny(image_gray, sigma=2.0)

    edge_variance = np.var(edges)

    wave_feature = np.var(image_gray)

    wave = np.concatenate(
        [histogram, hog_features, [wave_feature], [edge_variance]])

    image["wave"] = wave

    return wave


def distractingObjectDetector(image):
 
    image_gray = image["grayScaledImg"]
    image_blurred = cv2.GaussianBlur(image_gray, ksize=(3, 3), sigmaX=0)
   
    edges = cv2.Canny(image_blurred, 50, 150)
    contours,_= cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours)==0:
        raise ValueError("pas de contours dans cette image")
    x,y,w,h = cv2.boundingRect(contours[0])
    image_with_rect = cv2.cvtColor(image_gray, cv2.COLOR_GRAY2BGR)

    cv2.rectangle(image_with_rect, (x, y), (x+w, y+h), (255, 0, 0), 3)
    mask = np.zeros_like(image_gray)  
   
    outside_zone = cv2.bitwise_and(image_gray, cv2.bitwise_not(mask))
    outside_zone_pil = pil_img.fromarray(outside_zone)

   
    hist_outside = computeHistogram(outside_zone_pil)

    return hist_outside 


def computeNewHistogram(i):
     newHisto = np.append(i['xHisto'], distractingObjectDetector(i))
     i["xHisto"]=newHisto
     return newHisto




def computeTextureFeatures(data):
    for img in data:
        dist = td.compareHistograms(img["lbp"], data)  # Try with a different method
        img['dist'] = dist
    return dist



# fontion responsable de remplir les champs des descripteurs pour chaque image  
def setDescriptors(data, length, width):
    for img in data:
        resizeImage(img, length, width)
        img["grayScaledImg"] = hd.process_image(img["resizedImage"])
        computeHorizon(img)
        computeWavesFeatures(img)
        lbp = td.lbpFeature(img, td.numPoints, td.radius, td.method_lbp[td.id_method_lbp])  # Compute LBP features
        computeNewHistogram(img)  
    computeTextureFeatures(data)
    return data



def standardize(descriptors):
    scaler = StandardScaler()
    return scaler.fit_transform(descriptors)


# focntion responsable de retourner les valeurs des descripteurs avec standardization
def getDescriptors(S):
    X = np.array([x['xHisto'] for x in S])
    horizonLength = np.array([x['horizonLength'] for x in S])
    horizonWidth = np.array([x['horizonWidth'] for x in S])
    waveFeature = np.array([x['wave'] for x in S])
    texture = np.array([x['dist'] for x in S])
   
    descriptors = np.column_stack(
        (X, horizonWidth, horizonLength, waveFeature,texture))
   
    return standardize(descriptors) #standardizer les descripteurs





#helper functions
def getYtrueClass(S):
    Y = np.array([x['yTrueClass'] for x in S])
    return Y


def findTrueClass(path):
    if path == sea:
        return 1
    if path == elseWhere:
        return -1
    else:
        print("wrong path")


def getClassifier(algo):
    if algo['name'] == 'NaiveBayes':
        return GaussianNB(**algo['hyper_param'])

    elif algo['name'] == 'SVM':
        return SVC(**algo['hyper_param'])

    elif algo['name'] == 'RandomForest':
        return RandomForestClassifier(**algo['hyper_param'])

    elif algo['name'] == 'knn':
        return KNeighborsClassifier(**algo['hyper_param'])
    elif algo['name'] == 'MLP':
        return MLPClassifier(**algo['hyper_param'])
   
    elif algo['name'] == 'LG':
        return LogisticRegression(**algo['hyper_param'])
   
   

    else:
        raise ValueError(f"Algorithm {algo['name']} not supported")
       


def buildSampleFromPath(path1, path2):
    data = []

    for fichier in os.listdir(path1):
        path = os.path.join(path1, fichier)
        with pil_img.open(path) as img:
            image = fill(path, computeHistogram(img), findTrueClass(path1))
        data.append(image)

    for fichier in os.listdir(path2):
        path = os.path.join(path2, fichier)
        with pil_img.open(path) as img:
            image = fill(path, computeHistogram(img), findTrueClass(path2))
            data.append(image)

    return data


# training
# filename correspond au nom du fichier dans lequel on va sauvegarder le modèle (.sav)

def fitFromHisto(S, algo, filename):
    descriptors = getDescriptors(S)
    Y = getYtrueClass(S)

    model = getClassifier(algo)

    model.fit(descriptors, Y)

    saveModel(model, filename)

    return model


# prediction
def predictFromHisto(S, model):
    descriptors = getDescriptors(S)
    yPrediction = model.predict(descriptors)

    for i, image in enumerate(S):
        image['yPredictedClass'] = yPrediction[i]

    return yPrediction


# errors

def CalculateErreurEmperique(S, yPrediction):
    Y = getYtrueClass(S)
    erreurEmpirique = 1 - accuracy_score(Y, yPrediction)
    return erreurEmpirique


def estimate_hold_out(S, algo):

    classifier = getClassifier(algo)
   

    descriptors = getDescriptors(S)

    Y = getYtrueClass(S)

    Xtrain, Xtest, Ytrain, Ytest = train_test_split(
        descriptors, Y, test_size=0.30,random_state=42)
   
 
   
    classifier.fit(Xtrain, Ytrain)

    Ypredicts = classifier.predict(Xtest)

    return 1-accuracy_score(Ytest, Ypredicts)


def CalculateRealErrorHoldOut(S, algo):
    realError = 0
    for i in range(10):
        realError = realError + estimate_hold_out(S, algo)

    return realError/10



def estimate_cross_validation(S, algo, cv=3):
    classifier = getClassifier(algo)
    descriptors = getDescriptors(S)
    Y = getYtrueClass(S)
   
    scores = cross_val_score(classifier, descriptors, Y, cv=cv)
   
    return scores.mean() ,scores.std()


def confidenceInterval(mean,std,cv=3):
    confidence_interval = 1.96 * (std / np.sqrt(cv))
    return mean, (mean - confidence_interval, mean+ confidence_interval)


   
#confusion matrix
   
def confusionMatrix(yTrueClass,yPrediction):
    confusion_matrix = metrics.confusion_matrix(yTrueClass, yPrediction)
    print("matrice de confusion", confusion_matrix)
    cm_display = metrics.ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix, display_labels=[-1, 1])
    cm_display.plot()
    plt.show()
   
   
# saving and loading model avec joblib

def saveModel(model, filename):
    joblib.dump(model, filename)
   
   
def loadModel(filename):
    try:
        model = joblib.load(filename)
        return model
    except FileNotFoundError:
        return None
   
   
'''foncion qui regroupe tout
modelFileNme:nom du fichier dont on va sauvgarder le modele(.sav)
errorFileName: nom du ficher dont on va sauvgarder les valeurs des erreurs pour chaque modele(.json)
algo:on a choisit randomForest
length et width pour le resize'''
   
def model(modelFileName,errorFileName,algo=algo_rf,path1=sea,path2=elseWhere,length=500,width=500):
    #prepare data
    data = buildSampleFromPath(path1,path2)
    setDescriptors(data, length,width)
    #start = time.time()

    #training
    fitFromHisto(data, algo, modelFileName)
   
    #prediction
    model = loadModel(modelFileName)
    yPrediction = predictFromHisto(data, model)
   
    #end = time.time()
    #print(end - start)
   
    yTrueClass = getYtrueClass(data)
    confusionMatrix(yTrueClass,yPrediction)
   
    #errors
    erreuremperique = CalculateErreurEmperique(data, yPrediction)
    print("Erreur Empirique", erreuremperique)

   
    error = CalculateRealErrorHoldOut(data, algo)
    print("Erreur réelle avec Hold-out ", error)
   
   
    mean,std,= estimate_cross_validation(data, algo,)
    print("Erreur réelle avec validation croisée.",1- mean)
   
    print("Intervalle de confiance",confidenceInterval(mean,std))
   

    errors = {
        "erreureEmpirique": erreuremperique,
        "realError": error
    }
   

   # Sauvegarder dans un fichier JSON  (car on voulait sauvgarder les erreurs pour chaque modèle  )
    errorFileName = os.path.join("errors", "errorFile.json")
    with open(errorFileName, "w") as f:
        json.dump(errors, f)
   
   

if __name__ == "__main__":
    model('modelRF.sav','errorRF.json')
   

