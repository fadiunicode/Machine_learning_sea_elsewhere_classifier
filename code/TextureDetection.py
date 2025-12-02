# -*- coding: utf-8 -*-

import numpy as np
import cv2
from skimage import feature
import statistics as st




def lbpFeature(img, radius=2, samplingPixles=16, method="uniform"):
    imgGS = img["grayScaledImg"]
    imgGS = imgGS.astype(np.uint8)

    lbp = feature.local_binary_pattern(imgGS, samplingPixles, radius, method=method)

    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, samplingPixles + 3), range=(0, samplingPixles + 2))
   
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-6)  # Avoid division by zero

    img["lbp"] = hist  
   
    return hist


def compareHistograms(p, data, method=cv2.HISTCMP_KL_DIV):
    distances = []
   
    for img in data:
        q = img["lbp"]
        score = cv2.compareHist(p.astype(np.float32), q.astype(np.float32), method)
        distances.append(score)
    return st.mean(distances)

method_distance = [
    cv2.HISTCMP_CORREL, cv2.HISTCMP_CHISQR, cv2.HISTCMP_INTERSECT,
    cv2.HISTCMP_BHATTACHARYYA, cv2.HISTCMP_HELLINGER,
    cv2.HISTCMP_CHISQR_ALT, cv2.HISTCMP_KL_DIV
]

method_lbp = ['default', 'ror', 'uniform', 'var']

numPoints = 8
radius = 3
id_method_distance = 6  # Using KL Divergence
id_method_lbp = 2








