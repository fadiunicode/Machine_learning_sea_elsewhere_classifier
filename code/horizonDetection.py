# -*- coding: utf-8 -*-

import cv2
import numpy as np


def detect_horizon_line(image_grayscaled):
    """
    :param image_grayscaled: grayscaled image to detect the horizon on, of
     shape (height, width)
    :type image_grayscale: np.ndarray of dtype uint8
    :return: the (x1, x2, y1, y2) coordinates for the starting and ending
     points of the detected horizon line
    :rtype: tuple(int)
    """

    msg = ('`image_grayscaled` should be a grayscale, 2-dimensional image '
           'of shape (height, width).')
    
    assert image_grayscaled.ndim == 2, msg
    image_blurred = cv2.GaussianBlur(image_grayscaled, ksize=(3, 3), sigmaX=0)
   


    _, image_thresholded = cv2.threshold(
        image_blurred, thresh=0, maxval=1,
        type=cv2.THRESH_BINARY+cv2.THRESH_OTSU
    )
    image_thresholded = image_thresholded - 1
    image_closed = cv2.morphologyEx(image_thresholded, cv2.MORPH_CLOSE,
                                    kernel=np.ones((9, 9), np.uint8))

    horizon_x1 = 0
    horizon_x2 = image_grayscaled.shape[1] - 1
    #horizon_y1 = max(np.where(image_closed[:, horizon_x1] == 0)[0])
    #horizon_y2 = max(np.where(image_closed[:, horizon_x2] == 0)[0])
 
    
    y1_positions = np.where(image_closed[:, horizon_x1] == 0)[0]
    y2_positions = np.where(image_closed[:, horizon_x2] == 0)[0]


    if y1_positions.size > 0:
       horizon_y1 = max(y1_positions)
    else:
       horizon_y1 = image_grayscaled.shape[0] - 1  
       

    if y2_positions.size > 0:
       horizon_y2 = max(y2_positions)
    else:
       horizon_y2 = image_grayscaled.shape[0] - 1  


    return horizon_x1, horizon_x2,horizon_y1,horizon_y2



from PIL import Image as PILImage

import cv2
import numpy as np
from PIL import Image as PILImage

def process_image(image):
    """Converts an image to grayscale safely, handling different formats."""


    if isinstance(image, PILImage.Image):
        image = np.array(image)

    if not isinstance(image, np.ndarray):
        raise TypeError("Error: The input image is neither a NumPy array nor a PIL Image.")

    if len(image.shape) == 2: 
        return image 

   
    elif len(image.shape) == 3 and image.shape[2] == 3: 
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)  

    elif len(image.shape) == 3 and image.shape[2] == 4: 
        return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)

    else:
        raise ValueError("Error: Unexpected image format!")






    
    





