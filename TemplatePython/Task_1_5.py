import argparse
import csv
import distutils.util
import os
import Dummy
from PIL import Image
import numpy as np
from numpy.linalg import norm
import cv2
import os, os.path
import math
from numpy import dot
from sewar.full_ref import uqi, mse, rmse
from scipy.spatial import distance
from sklearn.metrics.pairwise import euclidean_distances, cosine_distances
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from os import listdir
from os.path import expanduser
import math
from scipy.spatial.distance import jaccard
from sklearn.metrics import mean_squared_error
from sklearn.metrics import jaccard_score

#  In this file please complete the following tasks:
#
#  Task 1 [10] My first not-so-pretty image classifier
#
# By using the kNN approach and three distance or similarity measures, build image classifiers.
# •	You must implement the kNN approach yourself
# •	You must invoke the distance or similarity measures from libraries (it is fine to invoke different measures
# from one library)
# •	Histogram-based measures are not allowed
#
# The classifier is expected to use only one measure at a time and take information as to which one to invoke at a
# given time as input. The template contains a range of functions you need to implement for this task.
#
#
#  Task 5 [4] Similarities
#
# Independent inquiry time! In Task 1, you were instructed to use libraries for image similarity measures. Pick two
# of the three measures you have used and implement them yourself. You are allowed to use libraries to e.g.,
# calculate the root, power, average or standard deviation of some set (but, for example, numpy.linalg.norm is not
# permitted). The template contains a range of functions you need to implement for this task.
#
# Disclaimer: if you decide to implement MSE, do not implement RMSE.

# Please replace with your student id, including the "c" at the beginning!!!
student_id = 'c21053687'

# This is the classification scheme you should use for kNN
classification_scheme = ['Female', 'Male', 'Primate', 'Rodent', 'Food']


# In this function, please implement validation of the data that is supplied to or produced by the kNN classifier.
#
# INPUT:  data              : a list of lists that was read from the training data or data to classify csv
#                             (see parse_arguments function) or produced by the kNN function
#         predicted         : a boolean value stating whether the "PredictedClass" column should be present
#
# OUTPUT: boolean value     : True if the data contains the header ["Path", "ActualClass"] if predicted variable
#                             is False and ["Path", "ActualClass", "PredictedClass"] if it is True
#                             (there can be more column names, but at least these three at the start must be present)
#                             AND the values in the "Path" column (if there are any) are file paths
#                             AND the values in the "ActualClass" column (if there are any) are classes from scheme
#                             AND (if predicted is True) the values in the "PredictedClass" column (if there are any)
#                             are classes from scheme
#                             AND there are as many Path entries as ActualClass (and PredictedClass, if predicted
#                             is True) entries
#
#                             False otherwise

def validateDataFormat(data, predicted):
    formatCorrect = True
    if set(["Path", "ActualClass"]).issubset(data[0]):
        
        if predicted == False and (set(["Path"]).issubset(data[0]) and set(["ActualClass"]).issubset(data[0]) and set(["PredictedClass"]).issubset(data[0])):
                       
                index_for_path = data[0].index("Path")
                index_for_actual_class = data[0].index("ActualClass")
                index_for_predicted_class = data[0].index("PredictedClass")
                path_count = 0
                act_count = 0
                pre_count = 0
                for rec in data:
                    if rec[index_for_path] != '':
                        path_count+=1
                        if rec[index_for_actual_class] != '' and set(rec[index_for_actual_class]).issubset(classification_scheme):
                            act_count += 1
                            if rec[index_for_predicted_class] != '' and set(rec[index_for_predicted_class]).issubset(classification_scheme):
                                pre_count += 1
                            
                if act_count == path_count:
                    formatCorrect = True
        if predicted == True and (set(["Path"]).issubset(data[0]) and set(["ActualClass"]).issubset(data[0]) and set(["PredictedClass"]).issubset(data[0])):
                       
                index_for_path = data[0].index("Path")
                index_for_actual_class = data[0].index("ActualClass")
                index_for_predicted_class = data[0].index("PredictedClass")
                path_count = 0
                act_count = 0
                pre_count = 0
                for rec in data:
                    if rec[index_for_path] != '':
                        path_count+=1
                        if rec[index_for_actual_class] != '' and set(rec[index_for_actual_class]).issubset(classification_scheme):
                            act_count += 1
                            if rec[index_for_predicted_class] != '' and set(rec[index_for_predicted_class]).issubset(classification_scheme):
                                pre_count += 1
                            
                if act_count == path_count and path_count == pre_count:
                    formatCorrect = True

           
        
    else:
        formatCorrect = False

    return formatCorrect


# This function does reading and resizing of an image located in a give path on your drive.
# DO NOT REMOVE ANY CHANNELS. DO NOT MODIFY PATHS.
#
# INPUT:  imagePath         : path to image. DO NOT MODIFY - take from the file as-is.
#         width, height     : dimensions to which you are asked to resize your image
#
# OUTPUT: image             : read and resized image, or empty list if the image is not found at a given path

def readAndResize(image_path, width=60, height=30):
    if image_path != '':
        
        
        image = os.path.abspath(image_path).replace('\TemplatePython','')
        
        
        image = cv2.resize(cv2.imread(image), (width, height),interpolation = cv2.INTER_LINEAR)
        return image

    else:
        image = []

        return image


# These functions compute the distance or similarity value between two images according to a particular
# similarity or distance measure. Return nan if images are empty. These three measures must be
# computed by libraries according to portfolio requirements.
#
# INPUT:  image1, image2    : two images to compare
#
# OUTPUT: value             : the distance or similarity value between image1 and image2 according to a chosen approach.
#                             Defaults to nan if images are empty.
#

def computeMeasure1(image1, image2):
    # Write here what kind of measure you are using! ---Jaccard
    if len(image1) != 0 or len(image2) != 0:
        
        return distance.jaccard(image1, image2)
        
    else:
        value = float('nan')
        return value


def computeMeasure2(image1, image2):
    # Write here what kind of measure you are using! ---MSE
    if len(image1) != 0 or len(image2) != 0:
        return mse(image1,image2)
        
    else:
        value = float('nan')
        return value


def computeMeasure3(image1, image2):
    # Write here what kind of measure you are using! ---Cosine
    if len(image1) != 0 or len(image2) != 0:
        
        return distance.cosine(image1, image2)
        
        
    else:
        value = float('nan')
        return value


# These functions compute the distance or similarity value between two images according to a particular similarity or
# distance measure. Return nan if images are empty. As name suggests, selfComputeMeasure 1 has to be your own
# implementation of the measure you have used in computeMeasure1 (same for 2). These two measures cannot be computed by
# libraries according to portfolio requirements.
#
# INPUT:  image1, image2    : two images to compare
#
# OUTPUT: value             : the distance or similarity value between image1 and image2 according to a chosen approach.
#                             Defaults to nan if images are empty.
#

def selfComputeMeasure1(image1, image2):
    # Write here what kind of measure you are using - it has to correspond to the approach in computeMeasure1
    #jacard
    
    if len(image1) != 0 or len(image2) != 0:
        
        #image1 = image1 / 255
        #image2 = image2 / 255
        image1 = set(image1)
        image2 = set(image2)
        
        
        top = image1.intersection(image2)
        bottom = image1.union(image2)
        return 1 -(len(top)/len(bottom))
    
        
        
    else:
        value = float('nan')
        return value


def selfComputeMeasure2(image1, image2):
    # Write here what kind of measure you are using - it has to correspond to the approach in computeMeasure2
    #MSE
    if len(image1) != 0 or len(image2) != 0:
        image1 = image1/255
        image2 = image2/255
        total = 0  
        for i in range (0,len(image1)):  
          difference = image1[i] - image2[i]  
          squared = difference**2  
          total += squared  
        MSE = total/len(image1)
        return MSE
    else:
        value = float('nan')
        return value


# This function is supposed to return a dictionary of classes and their occurrences as taken from k nearest neighbours.
#
# INPUT:  measure_classes   : a list of lists that contain two elements each - a distance/similarity value
#                             and class from scheme
#         k                 : the value of k neighbours
#         similarity_flag   : a boolean value stating that the measure used to produce the values above is a distance
#                             (False) or a similarity (True)
# OUTPUT: nearest_neighbours_classes
#                           : a dictionary that, for each class in the scheme, states how often this class
#                             was in the k nearest neighbours
#
def getClassesOfKNearestNeighbours(measures_classes, k, similarity_flag):
    nearest_neighbours_classes = {}


    #if uses distance, we want smaller distance
    measures_classes = sorted(measures_classes, key=lambda x: x[0])
    
    #if uses similarity, we want larger similarities
    if similarity_flag == True:
        measures_classes = measures_classes[::-1]
    
    k_neighbours = measures_classes[:k]
    
    for cla in classification_scheme:
        count = 0
        for nei in k_neighbours:
            
            if cla ==  nei[1]:
                count += 1
        nearest_neighbours_classes[cla] = count
    
    return nearest_neighbours_classes



# Given a dictionary of classes and their occurrences, returns the most common class. In case there are multiple
# candidates, it follows the order of classes in the scheme. The function returns empty string if the input dictionary
# is empty, does not contain any classes from the scheme, or if all classes in the scheme have occurrence of 0.
#
# INPUT: nearest_neighbours_classes
#                           : a dictionary that, for each class in the scheme, states how often this class
#                             was in the k nearest neighbours
#
# OUTPUT: winner            : the most common class from the classification scheme. In case there are
#                             multiple candidates, it follows the order of classes in the scheme. Returns empty string
#                             if the input dictionary is empty, does not contain any classes from the scheme,
#                             or if all classes in the scheme have occurrence of 0
#

def getMostCommonClass(nearest_neighbours_classes):
    if nearest_neighbours_classes == {} or all(value == 0 for value in nearest_neighbours_classes.values()):
        return ''

    else:
        winner = max(nearest_neighbours_classes, key=nearest_neighbours_classes.get)

        return winner


# In this function I expect you to implement the kNN classifier. You are free to define any number of helper functions
# you need for this! You need to use all of the other functions in the part of the template above.
#
# INPUT:  training_data       : a list of lists that was read from the training data csv (see parse_arguments function)
#         k                   : the value of k neighbours
#         measure_func        : the function to be invoked to calculate similarity/distance (any of the above)
#         similarity_flag     : a boolean value stating that the measure above used to produce the values is a distance
#                             (False) or a similarity (True)
#         data_to_classify    : a list of lists that was read from the data to classify csv;
#                             this data is NOT be used for training the classifier, but for running and testing it
#                             (see parse_arguments function)
#     most_common_class_func  : the function to be invoked to find the most common class among the neighbours
#                             (by default, it is the one from above)
# get_neighbour_classes_func  : the function to be invoked to find the classes of nearest neighbours
#                             (by default, it is the one from above)
#         read_func           : the function to be invoked to find to read and resize images
#                             (by default, it is the one from above)
#  OUTPUT: classified_data    : a list of lists which expands the data_to_classify with the results on how your
#                             classifier has classified a given image. In case no classification can be performed due
#                             to absence of training_data or data_to_classify, it only contains the header list.


def kNN(training_data, k, measure_func, similarity_flag, data_to_classify,
        most_common_class_func=getMostCommonClass, get_neighbour_classes_func=getClassesOfKNearestNeighbours,
        read_func=readAndResize):
    # This sets the header list
    classified_data = [['Path', 'ActualClass', 'PredictedClass']]
    # Have fun!
    measures_classes = []
    data_to_classify_no_header = data_to_classify[1:]
    predicted = False
    validateDataFormat(data_to_classify, predicted)
    training_data_no_header = training_data[1:]
    for image1 in data_to_classify_no_header:
        resized_im1 = read_func(image1[0])
        im1 = resized_im1.flatten()
        
        for image2 in training_data_no_header:
            resized_im2 = read_func(image2[0])
            im2 = resized_im2.flatten()

            #for cla in classification_scheme:
            measures_classes.append([measure_func(im1,im2),image2[1]])
        #print(measures_classes)
        nearest_neighbours_classes = get_neighbour_classes_func(measures_classes, k, similarity_flag)
        predicted_value = most_common_class_func(nearest_neighbours_classes)
        
        image1.append(predicted_value)
        classified_data.append(image1)
        predicted = True
        validateDataFormat(classified_data, predicted)

            
            
    
    return classified_data


##########################################################################################
# Do not modify things below this line - it's mostly reading and writing #
# Be aware that error handling below is...limited.                                       #
##########################################################################################


# This function reads the necessary arguments (see parse_arguments function), and based on them executes
# the kNN classifier. If the "unseen" mode is on, the results are written to a file.

def main():
    opts = parseArguments()
    if not opts:
        exit(1)
    print(f'Reading data from {opts["training_data"]} and {opts["data_to_classify"]}')
    training_data = readCSVFile(opts['training_data'])
    data_to_classify = readCSVFile(opts['data_to_classify'])
    unseen = opts['mode']
    print('Running kNN')
    print(opts['simflag'])
    result = kNN(training_data, opts['k'], eval(opts['measure']), opts['simflag'], data_to_classify,
                 eval(opts['mcc']), eval(opts['gnc']), eval(opts['rrf']))
    if unseen:
        path = os.path.dirname(os.path.realpath(opts['data_to_classify']))
        out = f'{path}/{student_id}_classified_data.csv'
        print(f'Writing data to {out}')
        writeCSVFile(out, result)


# Straightforward function to read the data contained in the file "filename"
def readCSVFile(filename):
    lines = []
    with open(filename, newline='') as infile:
        reader = csv.reader(infile)
        for line in reader:
            lines.append(line)
    return lines


# Straightforward function to write the data contained in "lines" to a file "filename"
def writeCSVFile(filename, lines):
    with open(filename, 'w', newline='') as outfile:
        writer = csv.writer(outfile)
        writer.writerows(lines)


# This function simply parses the arguments passed to main. It looks for the following:
#       -k              : the value of k neighbours
#                         (needed in Tasks 1, 2, 3 and 5)
#       -f              : the number of folds to be used for cross-validation
#                         (needed in Task 3)
#       -measure        : function to compute a given similarity/distance measure
#       -simflag        : flag telling us whether the above measure is a distance (False) or similarity (True)
#       -u              : flag for how to understand the data. If -u is used, it means data is "unseen" and
#                         the classification will be written to the file. If -u is not used, it means the data is
#                         for training purposes and no writing to files will happen.
#                         (needed in Tasks 1, 3 and 5)
#       training_data   : csv file to be used for training the classifier, contains two columns: "Path" that denotes
#                         the path to a given image file, and "Class" that gives the true class of the image
#                         according to the classification scheme defined at the start of this file.
#                         (needed in Tasks 1, 2, 3 and 5)
#       data_to_classify: csv file formatted the same way as training_data; it will NOT be used for training
#                         the classifier, but for running and testing it
#                         (needed in Tasks 1, 2, 3 and 5)
#       mcc, gnc, rrf, vf,cf,sf,al
#                       : staff variables, do not use
#
def parseArguments():
    parser = argparse.ArgumentParser(description='Processes files ')
    parser.add_argument('-k', type=int)
    parser.add_argument('-f', type=int)
    parser.add_argument('-m', '--measure')
    parser.add_argument('-s', '--simflag', type=lambda x:bool(distutils.util.strtobool(x)))
    parser.add_argument('-u', '--unseen', action='store_true')
    parser.add_argument('-train', type=str)
    parser.add_argument('-test', type=str)
    parser.add_argument('-classified', type=str)
    parser.add_argument('-mcc', default="getMostCommonClass")
    parser.add_argument('-gnc', default="getClassesOfKNearestNeighbours")
    parser.add_argument('-rrf', default="readAndResize")
    parser.add_argument('-cf', default="confusionMatrix")
    parser.add_argument('-sf', default="splitDataForCrossValidation")
    parser.add_argument('-al', default="Task_1_5.kNN")
    params = parser.parse_args()

    opt = {'k': params.k,
           'f': params.f,
           'measure': params.measure,
           'simflag': params.simflag,
           'training_data': params.train,
           'data_to_classify': params.test,
           'classified_data': params.classified,
           'mode': params.unseen,
           'mcc': params.mcc,
           'gnc': params.gnc,
           'rrf': params.rrf,
           'cf': params.cf,
           'sf': params.sf,
           'al': params.al
           }
    return opt


if __name__ == '__main__':
    main()
