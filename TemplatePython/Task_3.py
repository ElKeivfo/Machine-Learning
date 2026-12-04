# In this file please complete the following task:
#
# Task 3 [6] Cross validation
#
# Evaluate your classifiers using the k-fold cross-validation technique covered in the lectures (use the training
# data only). Output their average precisions, recalls, F-measures and accuracies. You need to implement the
# validation yourself. Remember that folds need to be of roughly equal size. The template contains a range of
# functions you need to implement for this task.

import os
import Task_1_5
import Task_2
import Dummy
from Task_1_5 import computeMeasure1,computeMeasure2,computeMeasure3,selfComputeMeasure1,selfComputeMeasure2
import numpy as np


# This function takes the data for cross evaluation and returns training_data a list of lists s.t. the first element
# is the round number, second is the training data for that round, and third is the testing data for that round
#
# INPUT: training_data      : a list of lists that was read from the training data csv (see parse_arguments function)
#        f                  : the number of folds to split the data into (which is also same as # of rounds)
# OUTPUT: folds             : a list of lists s.t. the first element is the round number, second is the training data
#                             for that round, and third is the testing data for that round

def splitDataForCrossValidation(training_data, f):
    split = []
    training_data = training_data[1:]
    
    l = [training_data[start::f] for start in range(f)]
    #print(l)
    for i in range(0,f):
        #print("split",i)
        #print(l[i])
        #print(split)
##        for ele in l[i]:
##            print(ele)
        split.append(l[i])
   ## print(split[1])
        
    folds = []
    
    for i in range(0,f):
        
        testing = []
        #print("split")
        #print(split)
        
        #print("training")
        #print(training)
        #print('testing')
        training = split[i]
        t1 = split[:i]
        t2 = split[i+1:]
        testing = t1+t2
        #print(1,split[1+1:]+split[:1])
        #testing.append(split[:i])
        #testing.append(split[i+1:])
        #testing = split[:i]+split[i+1:]
        #print("testing")
        #print(testing)
        
        rounds = i+1
        folds.append([rounds,training,testing])
    #print(folds[0])
        
        
            
    
    
        
    return folds


# In this function, please implement validation of the data that is produced by the cross evaluation function PRIOR to
# the addition of rows with the average meaasures.
#
# INPUT:  data              : a list of lists that was produced by the crossEvaluateKNN function
#         f                 : number of folds to validate against
#
# OUTPUT: boolean value     : True if the data contains the header ["Path", "ActualClass", "PredictedClass","FoldNumber"]
#                             (there can be more column names, but at least these four at the start must be present)
#                             AND the values in the "Path" column (if there are any) are file paths
#                             AND the values in the "ActualClass" and "PredictedClass" columns
#                             (if there are any) are classes from the scheme
#                             AND the values in the "FoldNumber" column are integers in [0,f) range
#                             AND there are as many Path entries as ActualClass and PredictedClass and FoldNumber entries
#                             AND the number of entries per each integer in [0,f) range for FoldNumber are approximately
#                             the same (they can differ by at most 1)
#
#                             False otherwise

def validateDataFormat(data, f):
    formatCorrect = True
    if set(["Path", "ActualClass", "PredictedClass","FoldNumber"]).issubset(data[0]):
        
        if (set(["Path"]).issubset(data[0]) and set(["ActualClass"]).issubset(data[0]) and set(["PredictedClass"]).issubset(data[0])) and FoldNumber in range(0,f):
                       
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
                            
                if act_count == path_count == pre_count == f:
                    formatCorrect = True

           
        
    else:
        formatCorrect = False

    return formatCorrect


# This function takes the classified data from each cross validation round and calculates the average precision, recall,
# accuracy and f-measure for them.
# Invoke either the Task 2 evaluation function or the dummy function here, do not code from scratch!
#
# INPUT: classified_data_list
#                           : a tuple consisting of the classified data computed for each cross validation round
#        evaluation_func    : the function to be invoked for the evaluation (by default, it is the one from
#                             Task_2, but you can use dummy)
# OUTPUT: avg_precision, avg_recall, avg_f_measure, avg_accuracy
#                           : average evaluation measures. You are expected to evaluate every classified data in the
#                             tuple and average out these values in the usual way.

def evaluateCrossValidation(classified_data_list, evaluation_func=Task_2.evaluateKNN):
    avg_precision = float(0)
    avg_recall = float(0)
    avg_f_measure = float(0)
    avg_accuracy = float(0)
    # There are multiple ways to count average measures during cross-validation. For the purpose of this portfolio,
    # it's fine to just compute the values for each round and average them out in the usual way.
    
    
    
    avg_precision,avg_recall,avg_f_measure,avg_accuracy = evaluation_func(classified_data_list)
        
    
        
        

    return avg_precision, avg_recall, avg_f_measure, avg_accuracy


# In this task you are expected to perform cross-validation where f defines the number of folds to consider.
# "processed" holds the information from training data along with the following information: for each image,
# stated the id of the fold it landed in, and the predicted class it was assigned once it was chosen for testing data.
# After everything is done, we add the average measures at the end. The writing to csv is done in a different function.
# You are expected to invoke the Task 1 kNN classifier or the dummy classifier here, do not implement these things
# from scratch!
#
# INPUT: training_data      : a list of lists that was read from the training data csv (see parse_arguments function)
#        k                  : the value of k neighbours, to be passed to the kNN classifier
#        measure_func       : the function to be invoked to calculate similarity/distance
#        similarity_flag    : a boolean value stating that the measure above used to produce the values is a distance
#                             (False) or a similarity (True)
#        knn_func           : the function to be invoked for the classification (by default, it is the one from
#                             Task_1_5, but you can use dummy)
#        split_func         : the function used to split data for cross validation (by default, it is the one above)
#        f                  : number of folds to use in cross validation
# OUTPUT: processed+r       : a list of lists which expands the training_data with columns stating the fold number to
#                             which a given image was assigned and the predicted class for that image; and with rows
#                             that contain the average evaluation measures
# Again, please remember to have a look at the Dummy file!
def crossEvaluateKNN(training_data, k, measure_func, similarity_flag, f, knn_func=Task_1_5.kNN,
                     split_func=splitDataForCrossValidation):
    # This adds the header
    processed = [['Path', 'ActualClass', 'PredictedClass', 'FoldNumber']]
    
    avg_precision = -1.0;
    avg_recall = -1.0;
    avg_fMeasure = -1.0;
    avg_accuracy = -1.0;

    avg_precision = 0;
    avg_recall = 0;
    avg_fMeasure = 0;
    avg_accuracy = 0;


    # Have fun with the computations!
    split = split_func(training_data, f)
    classi = []
    for cdl in split:
##        print(cdl)
##        for dat,dat2 in cdl[1],cdl[2]:#training
##            print(dat)
        
        training = cdl[1]S
        data_to_classify = cdl[2]
        #print('trqining')
        #print(training)
        #print('data to classify')
        #print(data_to_classify)
        classified = knn_func(training, k, measure_func, similarity_flag, data_to_classify[0])
        classi.append(classified)
        
        #print("classifies")
        
##        print(classified[-1])
        p, r, f, a = evaluateCrossValidation(classified, evaluation_func=Dummy.dummyEvaluateKNN)

        avg_precision += p
        avg_recall += r
        avg_fMeasure += f
        avg_accuracy += a
##
##
##    
    avg_precision = avg_precision / f
    avg_recall = avg_recall  / f
    avg_fMeasure = avg_fMeasure  / f
    avg_accuracy = avg_accuracy / f
##    #data = validateDataFormat(knn_func, f)
    #print(data)
    for td in range(1,len(classi)-1):
        print(classi[td])
        processed.append([training_data[td][0],training_data[td][1],classi[td],f])
##    

    # The measures are now added to the end:
    h = ['avg_precision', 'avg_recall', 'avg_f_measure', 'avg_accuracy']
    v = [avg_precision, avg_recall, avg_fMeasure, avg_accuracy]
    r = [[h[i], v[i]] for i in range(len(h))]

    return processed + r


##########################################################################################
# You should not need to modify things below this line - it's mostly reading and writing #
# Be aware that error handling below is...limited.                                       #
##########################################################################################


# This function reads the necessary arguments (see parse_arguments function in Task_1_5),
# and based on them evaluates the kNN classifier using the cross-validation technique. The results
# are written into an appropriate csv file.
def main():
    opts = Task_1_5.parseArguments()
    if not opts:
        exit(1)
    print(f'Reading data from {opts["training_data"]}')
    training_data = Task_1_5.readCSVFile(opts['training_data'])
    print('Evaluating kNN')
    result = crossEvaluateKNN(training_data, opts['k'], eval(opts['measure']), opts['simflag'], opts['f'],
                              eval(opts['al']), eval(opts['sf']))
    path = os.path.dirname(os.path.realpath(opts['training_data']))
    out = f'{path}/{Task_1_5.student_id}_cross_validation.csv'
    print(f'Writing data to {out}')
    Task_1_5.writeCSVFile(out, result)


if __name__ == '__main__':
    main()
