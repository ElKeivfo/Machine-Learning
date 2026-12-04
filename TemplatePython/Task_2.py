# In this file please complete the following task:
#
# Task 2 [4] Basic evaluation
#
# Evaluate your classifiers. On your own, implement a method that will create a confusion matrix based on the
# provided classified data. Then implement methods that will output precision, recall, F-measure, and accuracy of
# your classifier based on your confusion matrix. Use macro-averaging approach and be mindful of edge cases. The
# template contains a range of functions you need to implement for this task.
#
# You are expected to rely on solutions from Task_1_5 here!

import Task_1_5
import Dummy
import numpy as np

# This function computes the confusion matrix based on the provided data.
#
# INPUT: classified_data   : a list of lists containing paths to images, actual classes and predicted classes.
#                            Please refer to Task 1 for precise format description.
# OUTPUT: confusion_matrix : the confusion matrix computed based on the classified_data. The order of elements needs
#                            to be the same as  in the classification scheme. The columns correspond to actual classes
#                            and rows to predicted classes. In other words, confusion_matrix[0] should be understood
#                            as the row of values predicted as Female, and [row[0] for row in confusion_matrix] as the
#                            column of values that were actually Female

def confusionMatrix(classified_data):
    confusion_matrix = []
    confusion_matrix = np.zeros((len(Task_1_5.classification_scheme),len(Task_1_5.classification_scheme)))
    
    for rec in classified_data:
        img = rec[0]
        act = rec[1]
        pred = rec[2]


        for pred_cla in Task_1_5.classification_scheme:
            for act_cla in Task_1_5.classification_scheme:
                if pred == pred_cla and act == act_cla:
                    row = Task_1_5.classification_scheme.index(pred_cla)
                    col = Task_1_5.classification_scheme.index(act_cla)
                    
                    confusion_matrix[row][col] += 1
                
    
    return confusion_matrix


# These functions compute per-class true positives and false positives/negatives based on the provided confusion matrix.
#
# INPUT: confusion_matrix : the confusion matrix computed based on the classified_data. The order of elements is
#                           the same as  in the classification scheme. The columns correspond to actual classes
#                           and rows to predicted classes.
# OUTPUT: a list of appropriate true positive, false positive or false
#         negative values per a given class, in the same order as in the classification scheme. For example, tps[1]
#         corresponds for TPs for Male class.


def computeTPs(confusion_matrix):
    tps = []
    
    for i in range(0,len(Task_1_5.classification_scheme)):
                   tps.append(confusion_matrix[i][i])
                                   
    return tps


def computeFPs(confusion_matrix):
    fps = []
    
    #predicted as female but not female(actual is not female)
    for i in range(0,len(Task_1_5.classification_scheme)):
        TOTAL = (sum(confusion_matrix[i])) - confusion_matrix[i][i]
        fps.append(TOTAL)

    
                                 
    return fps


def computeFNs(confusion_matrix):
    
    #predicted not female and actual is female
    
    fns = []
    array_confusion_matrix = np.array(confusion_matrix)
    act_true = np.sum(array_confusion_matrix,axis=0).tolist()

    for i in range(0,len(Task_1_5.classification_scheme)):
        fns.append(act_true[i] - confusion_matrix[i][i])

                                 
    return fns


# These functions compute the evaluation measures based on the provided values. Not all measures use of all the values.
#
# INPUT: tps, fps, fns, data_size
#                       : the per-class true positives, false positive and negatives, and size of the classified data.
# OUTPUT: appropriate evaluation measures created using the macro-average approach.

def computeMacroPrecision(tps, fps, fns, data_size):
    precision = float(0)
    for cla in range(0,len(Task_1_5.classification_scheme)):
    

        precision_each = tps[cla] / (tps[cla]+fps[cla])
        
        precision += precision_each
        
    
        

    return precision/len(Task_1_5.classification_scheme)


def computeMacroRecall(tps, fps, fns, data_size):
    recall = float(0)
    for cla in range(0,len(Task_1_5.classification_scheme)):

        recall_each = tps[cla] / (tps[cla]+fns[cla])
        recall += recall_each

    
    return recall/len(Task_1_5.classification_scheme)


def computeMacroFMeasure(tps, fps, fns, data_size):
    f_measure = float(0)
    for cla in range(0,len(Task_1_5.classification_scheme)):
        recall = tps[cla] / (tps[cla]+fns[cla])
        precision = tps[cla] / (tps[cla]+fps[cla])

        f_measure_each = (2*precision*recall)/(precision+recall)
        f_measure += f_measure_each 
    
    
    return f_measure/len(Task_1_5.classification_scheme)


def computeAccuracy(tps, fps, fns, data_size):
    accuracy = float(0)
    for cla in range(0,len(Task_1_5.classification_scheme)):

        accuracy_each = (tps[cla]+(((data_size - tps[cla]) - fps[cla]) - fns[cla]))/ data_size
        accuracy += accuracy_each
    
    return accuracy/len(Task_1_5.classification_scheme)


# In this function you are expected to compute precision, recall, f-measure and accuracy of your classifier using
# the macro average approach.

# INPUT: classified_data   : a list of lists containing paths to images, actual classes and predicted classes.
#                            Please refer to Task 1 for precise format description.
#       confusion_func     : function to be invoked to compute the confusion matrix
#
# OUTPUT: computed measures
def evaluateKNN(classified_data, confusion_func=confusionMatrix):
    precision = float(0)
    recall = float(0)
    f_measure = float(0)
    accuracy = float(0)
    # Have fun with the computations!
    

    confusionMatrix = confusion_func(classified_data)
    
    tps = computeTPs(confusionMatrix)
    
    fps = computeFPs(confusionMatrix)
    
    fns = computeFNs(confusionMatrix)
    
    
    data_size = len(classified_data)-1

    precision = computeMacroPrecision(tps, fps, fns, data_size)
    recall = computeMacroRecall(tps, fps, fns, data_size)
    f_measure = computeMacroFMeasure(tps, fps, fns, data_size)
    accuracy = computeAccuracy(tps, fps, fns, data_size)
    
        
        
       
    

    # once ready, we return the values
    return precision, recall, f_measure, accuracy


##########################################################################################
# You should not need to modify things below this line - it's mostly reading and writing #
# Be aware that error handling below is...limited.                                       #
##########################################################################################


# This function reads the necessary arguments (see parse_arguments function in Task_1_5),
# and based on them evaluates the kNN classifier.
def main():
    opts = Task_1_5.parseArguments()
    if not opts:
        exit(1)
    print(f'Reading data from {opts["classified_data"]}')
    classified_data = Task_1_5.readCSVFile(opts['classified_data'])
    print('Evaluating kNN')
    result = evaluateKNN(classified_data, eval(opts['cf']))
    print('Result: precision {}; recall {}; f-measure {}; accuracy {}'.format(*result))


if __name__ == '__main__':
    main()
