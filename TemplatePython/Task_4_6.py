# In this file please complete the following tasks:
#
# Task 4 [3] The curse of k
#
# Independent inquiry time! Picking the right number of neighbours k in the kNN approach is tricky. Find a way you
# could approach this more rigorously. In comments, state the name of the approach you could use, and provide a
# reference to it. The reference needs to be to a handbook or peer-reviewed publication; a link to an online tutorial
# will not be accepted. Ensure that your resources are respectable and are not e.g., predatory journals.
#
#   Instead of the KNN approach, one could use a New Locally Adaptive K-nearest Neighbout Algorithm Based on Discrimination
#   class (DC-LAKNN) to improve classification performance. This uses not only the majority but also the second majority class with the nearest neighbours to
#   to the query data. The discrimination is either the majority or second majority class and the value of k will be
#   is the ratio of number of discrimiantion classes to the number of K-nearest and the distance of the local mean and the query. 
#
#
#
#   Reference : Pan, Z., Wang, Y. and Pan, Y. (2020). A New Locally Adaptive K-nearest Neighbor Algorithm Based on Discrimination Class.
#               Knowledge-Based Systems, 204(106185), pp.1–13. doi:https://doi.org/10.1016/j.knosys.2020.106185.
#
#   Permalink : https://librarysearch.cardiff.ac.uk/permalink/44WHELF_CAR/b7291a/cdi_proquest_journals_2453912992
#








# Task 6 [3] I can do better!
#
# Independent inquiry time! There are much better approaches out there for image classification. Your task is to find
# one, and using the comment section of your project, do the following: •	State the name of the approach •
# Provide a permalink to a resource in the Cardiff University library that describes the approach •	Briefly explain
# how the approach you found is better than kNN in image classification (2-3 sentences is enough).
#
#   Performance and accuracy are 2 important features of a classifier and is not present in the
#   KNN algorithm due to slow computation when a large sample size is sed and it heavily depending on the arbitray
#   random variable of K. Using a combination of FAST, Convolutional Nueral Networks(CNN) and has proven to give
#   a higher precision and recall from the research article by (Kala et al., 2022). FAST CNN achieves a high performance
#   while Naive Bayes executes the accurate yet simple classification without an iterative procedure like in KNN. 
#
#
#   Reference : Kala, K., Padmasini, N., Kapali, B.S.C. and Kuppusamy, P.G. (2022).
#               A new framework for object detection using fastcnn- Naïve Bayes classifier for remote sensing image extraction.
#               Earth Science Informatics, 15(3), pp.1779–1787.
#               doi:https://doi.org/10.1007/s12145-022-00834-3.
#
#   Permalink : https://librarysearch.cardiff.ac.uk/permalink/44WHELF_CAR/b7291a/cdi_proquest_journals_2704501362
#
#
#
#
#
