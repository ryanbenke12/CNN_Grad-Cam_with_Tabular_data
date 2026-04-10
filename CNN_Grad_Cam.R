##CNN and Grad-CAM processing of restructured weather data

#Specify the directory. Ensure that all 12 tensor files, "Traits_file.txt", and "Source_file.R" are in this directory
directory <- "/your/directory"

#This source file contains the code to perform the cross-validation, generate Grad-CAM heat maps, and test how feature vectors affect prediction performance
source(paste0(directory, "/", "Source_file.R"))

#Specify the number of folds for the cross validation.
folds <- 5

#Specify how man times to replicate the analysis.
replicates <- 3

######################################################
##Cross-Validation, Grad-CAM, and Feature Evaluation##
######################################################
#This function will generate two files: "heatmaps.rds" and "predictions.csv".
#Heat maps can be accessed using heat_maps <- readRDS(past0(directory,"/", "heatmaps.rds)) and are stored in a nested list: [[replicate]][[fold]][[sample]].
CNN_function(directory = directory, folds = folds, replicates = replicates)
