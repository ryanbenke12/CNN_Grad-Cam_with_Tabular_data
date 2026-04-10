##Cross-validation, Grad-CAM, and Feature Evaluation Function
CNN_function <- function(directory, folds, replicates){
  library(tidyverse)
  library(tensorflow)
  library(keras)
  library(magick)
  library(viridis)
  library(lime)
  library(torch)
  library(imager)
  library(raster)
  library(reshape2)
  library(abind)
  
  #Load data and generate tensor
  tensor_files <- sort(list.files(path = directory, pattern = "Tensor_.*\\.Rdata$", full.names = TRUE))
  chunks <- lapply(tensor_files, function(f) {
    load(f)
    chunk
  })
  tensor <- do.call(abind, c(chunks, along = 1))
  
  #Trim tensor to desired channels and add masks
  needed_channels <- c(1,2,3,4,10,11)
  array_with_needed_channels <- tensor[, , ,needed_channels]
  masking_channel <- matrix(100, nrow = 218, ncol = 218)
  masking_channel[lower.tri(masking_channel)] <- 90
  array_masking_channel <- array(rep(masking_channel, each = 411), dim = c(411, 218, 218))
  array_with_needed_channels <- abind(array_with_needed_channels, array_masking_channel, along = 4)
  environments <- dimnames(array_with_needed_channels)[[1]]
  
  #Load trait data for labels
  trait_data <- read_delim(paste0(directory, "/", "Traits_file.txt"), delim = "\t", col_names = TRUE)
  
  trait_summary <- trait_data %>%
    group_by(env_code) %>%
    summarise(GY = mean(GY, na.rm = TRUE))
  
  Grain_Yields <- trait_summary$GY
  
  #Initialize storage for replication results
  heatmaps_by_replicate <- list()
  predictions_by_replicate <- list()
  
  for(r in 1:replicates) {
    number_of_environments <- length(environments)
    randomized_numbers <- sample(1:number_of_environments)
    subsets <- split(randomized_numbers, cut(seq_along(randomized_numbers), folds, labels = FALSE))
    
    #Initialize storage for fold results
    predictions <- list()
    heatmaps <- list()
    
    #Cross Validation
    for(i in 1:folds) {
      #Generate the specific numbers for sub-setting the training and testing sets
      training_subset <- unlist(subsets[-i])
      testing_subset <- unlist(subsets[i])
      
      #Divide the tensor and labels associated with training and testing
      training_tensors <- array_with_needed_channels[training_subset, , ,]
      training_labels <- Grain_Yields[training_subset]
      testing_tensors <- array_with_needed_channels[testing_subset, , ,]
      testing_labels <- Grain_Yields[testing_subset]
      
      #Normalize the data within each channel of both the training and testing tensors to the mean and standard deviation of the training values
      for(c in 1:length(needed_channels)) {
        training_channel <- training_tensors[, , , c]
        testing_channel <- testing_tensors[, , , c]
        
        training_mean <- mean(training_channel, na.rm = TRUE)
        training_sd <- sd(training_channel, na.rm = TRUE)
        
        training_tensors[, , , c] <- (training_channel - training_mean) / training_sd
        testing_tensors[, , , c] <- (testing_channel - training_mean) / training_sd
      }
      
      #Replace the missing day ranges with a value well outside the data range
      training_tensors[is.na(training_tensors)] <- 70
      testing_tensors[is.na(testing_tensors)] <- 70
      
      #Stopping metric to avoid over training
      early_stopping <- callback_early_stopping(monitor = "val_loss", patience = 15, restore_best_weights = TRUE)
      
      #Model set up and training
      model <- keras_model_sequential() %>%
        layer_conv_2d(filters = 64, kernel_size = c(3, 3), activation = 'relu', input_shape = dim(array_with_needed_channels)[2:4]) %>%
        layer_max_pooling_2d(pool_size = c(2, 2)) %>%
        layer_conv_2d(filters = 128, kernel_size = c(3, 3), activation = 'relu') %>%
        layer_max_pooling_2d(pool_size = c(2, 2)) %>%
        layer_conv_2d(filters = 256, kernel_size = c(3, 3), activation = 'relu') %>%
        layer_max_pooling_2d(pool_size = c(2, 2)) %>%
        layer_conv_2d(filters = 256, kernel_size = c(3, 3), activation = 'relu') %>%
        layer_max_pooling_2d(pool_size = c(2, 2)) %>%
        layer_flatten() %>%
        layer_dense(128, activation = 'relu') %>%
        layer_dense(units = 1, activation = 'linear')
      
      model %>% compile(
        optimizer = optimizer_adam(learning_rate = 0.001),
        loss = 'mean_squared_error',
        metrics = c('mean_absolute_error'))
      
      model %>% fit(
        training_tensors, training_labels,
        epochs = 150,
        verbose = 1,
        validation_data = list(testing_tensors, testing_labels), 
        callbacks = list(early_stopping))
      
      #Pull the environment IDs associated with the testing subset
      testing_environment_subset <- environments[testing_subset]
      
      #Extract the layer names from the model and acquire the name of the last convolution layer
      layer_names <- sapply(model$layers, function(layer) layer$name)
      last_conv_layer_name <- tail(layer_names[grepl("conv2d", layer_names)], 1)
      
      #Set up a new model that pulls the outputs of the last convolution layer and the prediction output 
      grad_model <- keras_model(model$inputs, c(model$get_layer(last_conv_layer_name)$output, model$output))
      
      #Create a list to store the heat maps associated with each fold
      fold_heatmaps <- list()
      upper_predictions <- c()
      lower_predictions <- c()
      
      #For loop for running Grad-CAM and generating a heat map for every environment in the subset
      for(e in 1:length(testing_environment_subset)) {
        active_testing_tensor <- testing_tensors[e, , ,]
        active_testing_tensor <- array_reshape(active_testing_tensor, dim = c(1, dim(active_testing_tensor)))
        
        #Obtain the gradients associated with the last convolution layer and predictions
        with(
          tf$GradientTape() %as% tape,
          {
            c(last_conv_layer_output, preds) %<-% grad_model(active_testing_tensor)
            class_channel <- preds
          }
        )
        gradients <- tape$gradient(class_channel, last_conv_layer_output)
        
        
        #Pool the gradients and multiply by the last convolution layer output
        pooled_gradients <- k_mean(gradients, axis = c(1, 2, 3))
        last_conv_layer_output <- last_conv_layer_output[1, , , ]
        last_conv_layer_output <- as.array(last_conv_layer_output)
        pooled_gradients <- as.array(pooled_gradients)
        
        for(ch in 1:dim(last_conv_layer_output)[3]) {
          last_conv_layer_output[, , ch] <- last_conv_layer_output[, , ch] * pooled_gradients[ch]
        }
        
        #Generate a matrix heat map associated with the environment
        heatmap <- apply(last_conv_layer_output, c(1,2), mean)
        heatmap <- pmax(heatmap, 0)
        heatmap <- heatmap / max(heatmap)
        
        #Size heat map to the dimensions of the tensor used in prediction
        rastered_heatmap <- raster(heatmap)
        extent(rastered_heatmap) <- extent(c(-180, 180, -90, 90))
        sample_raster <- raster(nrow = dim(active_testing_tensor)[2], ncol = dim(active_testing_tensor)[3])
        sample_raster <- resample(rastered_heatmap, sample_raster)
        active_tensor_heatmap <- as.matrix(sample_raster)
        
        fold_heatmaps[[e]] <- list(Environment = testing_environment_subset[e], Heatmap = active_tensor_heatmap)
        
        #Set up percentage of feature vectors to be altered in the active tensor based on the most important feature vectors identified by Grad-CAM
        percentages <- c(0.01,seq(0.05,1,by = 0.05))
        
        #Lists to store predictions after altering feature vectors
        active_testing_tensor_upper_list <- list()
        active_testing_tensor_lower_list <- list()
        
        #Retain only feature vectors from the heat map that pass percentage threshold and make prediction on new tensors
        for(p in percentages) {
          active_tensor_heatmap_upper_threshold <- quantile(as.vector(active_tensor_heatmap), (1-p))
          active_tensor_heatmap_lower_threshold <- quantile(as.vector(active_tensor_heatmap), p)
          
          active_tensor_heatmap_melted <- melt(active_tensor_heatmap)
          colnames(active_tensor_heatmap_melted) <- c("Day 2", "Day 1", "Value")
          active_tensor_heatmap_upper_values <- active_tensor_heatmap_melted %>%
            filter(`Day 1` >= `Day 2`) %>%
            mutate(Value = ifelse(Value >= active_tensor_heatmap_upper_threshold, Value, 0))
          active_tensor_heatmap_lower_values <- active_tensor_heatmap_melted %>%
            filter(`Day 1` >= `Day 2`) %>%
            mutate(Value = ifelse(Value <= active_tensor_heatmap_lower_threshold, Value, 0))
          
          remade_active_heatmap_upper_values <- xtabs(Value ~ `Day 2`+ `Day 1` , data = active_tensor_heatmap_upper_values)
          remade_active_heatmap_upper_values[remade_active_heatmap_upper_values == 0] <- NA
          remade_active_heatmap_lower_values <- xtabs(Value ~ `Day 2`+ `Day 1` , data = active_tensor_heatmap_lower_values)
          remade_active_heatmap_lower_values[remade_active_heatmap_lower_values == 0] <- NA
          
          #For the active tensor, drop the highest or least important feature vectors to 0 (the mean)
          active_testing_tensor_upper_test <- testing_tensors[e, , ,]
          active_testing_tensor_lower_test <- testing_tensors[e, , ,]
          
          for(ul in 1:length(needed_channels)) {
            active_testing_tensor_upper_test[, , ul][!is.na(remade_active_heatmap_upper_values)] <- 0
            active_testing_tensor_lower_test[, , ul][!is.na(remade_active_heatmap_lower_values)] <- 0
          }
          
          active_testing_tensor_upper_list[[length(active_testing_tensor_upper_list) + 1]] <- active_testing_tensor_upper_test
          active_testing_tensor_lower_list[[length(active_testing_tensor_lower_list) + 1]] <- active_testing_tensor_lower_test
          
        }
        
        active_testing_tensor_upper_combined <- abind(active_testing_tensor_upper_list, along = 0)
        active_testing_tensor_lower_combined <- abind(active_testing_tensor_lower_list, along = 0)
        
        upper_predictions[[e]] <- model %>% predict(active_testing_tensor_upper_combined)
        lower_predictions[[e]] <- model %>% predict(active_testing_tensor_lower_combined)
    
        #Predicted values for the original set of tensors
        subset_predictions <- model %>% predict(testing_tensors)
        #Predicted values for the tensors with the most important features vectors dropped to zero
        upper_predictions_vector <- unlist(upper_predictions)
        #Predicted values for the tensors with the least important features vectors dropped to zero
        lower_predictions_vector <- unlist(lower_predictions)
      }
      #Set up a data frame with all the predictions and observed values
      predictions[[i]] <- data.frame(Environment = rep(testing_environment_subset, each = length(percentages)), Predicted_Values = rep(as.numeric(subset_predictions), each = length(percentages)), Observed_Values = rep(testing_labels, each = length(percentages)), Predicted_Values_Upper_Dropped = as.numeric(upper_predictions_vector), Predicted_Values_Lower_Dropped = as.numeric(lower_predictions_vector), Percentage_altered = rep(percentages, times= length(testing_environment_subset)))
      
      #Store the heat maps
      heatmaps[[i]] <- fold_heatmaps
    }
    
    #Combine the data from all folds 
    heatmaps_by_replicate[[r]] <- heatmaps
    predictions_by_replicate[[r]] <- bind_rows(predictions) %>%
      mutate(Replicate = r)
  }
  
  all_heatmaps_GY <- heatmaps_by_replicate
  all_predictions_GY <- bind_rows(predictions_by_replicate)
  
  saveRDS(all_heatmaps_GY, paste0(directory, "/", "heatmaps.rds"))
  write_delim(all_predictions_GY, paste0(directory, "/", "predictions.csv"), delim = ",", col_names = TRUE)
}
