# SET WORKING DIRECTORY TO THE DIRECTORY WHERE THIS FILE IS STORED.
rm(list=ls())
#source(here::here("New Code Base", "1.LoadLibraries.R"))
source("1.LoadLibraries.R")


##### TEST OUTBREAK = 2 ######
source("2.LoadRawData-Outbreak2.R")


####### CLASSIFICATION TREE OUTBREAK = 2 #####

rm(list=ls())


test <-read_csv("intermed_class_data/testclass_outbreak2.csv")
train <-read_csv("intermed_class_data/trainclass_smote_outbreak2.csv")
folds <-readRDS("intermed_class_data/folds_class_outbreak2.rds")

FNlosses <- c(seq(1, 10, by=0.1))
cp0 <- -1


# Parameter Tuning
set.seed(4)
results <- data.frame()

for(j in 1:length(FNlosses)){
  fold_precision <- c()
  fold_recall    <- c()
  fold_accuracy  <- c()
  fold_cp <- c() 
  
  for(fold in folds){
    fold_train <- train[-fold, ]
    fold_test  <- train[fold, ]
    
    mod <- rpart(outbreak ~ .,
                 data   = fold_train,
                 method = "class",
                 parms  = list(loss=matrix(c(0,FNlosses[j],1,0), nrow=2)),
                 #weights= ceiling(fold_train$population),
                 cp     = cp0) 
    
    cp_table <- mod$cptable
    opt_cp <- cp_table[which.min(cp_table[,"xerror"]), "CP"]
    pruned <- prune(mod, cp=opt_cp)
    
    preds <- predict(pruned, newdata=fold_test, type="class")
    cm    <- table(Actual=fold_test$outbreak, Predicted=preds)
    
    # precision = TP/(TP + FP)
    fold_precision <- c(fold_precision, cm[2,2]/sum(cm[,2]))
    # recall = TP/(TP + FN)
    fold_recall <- c(fold_recall, cm[2,2]/sum(cm[2,]))
    # accuracy = correct predictions/total
    fold_accuracy <- c(fold_accuracy, sum(diag(cm))/sum(cm))
    fold_cp <- c(fold_cp, opt_cp)   
  }
  
  results <- rbind(results, data.frame(
    FNloss        = FNlosses[j],
    cp            = mean(fold_cp),                
    cp_std        = sd(fold_cp), 
    precision     = mean(fold_precision, na.rm=TRUE),
    precision_std = sd(fold_precision, na.rm=TRUE),
    recall        = mean(fold_recall,    na.rm=TRUE),
    recall_std    = sd(fold_recall,      na.rm=TRUE),
    accuracy      = mean(fold_accuracy,  na.rm=TRUE),
    accuracy_std  = sd(fold_accuracy,    na.rm=TRUE)
  ))
}

print(results)
# First row of results:
# FNloss          cp      cp_std precision precision_std    recall recall_std  accuracy accuracy_std
# 1     1.0 0.011982571 0.009026727 0.8672609    0.03183906 0.9117647 0.06932419 0.8857143   0.03192540

p <- high(precision, df = results) * high(recall) * high(accuracy)
res <- psel(results, p)

# Create the actual convex hull for the full results vector
hull_mat <- as.matrix(results[, c("precision", "recall", "accuracy")])
hull_idx <- convhulln(hull_mat) 

# hull_idx is a dataframe of triangles (surface) that encapsulate all points
# find only the unique values so they all connect
unique_indices <- unique(as.vector(hull_idx))
results_hull <- results[unique_indices, ]

# Take only intersecting points of the data
intersecting_points <- merge(results_hull, res)
res <- intersecting_points[order(intersecting_points$precision), ]


# score func
score_pareto <- function(prec, rec, acc, precsd, recsd, accsd) {
  beta = 2
  w1 = 0.5
  w2 = 0.3
  w3 = 0.2
  f_beta = (1 + beta^2) * (prec * rec) / (beta^2 * prec + rec + 1e-6)
  score = w1 * f_beta + w2 * acc - w3 * (precsd + recsd + accsd)
  return(score)
}

score_ctree <- score_pareto(res$precision, res$recall, res$accuracy, res$precision_std, res$recall_std, res$accuracy_std)
res$score <- score_ctree

print(res)

# FNloss          cp     cp_std precision precision_std    recall recall_std  accuracy accuracy_std     score
# 3    7.3 0.028224259 0.01914670 0.8866364    0.07995889 0.9588235 0.04842780 0.9151261   0.05573455 0.7094439
# 1    4.3 0.020495926 0.02807559 0.8877979    0.06708652 0.9470588 0.05150559 0.9121008   0.05527115 0.7061485
# 2    4.4 0.006535948 0.02066848 0.8929450    0.07462102 0.9411765 0.06200544 0.9121849   0.05999402 0.6998902

lambda <- res$FNloss[which(res$score == max(res$score))]

set.seed(91711)
# set decision tree
ctree_model <- rpart(outbreak ~ ., data = train, method = "class", 
                     parms = list(loss = matrix(c(0, lambda, 1, 0), nrow = 2)))
opt_cp        <- as.numeric(ctree_model$cptable[which.min(ctree_model$cptable[, "xerror"]), "CP"])[1]
ctree_model <- prune(ctree_model, cp = opt_cp)
print(opt_cp)
# 0.02923977

class_tree_optparam <- data.frame(FNloss=lambda, optCP=opt_cp)
print(class_tree_optparam)

# FNloss      optCP
# 1    7.3 0.02923977

# Training Performance

# # eval performance
# pred_dt_train <- predict(ctree_model, newdata = train, type = "class")
# 
# # CONFUSION MATRIX
# 
# ctree_table <- table(Actual = train$outbreak, Predicted = pred_dt_train)
 print("Confusion Matrix on Training Data outbreak = 2 Classification Tree")
# print(ctree_table)
# 
# # Predicted
# # Actual  FALSE TRUE
# # FALSE   153   18
# # TRUE      2  168
# 
# # Calculate Precision, Accuracy, and recall
# TP <- ctree_table[2, 2] # True Positives 
# TN <- ctree_table[1, 1] # True Negatives 
# FP <- ctree_table[1, 2] # False Positives 
# FN <- ctree_table[2, 1] # False Negatives 

# accuracy_tr    <- (TP + TN) / sum(ctree_table) # total accuracy
# recall_tr <- TP / (TP + FN)                    # amount of positives guessed correctly out of all true positives
# precision_tr   <- TP / (TP + FP)               # amount of correct positive predictions


accuracy_tr <- res$accuracy[which(res$score == max(res$score))]
recall_tr <- res$recall[which(res$score == max(res$score))]
precision_tr <- res$precision[which(res$score == max(res$score))]

print(c(accuracy_tr, recall_tr, precision_tr))

# [1] 0.9151261 0.9588235 0.8866364



saveRDS(ctree_model, "results/class_tree_model_outbreak2.rds")
write_csv(class_tree_optparam, "results/class_tree_optparam_outbreak2.csv")
write.csv(c(accuracy_tr, recall_tr, precision_tr), "results/class_tree_train_acc-res-prec-outbreak2.csv", row.names=FALSE)



####### RANDOM FOREST - OUTBREAK = 2 #####

rm(list=ls())


test <-read_csv("intermed_class_data/testclass_outbreak2.csv")
train <-read_csv("intermed_class_data/trainclass_smote_outbreak2.csv")
folds <-readRDS("intermed_class_data/folds_class_outbreak2.rds")


train$outbreak <- as.factor(as.numeric(train$outbreak))
test$outbreak <- as.factor(as.numeric(test$outbreak))


# random forest related
mtrys   <- c(seq(5, 50, by=5))
c_rf <- c(seq(0.2, 0.5, by=0.1))

# Parameter Tuning
set.seed(4)


results_rf <- data.frame()

for(m in mtrys){
  for(c_val in c_rf){
    fold_precision <- c()
    fold_recall <- c()
    fold_accuracy <- c()
    
    for(fold in folds){
      fold_train <- train[-fold, ]
      fold_test  <- train[fold, ]
      
      rf <- randomForest(outbreak ~ .,
                         data   = fold_train,
                         mtry   = m,
                         ntree  = 500,
                         cutoff = c(c_val, 1-c_val))
      
      preds <- predict(rf, newdata = fold_test, type = "class")
      cm <- table(Actual=fold_test$outbreak, Predicted=preds)
      fold_precision <- c(fold_precision, cm[2,2] / sum(cm[,2]))
      fold_recall <- c(fold_recall, cm[2,2] / sum(cm[2,]))
      fold_accuracy <- c(fold_accuracy, sum(diag(cm)) / sum(cm))
    }
    
    results_rf <- rbind(results_rf, data.frame(
      mtry = m,
      cutoff = c_val,
      precision = mean(fold_precision, na.rm=TRUE),
      precision_std = sd(fold_precision, na.rm=TRUE),
      recall = mean(fold_recall, na.rm=TRUE),
      recall_std = sd(fold_recall, na.rm=TRUE),
      accuracy = mean(fold_accuracy, na.rm=TRUE),
      accuracy_std = sd(fold_accuracy, na.rm=TRUE)
    ))
  }
}

print(results_rf)
# First row
# mtry cutoff precision precision_std    recall recall_std  accuracy accuracy_std
# 1     5    0.2 0.9557353    0.05077786 0.8176471 0.05150559 0.8885714   0.02696710

p_rf <- high(precision, df = results_rf) * high(recall) * high(accuracy)
res_rf <- psel(results_rf, p_rf)
print(res_rf)

# mtry cutoff precision precision_std    recall recall_std  accuracy accuracy_std
# 9    15    0.2 0.9815686    0.04067229 0.8647059 0.05580490 0.9238655   0.03409137
# 10   15    0.3 0.9698039    0.05056138 0.9235294 0.06820599 0.9473950   0.05104530
# 12   15    0.5 0.9392484    0.05256969 0.9647059 0.04112976 0.9502521   0.03907297
# 14   20    0.3 0.9698039    0.05056138 0.9235294 0.06820599 0.9473950   0.05104530
# 15   20    0.4 0.9544655    0.04438038 0.9588235 0.04842780 0.9561345   0.03700830
# 17   25    0.2 0.9745833    0.04411554 0.8705882 0.04640063 0.9238655   0.03680293
# 20   25    0.5 0.9389216    0.05332852 0.9647059 0.04960436 0.9503361   0.04338835
# 38   50    0.3 0.9694363    0.04257062 0.9294118 0.06075268 0.9503361   0.04554978

# Create the actual convex hull for the full results vector
hull_mat <- as.matrix(results_rf[, c("precision", "recall", "accuracy")])
hull_idx <- convhulln(hull_mat) 

# hull_idx is a dataframe of triangles (surface) that encapsulate all points
# find only the unique values so they all connect
unique_indices <- unique(as.vector(hull_idx))
results_hull <- results_rf[unique_indices, ]

# Take only intersecting points of the data
intersecting_points <- merge(results_hull, res_rf)
res_rf <- intersecting_points[order(intersecting_points$precision), ]
# plot_ly(results_rf, x = ~precision, y = ~recall, z = ~accuracy,
#         type = "scatter3d", mode = "markers",
#         marker = list(color = "blue", size = 4))%>%
#   add_trace(data = res_rf,
#             #alphahull = 0,
#             x = ~precision, y = ~recall, z = ~accuracy,
#             type = "scatter3d", mode = "markers+lines",
#             marker = list(color = "red", size = 6))

# score func
score_pareto <- function(prec, rec, acc, precsd, recsd, accsd) {
  beta = 2
  w1 = 0.5
  w2 = 0.3
  w3 = 0.2
  f_beta = (1 + beta^2) * (prec * rec) / (beta^2 * prec + rec + 1e-6)
  score = w1 * f_beta + w2 * acc - w3 * (precsd + recsd + accsd)
  return(score)
}


score_rf <- score_pareto(res_rf$precision, res_rf$recall, res_rf$accuracy, res_rf$precision_std, res_rf$recall_std, res_rf$accuracy_std)
res_rf$score <- score_rf
print(res_rf)


#   mtry cutoff precision precision_std    recall recall_std  accuracy accuracy_std     score
# 5   25    0.5 0.9389216    0.05332852 0.9647059 0.04960436 0.9503361   0.04338835 0.7355547
# 2   15    0.5 0.9392484    0.05256969 0.9647059 0.04112976 0.9502521   0.03907297 0.7382733
# 4   20    0.4 0.9544655    0.04438038 0.9588235 0.04842780 0.9561345   0.03700830 0.7398513
# 6   50    0.3 0.9694363    0.04257062 0.9294118 0.06075268 0.9503361   0.04554978 0.7239012
# 3   20    0.3 0.9698039    0.05056138 0.9235294 0.06820599 0.9473950   0.05104530 0.7164697
# 1   15    0.2 0.9815686    0.04067229 0.8647059 0.05580490 0.9238655   0.03409137 0.6939449


c <- res_rf$cutoff[which(res_rf$score == max(res_rf$score))]
mt <- res_rf$mtry[which(res_rf$score == max(res_rf$score))]
nt <- 500
class_rf_optparam <- data.frame(cutoff=c, mtry=mt, ntree=nt)
print(class_rf_optparam)

#   cutoff mtry ntree
# 1    0.4   20   500


set.seed(12345)
rforest_model <- randomForest(outbreak ~ ., data = train, ntree = nt, mtry = mt, importance = TRUE)

# pred_rf_train <- predict(rforest_model, newdata = train, type = "class", cutoff=c(c, 1-c))
# rforest_table <- table(Actual = train$outbreak, Predicted = pred_rf_train)
 print("Confusion Matrix on Training Data outbreak = 2 Random Forest")
# print(rforest_table)
# 
# 
# ### Confusion Matrix
# #         Predicted
# # Actual   0   1
# # 0       171   0
# # 1       1 169
# 
# # Calculate Precision, Accuracy, and recall
# TP <- rforest_table[2, 2] # True Positives 
# TN <- rforest_table[1, 1] # True Negatives 
# FP <- rforest_table[1, 2] # False Positives 
# FN <- rforest_table[2, 1] # False Negatives 
# 
# accuracy_tr    <- (TP + TN) / sum(rforest_table) # total accuracy
# recall_tr <- TP / (TP + FN)                    # amount of positives guessed correctly out of all true positives
# precision_tr   <- TP / (TP + FP)               # amount of correct positive predictions


accuracy_tr <- res_rf$accuracy[which(res_rf$score == max(res_rf$score))]
recall_tr <- res_rf$recall[which(res_rf$score == max(res_rf$score))]
precision_tr <- res_rf$precision[which(res_rf$score == max(res_rf$score))]

print(c(accuracy_tr, recall_tr,precision_tr))

#print(c(accuracy_tr, recall_tr,precision_tr))
#[1] 0.9561345 0.9588235 0.9544655

saveRDS(rforest_model, "results/class_rf_model_outbreak2.rds")
write_csv(class_rf_optparam, "results/class_rf_optparam_outbreak2.csv")
write.csv(c(accuracy_tr, recall_tr, precision_tr), "results/class_rf_train_acc-res-prec-outbreak2.csv", row.names=FALSE)



############ XGBOOST OUTBREAK = 2 ######################

rm(list=ls())


test <-read_csv("intermed_class_data/testclass_outbreak2.csv")
train <-read_csv("intermed_class_data/trainclass_smote_outbreak2.csv")
folds <-readRDS("intermed_class_data/folds_class_outbreak2.rds")

# XGBoost related
param_grid <- expand.grid( # tuning grid
  max_depth = c(seq(3, 9, by=2)),
  eta = c(0.01,seq(0.05, 0.4, by=0.05)),
  cutoff = c(seq(0.2, 0.5, by=0.1)) # deciding what counts as outbreak
)

train$outbreak <- as.numeric(train$outbreak)
test$outbreak <- as.numeric(test$outbreak)


set.seed(4)
#foldsjunk <- createFolds(train$outbreak, k=10)

results_xgb <- data.frame()

for(i in 1:nrow(param_grid)){
  fold_precision <- c()
  fold_recall    <- c()
  fold_accuracy  <- c()
  
  for(fold in folds){
    fold_train <- train[-fold, ]
    fold_test  <- train[fold, ]
    
    X_fold_train <- as.matrix(fold_train[, names(fold_train) != "outbreak"])
    #y_fold_train <- as.numeric(as.character(fold_train$outbreak))
    y_fold_train <- fold_train$outbreak
    X_fold_test  <- as.matrix(fold_test[, names(fold_test) != "outbreak"])
    y_fold_test <- fold_test$outbreak
    #y_fold_test  <- as.numeric(as.character(fold_test$outbreak))
    
    dtrain_fold  <- xgb.DMatrix(data = X_fold_train, label = y_fold_train)
    dtest_fold   <- xgb.DMatrix(data = X_fold_test,  label = y_fold_test)
    model <- xgb.train(
      params = list(
        objective   = "binary:logistic",
        eval_metric = "logloss",
        max_depth   = param_grid$max_depth[i],
        eta         = param_grid$eta[i]
      ),
      data    = dtrain_fold,
      nrounds = 500
    )
    
    preds <- as.numeric(predict(model, dtest_fold) >= param_grid$cutoff[i])
    
    cm <- table(
      factor(fold_test$outbreak, levels = c(0, 1)),
      factor(preds,              levels = c(0, 1))
    )
    
    tp <- cm[2, 2]
    fp <- cm[1, 2]
    fn <- cm[2, 1]
    
    precision <- if((tp + fp) == 0) NA else tp / (tp + fp)
    recall    <- if((tp + fn) == 0) NA else tp / (tp + fn)
    accuracy  <- sum(diag(cm)) / sum(cm)
    
    fold_precision <- c(fold_precision, precision)
    fold_recall    <- c(fold_recall,    recall)
    fold_accuracy  <- c(fold_accuracy,  accuracy)
  }
  
  results_xgb <- rbind(results_xgb, data.frame(
    max_depth     = param_grid$max_depth[i],
    eta           = param_grid$eta[i],
    cutoff        = param_grid$cutoff[i],
    precision     = mean(fold_precision, na.rm = TRUE),
    precision_std = sd(fold_precision,   na.rm = TRUE),
    recall        = mean(fold_recall,    na.rm = TRUE),
    recall_std    = sd(fold_recall,      na.rm = TRUE),
    accuracy      = mean(fold_accuracy,  na.rm = TRUE),
    accuracy_std  = sd(fold_accuracy,    na.rm = TRUE)
  ))
}

print(results_xgb)

# First Row:
#max_depth  eta cutoff precision precision_std    recall recall_std  accuracy accuracy_std
#1           3 0.01    0.2 0.8974092    0.05467117 0.9941176 0.01860163 0.9384034   0.03238912


p_xgb <- high(precision, df = results_xgb) * high(recall) * high(accuracy)
res_xgb <- psel(results_xgb, p_xgb)


# Create the actual convex hull for the full results vector
hull_mat <- as.matrix(results_xgb[, c("precision", "recall", "accuracy")])
hull_idx <- convhulln(hull_mat) 

# hull_idx is a dataframe of triangles (surface) that encapsulate all points
# find only the unique values so they all connect
unique_indices <- unique(as.vector(hull_idx))
results_hull <- results_xgb[unique_indices, ]

# Take only intersecting points of the data
intersecting_points <- merge(results_hull, res_xgb)

# for single point case, add a dummy point to make it plottable
#intersecting_points[nrow(intersecting_points) + 1, ] <- intersecting_points[1,]
res_xgb <- intersecting_points[order(intersecting_points$precision), ]


# score func
score_pareto <- function(prec, rec, acc, precsd, recsd, accsd) {
  beta = 2
  w1 = 0.5
  w2 = 0.3
  w3 = 0.2
  f_beta = (1 + beta^2) * (prec * rec) / (beta^2 * prec + rec + 1e-6)
  score = w1 * f_beta + w2 * acc - w3 * (precsd + recsd + accsd)
  return(score)
}


score_xgb <- score_pareto(res_xgb$precision, res_xgb$recall, res_xgb$accuracy, res_xgb$precision_std, res_xgb$recall_std, res_xgb$accuracy_std) 
res_xgb$score <- score_xgb
print(res_xgb)

#       max_depth  eta cutoff precision precision_std    recall recall_std  accuracy accuracy_std     score
# 4         7 0.40    0.2 0.9065957    0.04738795 1.0000000 0.00000000 0.9473950   0.02958917 0.7587282
# 3         5 0.25    0.5 0.9409013    0.04598041 0.9941176 0.01860163 0.9648739   0.02686974 0.7626708
# 2         3 0.30    0.5 0.9515979    0.05082205 0.9882353 0.02480218 0.9677311   0.03237737 0.7590608
# 1         3 0.25    0.5 0.9551600    0.04318791 0.9764706 0.03037634 0.9649580   0.03295349 0.7542501

md <- res_xgb$max_depth[which(res_xgb$score == max(res_xgb$score))]
et <- res_xgb$eta[which(res_xgb$score == max(res_xgb$score))]
cut <- res_xgb$cutoff[which(res_xgb$score == max(res_xgb$score))]
class_xgb_optparam <- data.frame(max_depth=md, eta = et, cutoff=cut)
print(class_xgb_optparam)
# max_depth  eta cutoff
# 1         5 0.25    0.5

# boos: The algorithm draws a bootstrap sample of the training data in each iteration using the weights for each observation. 
# Misclassified or harder-to-predict samples receive higher weights, meaning they are 
# more likely to be selected for the next tree's training data

# mfinal: number of iterations

# Prepare matrices for xgb boost
X_train <- as.matrix(train[, names(train) != "outbreak"])
y_train <- train$outbreak
#y_train <- as.numeric(as.character(train$outbreak))


dtrain  <- xgb.DMatrix(data = X_train, label = y_train)


boost_model <- xgb.train(
  params = list(
    objective   = "binary:logistic",
    eval_metric = "logloss",
    max_depth   = md, # WAS 7
    eta         = et
  ),
  data    = dtrain,
  nrounds = 500
)

### PREDICTION ON TRAINING SET
# pred_xgb_train <- as.numeric(predict(boost_model, dtrain)>= cut)
# 
# boost_table <- table(Actual = y_train, Predicted = pred_xgb_train)
# 
 print("Confusion Matrix on Training Data outbreak = 2 XGBoost")
# print(boost_table)
# 
# #Predicted
# #Actual   0   1
# #0 171   0
# #1   0 170
# 
# # Calculate Precision, Accuracy, and recall
# TP <- boost_table[2, 2] # True Positives 
# TN <- boost_table[1, 1] # True Negatives 
# FP <- boost_table[1, 2] # False Positives 
# FN <- boost_table[2, 1] # False Negatives 
# 
# accuracy_tr    <- (TP + TN) / sum(boost_table) # total accuracy
# recall_tr <- TP / (TP + FN)                    # amount of positives guessed correctly out of all true positives
# precision_tr   <- TP / (TP + FP)               # amount of correct positive predictions

accuracy_tr <- res_xgb$accuracy[which(res_xgb$score == max(res_xgb$score))]
recall_tr <- res_xgb$recall[which(res_xgb$score == max(res_xgb$score))]
precision_tr <- res_xgb$precision[which(res_xgb$score == max(res_xgb$score))]


print(c(accuracy_tr, recall_tr, precision_tr))

#[1] 0.9648739 0.9941176 0.9409013

saveRDS(boost_model, "results/class_xgb_model_outbreak2.rds")
write_csv(class_xgb_optparam, "results/class_xgb_optparam_outbreak2.csv")
write.csv(c(accuracy_tr, recall_tr, precision_tr), "results/class_xgb_train_acc-res-prec-outbreak2.csv", row.names=FALSE)


######################### LOGISTIC REGRESSION - OUTBREAK = 2 #########################

rm(list=ls())


test <-read_csv("intermed_class_data/testclass_outbreak2.csv")
train <-read_csv("intermed_class_data/trainclass_smote_outbreak2.csv")
folds <-readRDS("intermed_class_data/folds_class_outbreak2.rds")

y <- as.numeric(train$outbreak)
#y1 <- as.numeric(train$outbreak)
ytest <- as.numeric(test$outbreak)

train$enrollment_log <- log10(train$enrollment+1)
test$enrollment_log <- log10(test$enrollment+1)

X <- as.matrix(dplyr::select(train, -c("enrollment", "population","outbreak")))
testX <- as.matrix(dplyr::select(test, -c("enrollment", "population", "outbreak")))

#X1 <- as.matrix(dplyr::select(train, -c("enrollment", "population","outbreak")))
#testX1 <- as.matrix(dplyr::select(test, -c("enrollment", "population", "outbreak")))


# Start with full list of candidates
candidates <- colnames(X)
cols_to_drop <- c()

for(i in 1:(length(candidates)-1)) {
  for(j in (i + 1):length(candidates)) {
    
    # Skip if either column has already been flagged for removal
    if (i %in% cols_to_drop || j %in% cols_to_drop) next
    
    rho <- cor(X[, candidates[i]], X[, candidates[j]], 
               method = "spearman", use = "complete.obs")
    if (abs(rho) >= 0.7) {
      # Drop whichever has weaker correlation with outcome
      rho_i <- abs(cor(X[, candidates[i]], y, method = "spearman", use = "complete.obs"))
      rho_j <- abs(cor(X[, candidates[j]], y, method = "spearman", use = "complete.obs"))
      if (rho_i >= rho_j) {
        #candidates <- candidates[-j]  # Doesn't this reindex candidates?
        cols_to_drop <- c(cols_to_drop, j)
      } else {
        #candidates <- candidates[-i] 
        cols_to_drop <- c(cols_to_drop, i)
      }
    } 
    
  }
}

X <- X[, -unique(cols_to_drop), drop=FALSE]
testX <- testX[, -unique(cols_to_drop), drop=FALSE]
dim(X)
#[1] 341  45
dim(testX)
#[1] 61 45
#dim(X1)



dat <- data.frame(y = y, X)
#dat1 <- data.frame(y1=y1, X1) # No removal of correlated variables

# CREATE MAPPING OF FOLDIDS

n_samples <- length(unlist(folds))

# 2. Initialize the vector
foldid <- integer(n_samples)

# 3. Assign the fold index to each corresponding row
for (i in seq_along(folds)) {
  foldid[folds[[i]]] <- i
}



### RESCALE DATA  ###
# 1. Scale continuous predictors to prevent extreme dot products
dat_scaled <- dat
continuous_cols <- setdiff(names(dat_scaled), "y")
dat_scaled[continuous_cols] <- scale(dat_scaled[continuous_cols])


# dat_scaled1 <- dat1
# continuous_cols1 <- setdiff(names(dat_scaled1), "y1")
# dat_scaled1[continuous_cols1] <- scale(dat_scaled1[continuous_cols1])

# 2. Create model matrix
x <- model.matrix(y ~ . - 1, data = dat_scaled)
#x1 <- model.matrix(y1 ~ . - 1, data = dat_scaled1)


### Elastic Net: Balance (alpha) between LASSO and Ridge Regression
### Useful when you have a large number of variables and many of them are
### highly correlated.  Tunes for both alpha (tradeoff between LASSO and Ridge)
### and Lambda (LASSO parameter).


# 3. Define grid of alpha values to search
alpha_grid <- seq(0, 1, by = 0.1)

# 4. Iterate over alpha grid and record results
results <- data.frame()

set.seed(100)
for (a in alpha_grid) {
  # Fit CV model for current alpha
  cv_fit <- cv.glmnet(
    x = x,
    y = y,
    family = "binomial",
    alpha = a,
    foldid = foldid,
    type.measure =  "deviance" # Or "auc"
  )
  
  # Identify min cross-validated deviance and associated lambda
  min_dev <- min(cv_fit$cvm)
  best_lam <- cv_fit$lambda.min
  
  # Store metrics
  results <- rbind(results, data.frame(
    alpha = a,
    lambda = best_lam,
    cv_error = min_dev
  ))
}

# Warning message:
#from glmnet C++ code (error code -94); Convergence for 94th lambda value not reached after maxit=100000 iterations; solutions for larger lambdas returned 


# 5. Extract optimal alpha and lambda
best_row <- results[which.min(results$cv_error), ]
print("Optimal Parameters:")
print(best_row)

# [1] "Optimal Parameters:"
#> print(best_row)
#   alpha      lambda  cv_error
# 2   0.1 0.001904562 0.6804423

class_GLM_optparam <- best_row


# 6. Fit model with optimal alpha and lambda
final_model <- glmnet(
  x = x,
  y = y,
  family = "binomial",
  alpha = best_row$alpha,
  lambda = best_row$lambda
)

# # TRAINING SET CONFUSION MATRIX
print("Training Results Logistic Regression Outbreak=2:")
# trainpreds <- predict(final_model, newx=x, type= "class")
# 
# 
# # 1. Force factor levels c(FALSE, TRUE)
# preds_f_train   <- factor(trainpreds, levels = c(0,1))
# 
# # 2. Generate 2x2 confusion matrix safely
# logregtable_train <- table(Actual = y, Predicted = preds_f_train)
# print(logregtable_train)
# 
# # [1] "Training Confusion Table:"
# #Predicted
# #Actual   0   1
# #0 155  16
# #1   8 162
# 
# # TRAINING SET Calculate Precision, Accuracy, and recall
# TP_tr <- logregtable_train[2, 2] # True Positives 
# TN_tr <- logregtable_train[1, 1] # True Negatives 
# FP_tr <- logregtable_train[1, 2] # False Positives 
# FN_tr <- logregtable_train[2, 1] # False Negatives 
# 
# accuracy_tr    <- (TP_tr + TN_tr) / sum(logregtable_train) # total accuracy_tr
# recall_tr <- TP_tr / (TP_tr + FN_tr)                    # amount of positives guessed correctly out of all true positives
# precision_tr   <- TP_tr / (TP_tr + FP_tr)               # amount of correct positive predictions

results_logreg <- data.frame()

fold_precision <- c()
fold_recall <- c()
fold_accuracy <- c()

for(fold in folds){
  fold_train <- x[-fold, ]
  y_train <- y[-fold]
  fold_test  <- x[fold, ]
  y_test <- y[fold]
  
  fold_model <- glmnet(
    x = fold_train,
    y = y_train,
    family = "binomial",
    alpha = best_row$alpha,
    lambda = best_row$lambda
  )
  
  preds <- predict(fold_model, newx=fold_test, type= "class")
  cm <- table(Actual=y_test, Predicted=preds)
  fold_precision <- c(fold_precision, cm[2,2] / sum(cm[,2]))
  fold_recall <- c(fold_recall, cm[2,2] / sum(cm[2,]))
  fold_accuracy <- c(fold_accuracy, sum(diag(cm)) / sum(cm))
}

results_logreg <- rbind(results_logreg, data.frame(
  precision = mean(fold_precision, na.rm=TRUE),
  recall = mean(fold_recall, na.rm=TRUE),
  accuracy = mean(fold_accuracy, na.rm=TRUE)
))
accuracy_tr <- results_logreg$accuracy 
recall_tr <- results_logreg$recall
precision_tr <- results_logreg$precision 
print(c(accuracy_tr, recall_tr, precision_tr))
#[1]  0.8944538 0.9588235 0.8538497




saveRDS(final_model, "results/class_GLM_model_outbreak2.rds")
write_csv(class_GLM_optparam, "results/class_GLM_optparam_outbreak2.csv")
write.csv(c(accuracy_tr, recall_tr, precision_tr), "results/class_GLM_train_acc-res-prec-outbreak2.csv", row.names=FALSE)


##############################################################
###############################################################
############# OUTBREAK = 6 ####################################
################################################################
##############################################################


##### TEST OUTBREAK = 6 ######
source("2.LoadRawData-Outbreak6.R")


####### CLASSIFICATION TREE OUTBREAK = 6 #####

rm(list=ls())


test <-read_csv("intermed_class_data/testclass_outbreak6.csv")
train <-read_csv("intermed_class_data/trainclass_smote_outbreak6.csv")
folds <-readRDS("intermed_class_data/folds_class_outbreak6.rds")

FNlosses <- c(seq(1, 10, by=0.1))
cp0 <- -1


# Parameter Tuning
set.seed(4)
results <- data.frame()

for(j in 1:length(FNlosses)){
  fold_precision <- c()
  fold_recall    <- c()
  fold_accuracy  <- c()
  fold_cp <- c() 
  
  for(fold in folds){
    fold_train <- train[-fold, ]
    fold_test  <- train[fold, ]
    
    mod <- rpart(outbreak ~ .,
                 data   = fold_train,
                 method = "class",
                 parms  = list(loss=matrix(c(0,FNlosses[j],1,0), nrow=2)),
                 #weights= ceiling(fold_train$population),
                 cp     = cp0) 
    
    cp_table <- mod$cptable
    opt_cp <- cp_table[which.min(cp_table[,"xerror"]), "CP"]
    pruned <- prune(mod, cp=opt_cp)
    
    preds <- predict(pruned, newdata=fold_test, type="class")
    cm    <- table(Actual=fold_test$outbreak, Predicted=preds)
    
    # precision = TP/(TP + FP)
    fold_precision <- c(fold_precision, cm[2,2]/sum(cm[,2]))
    # recall = TP/(TP + FN)
    fold_recall <- c(fold_recall, cm[2,2]/sum(cm[2,]))
    # accuracy = correct predictions/total
    fold_accuracy <- c(fold_accuracy, sum(diag(cm))/sum(cm))
    fold_cp <- c(fold_cp, opt_cp)   
  }
  
  results <- rbind(results, data.frame(
    FNloss        = FNlosses[j],
    cp            = mean(fold_cp),                
    cp_std        = sd(fold_cp), 
    precision     = mean(fold_precision, na.rm=TRUE),
    precision_std = sd(fold_precision, na.rm=TRUE),
    recall        = mean(fold_recall,    na.rm=TRUE),
    recall_std    = sd(fold_recall,      na.rm=TRUE),
    accuracy      = mean(fold_accuracy,  na.rm=TRUE),
    accuracy_std  = sd(fold_accuracy,    na.rm=TRUE)
  ))
}

print(results)
# FNloss           cp       cp_std precision precision_std    recall recall_std  accuracy accuracy_std
# 1     1.0 0.0110389610 0.0086850228 0.9052592    0.06585801 0.9421569 0.05998312 0.9201494   0.03719745

p <- high(precision, df = results) * high(recall) * high(accuracy)
res <- psel(results, p)

# Create the actual convex hull for the full results vector
hull_mat <- as.matrix(results[, c("precision", "recall", "accuracy")])
hull_idx <- convhulln(hull_mat) 

# hull_idx is a dataframe of triangles (surface) that encapsulate all points
# find only the unique values so they all connect
unique_indices <- unique(as.vector(hull_idx))
results_hull <- results[unique_indices, ]

# Take only intersecting points of the data
intersecting_points <- merge(results_hull, res)
res <- intersecting_points[order(intersecting_points$precision), ]


# score func
score_pareto <- function(prec, rec, acc, precsd, recsd, accsd) {
  beta = 2
  w1 = 0.5
  w2 = 0.3
  w3 = 0.2
  f_beta = (1 + beta^2) * (prec * rec) / (beta^2 * prec + rec + 1e-6)
  score = w1 * f_beta + w2 * acc - w3 * (precsd + recsd + accsd)
  return(score)
}

score_ctree <- score_pareto(res$precision, res$recall, res$accuracy, res$precision_std, res$recall_std, res$accuracy_std)
res$score <- score_ctree

print(res)

# FNloss          cp      cp_std precision precision_std    recall recall_std  accuracy accuracy_std     score
# 2    5.2 0.000000000 0.000000000 0.8935704    0.07499054 0.9764706 0.03037634 0.9284827   0.04905330 0.7270019
# 1    1.8 0.001242236 0.002868821 0.9116974    0.07093948 0.9539216 0.05846843 0.9286368   0.04692347 0.7159080


lambda <- res$FNloss[which(res$score == max(res$score))]

set.seed(91711)
# set decision tree
ctree_model <- rpart(outbreak ~ ., data = train, method = "class", 
                     parms = list(loss = matrix(c(0, lambda, 1, 0), nrow = 2)))
opt_cp        <- as.numeric(ctree_model$cptable[which.min(ctree_model$cptable[, "xerror"]), "CP"])[1]
ctree_model <- prune(ctree_model, cp = opt_cp)
print(opt_cp)
# 0.01564246

class_tree_optparam <- data.frame(FNloss=lambda, optCP=opt_cp)
print(class_tree_optparam)

# FNloss      optCP
# 1    5.2 0.01564246


# Training Performance

# # eval performance
# pred_dt_train <- predict(ctree_model, newdata = train, type = "class")
# 
# # CONFUSION MATRIX
# 
# ctree_table <- table(Actual = train$outbreak, Predicted = pred_dt_train)
print("Confusion Matrix on Training Data outbreak = 6 Classification Tree")
# print(ctree_table)
# 
# # Predicted
# # Actual  FALSE TRUE
# # FALSE   153   18
# # TRUE      2  168
# 
# # Calculate Precision, Accuracy, and recall
# TP <- ctree_table[2, 2] # True Positives 
# TN <- ctree_table[1, 1] # True Negatives 
# FP <- ctree_table[1, 2] # False Positives 
# FN <- ctree_table[2, 1] # False Negatives 

# accuracy_tr    <- (TP + TN) / sum(ctree_table) # total accuracy
# recall_tr <- TP / (TP + FN)                    # amount of positives guessed correctly out of all true positives
# precision_tr   <- TP / (TP + FP)               # amount of correct positive predictions


accuracy_tr <- res$accuracy[which(res$score == max(res$score))]
recall_tr <- res$recall[which(res$score == max(res$score))]
precision_tr <- res$precision[which(res$score == max(res$score))]

print(c(accuracy_tr, recall_tr, precision_tr))

# [1] 0.9284827 0.9764706 0.8935704



saveRDS(ctree_model, "results/class_tree_model_outbreak6.rds")
write_csv(class_tree_optparam, "results/class_tree_optparam_outbreak6.csv")
write.csv(c(accuracy_tr, recall_tr, precision_tr), "results/class_tree_train_acc-res-prec-outbreak6.csv", row.names=FALSE)



####### RANDOM FOREST - OUTBREAK = 6 #####

rm(list=ls())


test <-read_csv("intermed_class_data/testclass_outbreak6.csv")
train <-read_csv("intermed_class_data/trainclass_smote_outbreak6.csv")
folds <-readRDS("intermed_class_data/folds_class_outbreak6.rds")


train$outbreak <- as.factor(as.numeric(train$outbreak))
test$outbreak <- as.factor(as.numeric(test$outbreak))


# random forest related
mtrys   <- c(seq(5, 50, by=5))
c_rf <- c(seq(0.2, 0.5, by=0.1))

# Parameter Tuning
set.seed(4)


results_rf <- data.frame()

for(m in mtrys){
  for(c_val in c_rf){
    fold_precision <- c()
    fold_recall <- c()
    fold_accuracy <- c()
    
    for(fold in folds){
      fold_train <- train[-fold, ]
      fold_test  <- train[fold, ]
      
      rf <- randomForest(outbreak ~ .,
                         data   = fold_train,
                         mtry   = m,
                         ntree  = 500,
                         cutoff = c(c_val, 1-c_val))
      
      preds <- predict(rf, newdata = fold_test, type = "class")
      cm <- table(Actual=fold_test$outbreak, Predicted=preds)
      fold_precision <- c(fold_precision, cm[2,2] / sum(cm[,2]))
      fold_recall <- c(fold_recall, cm[2,2] / sum(cm[2,]))
      fold_accuracy <- c(fold_accuracy, sum(diag(cm)) / sum(cm))
    }
    
    results_rf <- rbind(results_rf, data.frame(
      mtry = m,
      cutoff = c_val,
      precision = mean(fold_precision, na.rm=TRUE),
      precision_std = sd(fold_precision, na.rm=TRUE),
      recall = mean(fold_recall, na.rm=TRUE),
      recall_std = sd(fold_recall, na.rm=TRUE),
      accuracy = mean(fold_accuracy, na.rm=TRUE),
      accuracy_std = sd(fold_accuracy, na.rm=TRUE)
    ))
  }
}

print(results_rf)
# First row
# mtry cutoff precision precision_std    recall recall_std  accuracy accuracy_std
# 1     5    0.2 0.9786550    0.05105668 0.9421569 0.05318872 0.9601541   0.03578383

p_rf <- high(precision, df = results_rf) * high(recall) * high(accuracy)
res_rf <- psel(results_rf, p_rf)
print(res_rf)

# mtry cutoff precision precision_std    recall recall_std  accuracy accuracy_std
# 16   20    0.5 0.9738889    0.04927805 0.9823529 0.02841446 0.9771429   0.02625533
# 22   30    0.3 1.0000000    0.00000000 0.9709150 0.03067373 0.9857096   0.01506831

# Create the actual convex hull for the full results vector
hull_mat <- as.matrix(results_rf[, c("precision", "recall", "accuracy")])
hull_idx <- convhulln(hull_mat) 

# hull_idx is a dataframe of triangles (surface) that encapsulate all points
# find only the unique values so they all connect
unique_indices <- unique(as.vector(hull_idx))
results_hull <- results_rf[unique_indices, ]

# Take only intersecting points of the data
intersecting_points <- merge(results_hull, res_rf)
res_rf <- intersecting_points[order(intersecting_points$precision), ]
# plot_ly(results_rf, x = ~precision, y = ~recall, z = ~accuracy,
#         type = "scatter3d", mode = "markers",
#         marker = list(color = "blue", size = 4))%>%
#   add_trace(data = res_rf,
#             #alphahull = 0,
#             x = ~precision, y = ~recall, z = ~accuracy,
#             type = "scatter3d", mode = "markers+lines",
#             marker = list(color = "red", size = 6))

# score func
score_pareto <- function(prec, rec, acc, precsd, recsd, accsd) {
  beta = 2
  w1 = 0.5
  w2 = 0.3
  w3 = 0.2
  f_beta = (1 + beta^2) * (prec * rec) / (beta^2 * prec + rec + 1e-6)
  score = w1 * f_beta + w2 * acc - w3 * (precsd + recsd + accsd)
  return(score)
}


score_rf <- score_pareto(res_rf$precision, res_rf$recall, res_rf$accuracy, res_rf$precision_std, res_rf$recall_std, res_rf$accuracy_std)
res_rf$score <- score_rf
print(res_rf)


# mtry cutoff precision precision_std    recall recall_std  accuracy accuracy_std     score
# 1   20    0.5 0.9738889    0.04927805 0.9823529 0.02841446 0.9771429   0.02625533 0.7626774
# 2   30    0.3 1.0000000    0.00000000 0.9709150 0.03067373 0.9857096   0.01506831 0.7748623



c <- res_rf$cutoff[which(res_rf$score == max(res_rf$score))]
mt <- res_rf$mtry[which(res_rf$score == max(res_rf$score))]
nt <- 500
class_rf_optparam <- data.frame(cutoff=c, mtry=mt, ntree=nt)
print(class_rf_optparam)

#    cutoff mtry ntree
#1    0.3   30   500


set.seed(12345)
rforest_model <- randomForest(outbreak ~ ., data = train, ntree = nt, mtry = mt, importance = TRUE)

# pred_rf_train <- predict(rforest_model, newdata = train, type = "class", cutoff=c(c, 1-c))
# rforest_table <- table(Actual = train$outbreak, Predicted = pred_rf_train)
print("Confusion Matrix on Training Data outbreak = 6 Random Forest")
# print(rforest_table)
# 
# 
# ### Confusion Matrix
# #         Predicted
# # Actual   0   1
# # 0       171   0
# # 1       1 169
# 
# # Calculate Precision, Accuracy, and recall
# TP <- rforest_table[2, 2] # True Positives 
# TN <- rforest_table[1, 1] # True Negatives 
# FP <- rforest_table[1, 2] # False Positives 
# FN <- rforest_table[2, 1] # False Negatives 
# 
# accuracy_tr    <- (TP + TN) / sum(rforest_table) # total accuracy
# recall_tr <- TP / (TP + FN)                    # amount of positives guessed correctly out of all true positives
# precision_tr   <- TP / (TP + FP)               # amount of correct positive predictions


accuracy_tr <- res_rf$accuracy[which(res_rf$score == max(res_rf$score))]
recall_tr <- res_rf$recall[which(res_rf$score == max(res_rf$score))]
precision_tr <- res_rf$precision[which(res_rf$score == max(res_rf$score))]

print(c(accuracy_tr, recall_tr,precision_tr))

#print(c(accuracy_tr, recall_tr,precision_tr))
#[1] 0.9857096 0.9709150 1.0000000

saveRDS(rforest_model, "results/class_rf_model_outbreak6.rds")
write_csv(class_rf_optparam, "results/class_rf_optparam_outbreak6.csv")
write.csv(c(accuracy_tr, recall_tr, precision_tr), "results/class_rf_train_acc-res-prec-outbreak6.csv", row.names=FALSE)



############ XGBOOST OUTBREAK = 6 ######################

rm(list=ls())


test <-read_csv("intermed_class_data/testclass_outbreak6.csv")
train <-read_csv("intermed_class_data/trainclass_smote_outbreak6.csv")
folds <-readRDS("intermed_class_data/folds_class_outbreak6.rds")

# XGBoost related
param_grid <- expand.grid( # tuning grid
  max_depth = c(seq(3, 9, by=2)),
  eta = c(0.01,seq(0.05, 0.4, by=0.05)),
  cutoff = c(seq(0.2, 0.5, by=0.1)) # deciding what counts as outbreak
)

train$outbreak <- as.numeric(train$outbreak)
test$outbreak <- as.numeric(test$outbreak)


set.seed(4)
#foldsjunk <- createFolds(train$outbreak, k=10)

results_xgb <- data.frame()

for(i in 1:nrow(param_grid)){
  fold_precision <- c()
  fold_recall    <- c()
  fold_accuracy  <- c()
  
  for(fold in folds){
    fold_train <- train[-fold, ]
    fold_test  <- train[fold, ]
    
    X_fold_train <- as.matrix(fold_train[, names(fold_train) != "outbreak"])
    #y_fold_train <- as.numeric(as.character(fold_train$outbreak))
    y_fold_train <- fold_train$outbreak
    X_fold_test  <- as.matrix(fold_test[, names(fold_test) != "outbreak"])
    y_fold_test <- fold_test$outbreak
    #y_fold_test  <- as.numeric(as.character(fold_test$outbreak))
    
    dtrain_fold  <- xgb.DMatrix(data = X_fold_train, label = y_fold_train)
    dtest_fold   <- xgb.DMatrix(data = X_fold_test,  label = y_fold_test)
    model <- xgb.train(
      params = list(
        objective   = "binary:logistic",
        eval_metric = "logloss",
        max_depth   = param_grid$max_depth[i],
        eta         = param_grid$eta[i]
      ),
      data    = dtrain_fold,
      nrounds = 500
    )
    
    preds <- as.numeric(predict(model, dtest_fold) >= param_grid$cutoff[i])
    
    cm <- table(
      factor(fold_test$outbreak, levels = c(0, 1)),
      factor(preds,              levels = c(0, 1))
    )
    
    tp <- cm[2, 2]
    fp <- cm[1, 2]
    fn <- cm[2, 1]
    
    precision <- if((tp + fp) == 0) NA else tp / (tp + fp)
    recall    <- if((tp + fn) == 0) NA else tp / (tp + fn)
    accuracy  <- sum(diag(cm)) / sum(cm)
    
    fold_precision <- c(fold_precision, precision)
    fold_recall    <- c(fold_recall,    recall)
    fold_accuracy  <- c(fold_accuracy,  accuracy)
  }
  
  results_xgb <- rbind(results_xgb, data.frame(
    max_depth     = param_grid$max_depth[i],
    eta           = param_grid$eta[i],
    cutoff        = param_grid$cutoff[i],
    precision     = mean(fold_precision, na.rm = TRUE),
    precision_std = sd(fold_precision,   na.rm = TRUE),
    recall        = mean(fold_recall,    na.rm = TRUE),
    recall_std    = sd(fold_recall,      na.rm = TRUE),
    accuracy      = mean(fold_accuracy,  na.rm = TRUE),
    accuracy_std  = sd(fold_accuracy,    na.rm = TRUE)
  ))
}

print(results_xgb)

# First Row:
#max_depth  eta cutoff precision precision_std    recall recall_std  accuracy accuracy_std
#1           3 0.01    0.2 0.9118588    0.05540575 0.9941176 0.01860163 0.9484827   0.03521506

p_xgb <- high(precision, df = results_xgb) * high(recall) * high(accuracy)
res_xgb <- psel(results_xgb, p_xgb)


# Create the actual convex hull for the full results vector
hull_mat <- as.matrix(results_xgb[, c("precision", "recall", "accuracy")])
hull_idx <- convhulln(hull_mat) 

# hull_idx is a dataframe of triangles (surface) that encapsulate all points
# find only the unique values so they all connect
unique_indices <- unique(as.vector(hull_idx))
results_hull <- results_xgb[unique_indices, ]

# Take only intersecting points of the data
intersecting_points <- merge(results_hull, res_xgb)

# for single point case, add a dummy point to make it plottable
#intersecting_points[nrow(intersecting_points) + 1, ] <- intersecting_points[1,]
res_xgb <- intersecting_points[order(intersecting_points$precision), ]


# score func
score_pareto <- function(prec, rec, acc, precsd, recsd, accsd) {
  beta = 2
  w1 = 0.5
  w2 = 0.3
  w3 = 0.2
  f_beta = (1 + beta^2) * (prec * rec) / (beta^2 * prec + rec + 1e-6)
  score = w1 * f_beta + w2 * acc - w3 * (precsd + recsd + accsd)
  return(score)
}


score_xgb <- score_pareto(res_xgb$precision, res_xgb$recall, res_xgb$accuracy, res_xgb$precision_std, res_xgb$recall_std, res_xgb$accuracy_std) 
res_xgb$score <- score_xgb
print(res_xgb)
# max_depth eta cutoff precision precision_std    recall recall_std  accuracy accuracy_std     score
# 1         3 0.1    0.2 0.9426023    0.05642358 1.0000000 0.00000000 0.9684827   0.03160925 0.7669221
# 2         3 0.4    0.4 0.9627778    0.05493792 0.9941176 0.01860163 0.9770588   0.03513827 0.7652257
# 3         3 0.4    0.5 0.9724802    0.03820994 0.9882353 0.02480218 0.9799160   0.02355757 0.7691825
# 4         5 0.4    0.5 0.9774510    0.02912594 0.9823529 0.02841446 0.9799160   0.01932753 0.7692854

md <- res_xgb$max_depth[which(res_xgb$score == max(res_xgb$score))]
et <- res_xgb$eta[which(res_xgb$score == max(res_xgb$score))]
cut <- res_xgb$cutoff[which(res_xgb$score == max(res_xgb$score))]
class_xgb_optparam <- data.frame(max_depth=md, eta = et, cutoff=cut)
print(class_xgb_optparam)
# max_depth  eta cutoff
# 1         5 0.4    0.5

# boos: The algorithm draws a bootstrap sample of the training data in each iteration using the weights for each observation. 
# Misclassified or harder-to-predict samples receive higher weights, meaning they are 
# more likely to be selected for the next tree's training data

# mfinal: number of iterations

# Prepare matrices for xgb boost
X_train <- as.matrix(train[, names(train) != "outbreak"])
y_train <- train$outbreak
#y_train <- as.numeric(as.character(train$outbreak))


dtrain  <- xgb.DMatrix(data = X_train, label = y_train)


boost_model <- xgb.train(
  params = list(
    objective   = "binary:logistic",
    eval_metric = "logloss",
    max_depth   = md, # WAS 7
    eta         = et
  ),
  data    = dtrain,
  nrounds = 500
)

### PREDICTION ON TRAINING SET
# pred_xgb_train <- as.numeric(predict(boost_model, dtrain)>= cut)
# 
# boost_table <- table(Actual = y_train, Predicted = pred_xgb_train)
# 
print("Confusion Matrix on Training Data outbreak = 6 XGBoost")
# print(boost_table)
# 
# #Predicted
# #Actual   0   1
# #0 171   0
# #1   0 170
# 
# # Calculate Precision, Accuracy, and recall
# TP <- boost_table[2, 2] # True Positives 
# TN <- boost_table[1, 1] # True Negatives 
# FP <- boost_table[1, 2] # False Positives 
# FN <- boost_table[2, 1] # False Negatives 
# 
# accuracy_tr    <- (TP + TN) / sum(boost_table) # total accuracy
# recall_tr <- TP / (TP + FN)                    # amount of positives guessed correctly out of all true positives
# precision_tr   <- TP / (TP + FP)               # amount of correct positive predictions

accuracy_tr <- res_xgb$accuracy[which(res_xgb$score == max(res_xgb$score))]
recall_tr <- res_xgb$recall[which(res_xgb$score == max(res_xgb$score))]
precision_tr <- res_xgb$precision[which(res_xgb$score == max(res_xgb$score))]


print(c(accuracy_tr, recall_tr, precision_tr))

#[1] 0.9799160 0.9823529 0.9774510

saveRDS(boost_model, "results/class_xgb_model_outbreak6.rds")
write_csv(class_xgb_optparam, "results/class_xgb_optparam_outbreak6.csv")
write.csv(c(accuracy_tr, recall_tr, precision_tr), "results/class_xgb_train_acc-res-prec-outbreak6.csv", row.names=FALSE)


######################### LOGISTIC REGRESSION - OUTBREAK = 6 #########################

rm(list=ls())


test <-read_csv("intermed_class_data/testclass_outbreak6.csv")
train <-read_csv("intermed_class_data/trainclass_smote_outbreak6.csv")
folds <-readRDS("intermed_class_data/folds_class_outbreak6.rds")

y <- as.numeric(train$outbreak)
#y1 <- as.numeric(train$outbreak)
ytest <- as.numeric(test$outbreak)

train$enrollment_log <- log10(train$enrollment+1)
test$enrollment_log <- log10(test$enrollment+1)

X <- as.matrix(dplyr::select(train, -c("enrollment", "population","outbreak")))
testX <- as.matrix(dplyr::select(test, -c("enrollment", "population", "outbreak")))

#X1 <- as.matrix(dplyr::select(train, -c("enrollment", "population","outbreak")))
#testX1 <- as.matrix(dplyr::select(test, -c("enrollment", "population", "outbreak")))


# Start with full list of candidates
candidates <- colnames(X)
cols_to_drop <- c()

for(i in 1:(length(candidates)-1)) {
  for(j in (i + 1):length(candidates)) {
    
    # Skip if either column has already been flagged for removal
    if (i %in% cols_to_drop || j %in% cols_to_drop) next
    
    rho <- cor(X[, candidates[i]], X[, candidates[j]], 
               method = "spearman", use = "complete.obs")
    if (abs(rho) >= 0.7) {
      # Drop whichever has weaker correlation with outcome
      rho_i <- abs(cor(X[, candidates[i]], y, method = "spearman", use = "complete.obs"))
      rho_j <- abs(cor(X[, candidates[j]], y, method = "spearman", use = "complete.obs"))
      if (rho_i >= rho_j) {
        #candidates <- candidates[-j]  # Doesn't this reindex candidates?
        cols_to_drop <- c(cols_to_drop, j)
      } else {
        #candidates <- candidates[-i] 
        cols_to_drop <- c(cols_to_drop, i)
      }
    } 
    
  }
}

X <- X[, -unique(cols_to_drop), drop=FALSE]
testX <- testX[, -unique(cols_to_drop), drop=FALSE]
dim(X)
#[1] 350  43
dim(testX)
#[1] 61 43
#dim(X1)



dat <- data.frame(y = y, X)
#dat1 <- data.frame(y1=y1, X1) # No removal of correlated variables

# CREATE MAPPING OF FOLDIDS

n_samples <- length(unlist(folds))

# 2. Initialize the vector
foldid <- integer(n_samples)

# 3. Assign the fold index to each corresponding row
for (i in seq_along(folds)) {
  foldid[folds[[i]]] <- i
}



### RESCALE DATA  ###
# 1. Scale continuous predictors to prevent extreme dot products
dat_scaled <- dat
continuous_cols <- setdiff(names(dat_scaled), "y")
dat_scaled[continuous_cols] <- scale(dat_scaled[continuous_cols])


# dat_scaled1 <- dat1
# continuous_cols1 <- setdiff(names(dat_scaled1), "y1")
# dat_scaled1[continuous_cols1] <- scale(dat_scaled1[continuous_cols1])

# 2. Create model matrix
x <- model.matrix(y ~ . - 1, data = dat_scaled)
#x1 <- model.matrix(y1 ~ . - 1, data = dat_scaled1)


### Elastic Net: Balance (alpha) between LASSO and Ridge Regression
### Useful when you have a large number of variables and many of them are
### highly correlated.  Tunes for both alpha (tradeoff between LASSO and Ridge)
### and Lambda (LASSO parameter).


# 3. Define grid of alpha values to search
alpha_grid <- seq(0, 1, by = 0.1)

# 4. Iterate over alpha grid and record results
results <- data.frame()

set.seed(100)
for (a in alpha_grid) {
  # Fit CV model for current alpha
  cv_fit <- cv.glmnet(
    x = x,
    y = y,
    family = "binomial",
    alpha = a,
    foldid = foldid,
    type.measure =  "deviance" # Or "auc"
  )
  
  # Identify min cross-validated deviance and associated lambda
  min_dev <- min(cv_fit$cvm)
  best_lam <- cv_fit$lambda.min
  
  # Store metrics
  results <- rbind(results, data.frame(
    alpha = a,
    lambda = best_lam,
    cv_error = min_dev
  ))
}

# Warning message:
#from glmnet C++ code (error code -94); Convergence for 94th lambda value not reached after maxit=100000 iterations; solutions for larger lambdas returned 


# 5. Extract optimal alpha and lambda
best_row <- results[which.min(results$cv_error), ]
print("Optimal Parameters:")
print(best_row)

# [1] "Optimal Parameters:"
#> print(best_row)
#   alpha      lambda  cv_error
#8   0.7 0.003177486 0.3002029

class_GLM_optparam <- best_row


# 6. Fit model with optimal alpha and lambda
final_model <- glmnet(
  x = x,
  y = y,
  family = "binomial",
  alpha = best_row$alpha,
  lambda = best_row$lambda
)

# # TRAINING SET CONFUSION MATRIX
print("Training Results Logistic Regression Outbreak=6:")
# trainpreds <- predict(final_model, newx=x, type= "class")
# 
# 
# # 1. Force factor levels c(FALSE, TRUE)
# preds_f_train   <- factor(trainpreds, levels = c(0,1))
# 
# # 2. Generate 2x2 confusion matrix safely
# logregtable_train <- table(Actual = y, Predicted = preds_f_train)
# print(logregtable_train)
# 
# # [1] "Training Confusion Table:"
# #Predicted
# #Actual   0   1
# #0 155  16
# #1   8 162
# 
# # TRAINING SET Calculate Precision, Accuracy, and recall
# TP_tr <- logregtable_train[2, 2] # True Positives 
# TN_tr <- logregtable_train[1, 1] # True Negatives 
# FP_tr <- logregtable_train[1, 2] # False Positives 
# FN_tr <- logregtable_train[2, 1] # False Negatives 
# 
# accuracy_tr    <- (TP_tr + TN_tr) / sum(logregtable_train) # total accuracy_tr
# recall_tr <- TP_tr / (TP_tr + FN_tr)                    # amount of positives guessed correctly out of all true positives
# precision_tr   <- TP_tr / (TP_tr + FP_tr)               # amount of correct positive predictions

results_logreg <- data.frame()

fold_precision <- c()
fold_recall <- c()
fold_accuracy <- c()

for(fold in folds){
  fold_train <- x[-fold, ]
  y_train <- y[-fold]
  fold_test  <- x[fold, ]
  y_test <- y[fold]
  
  fold_model <- glmnet(
    x = fold_train,
    y = y_train,
    family = "binomial",
    alpha = best_row$alpha,
    lambda = best_row$lambda
  )
  
  preds <- predict(fold_model, newx=fold_test, type= "class")
  cm <- table(Actual=y_test, Predicted=preds)
  fold_precision <- c(fold_precision, cm[2,2] / sum(cm[,2]))
  fold_recall <- c(fold_recall, cm[2,2] / sum(cm[2,]))
  fold_accuracy <- c(fold_accuracy, sum(diag(cm)) / sum(cm))
}

results_logreg <- rbind(results_logreg, data.frame(
  precision = mean(fold_precision, na.rm=TRUE),
  recall = mean(fold_recall, na.rm=TRUE),
  accuracy = mean(fold_accuracy, na.rm=TRUE)
))
accuracy_tr <- results_logreg$accuracy 
recall_tr <- results_logreg$recall
precision_tr <- results_logreg$precision 
print(c(accuracy_tr, recall_tr, precision_tr))
#[1] 0.9599953 1.0000000 0.9268588




saveRDS(final_model, "results/class_GLM_model_outbreak6.rds")
write_csv(class_GLM_optparam, "results/class_GLM_optparam_outbreak6.csv")
write.csv(c(accuracy_tr, recall_tr, precision_tr), "results/class_GLM_train_acc-res-prec-outbreak6.csv", row.names=FALSE)

############# LOAD IN TRAINING RESULTS AND CREATE TABLE ###################
rm(list=ls())
outbreak_tune_results <- data.frame(threshold = numeric(), model = character(), accuracy = numeric(), recall = numeric(), precision = numeric())
for(o in c(2,4,6)) {
  for(mod in c("tree", "rf", "xgb", "GLM")) {
    filename <- paste("results/class_", mod, "_train_acc-res-prec-outbreak", o, ".csv", sep="")
    res <- read.csv(filename)
    newline <- data.frame(threshold = o, model = mod, accuracy = res$x[1], recall = res$x[2], precision = res$x[3])
    outbreak_tune_results<-rbind(outbreak_tune_results, newline)
  }
}

print(outbreak_tune_results)
# threshold model  accuracy    recall precision
# 1          2  tree 0.9151261 0.9588235 0.8866364
# 2          2    rf 0.9561345 0.9588235 0.9544655
# 3          2   xgb 0.9648739 0.9941176 0.9409013
# 4          2   GLM 0.8944538 0.9588235 0.8538497
# 5          4  tree 0.9421747 0.9823529 0.9078070
# 6          4    rf 0.9795747 0.9819853 0.9780358
# 7          4   xgb 0.9738605 0.9941176 0.9560716
# 8          4   GLM 0.9273848 1.0000000 0.8716249
# 9          6  tree 0.9284827 0.9764706 0.8935704
# 10         6    rf 0.9857096 0.9709150 1.0000000
# 11         6   xgb 0.9799160 0.9823529 0.9774510
# 12         6   GLM 0.9599953 1.0000000 0.9268588
write.csv(outbreak_tune_results,"results/outbreak_tune_results.csv", row.names=FALSE)
