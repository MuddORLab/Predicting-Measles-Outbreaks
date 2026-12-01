# SET WORKING DIRECTORY TO THE DIRECTORY WHERE THIS FILE IS STORED.
rm(list = ls())
source("1.LoadLibraries.R")

# 1. Load training and testing data
test  <- read_csv("intermed_class_data/testclass.csv")
train <- read_csv("intermed_class_data/trainclass_smote.csv")
folds <- readRDS("intermed_class_data/folds_class.rds")

# 2. Load saved models
rforest_model <- readRDS("results/class_rf_model.rds")
boost_model   <- readRDS("results/class_xgb_model.rds")

# 3. Load important variables
importance_vars_rf <- read.csv("results/class_rf_important_vars.csv", row.names = 1)
importance_vars_rf <- rownames(importance_vars_rf)[1:10]   # top 10 features in random forest

importance_vars_xgb <- read_csv("results/class_xgb_important_vars.csv")
importance_vars_xgb <- importance_vars_xgb$"Feature"[1:10]   # top 10 features in xgb boost
# This was originally, but im unsure if this is correct
# importance_vars_xgb <- importance_vars_xgb$"Feature"[2:12]

combined_importance_vars <- list(importance_vars_rf, importance_vars_xgb)
common_vars              <- Reduce(intersect, combined_importance_vars)

# 4. Load optimal parameters
# setting up variables for SHAP analysis
y_test <- as.numeric(as.character(train$outbreak))

# Loading optimal parameters saved by files 6 and 7
class_rf_optparam  <- read_csv("results/class_rf_optparam.csv")
class_xgb_optparam <- read_csv("results/class_xgb_optparam.csv")

# 5. Predictions on test set
# Random Forest variables
c       <- class_rf_optparam$cutoff
cutoff  <- c(c, 1-c)
pred_rf <- predict(rforest_model, newdata = test, type = "class", cutoff = c(c, 1-c))
prob_rf <- predict(rforest_model, newdata = test, type = "prob")[, "1"]   # predicted probability of outbreak

# XGBoost variables
cutoff_xgb <- class_xgb_optparam$cutoff
X_train    <- as.matrix(train[, names(train) != "outbreak"])
y_train    <- as.numeric(train$outbreak)

X_test <- as.matrix(test[, names(test) != "outbreak"])
y_test <- as.numeric(test$outbreak)

dtrain <- xgb.DMatrix(data = X_train, label = y_train)
dtest  <- xgb.DMatrix(data = X_test,  label = y_test)

prob_xgb <- predict(boost_model, dtest)   # predicted probability of outbreak
pred_xgb <- as.integer(prob_xgb >= cutoff_xgb)

# 6. Random Forest SHAP values
feat       <- setdiff(names(test), "outbreak")   # getting all features besides outbreak
X_train_df <- as.data.frame(train[, feat])       # predictors the forest was trained on
X_expl     <- as.data.frame(test[, feat])        # rows to explain (test set)

unified <- randomForest.unify(rforest_model, X_train_df)
ts      <- treeshap(unified, X_expl)
shp_rf  <- shapviz(ts, X = X_expl)

X <- get_feature_values(shp_rf)

# may need to add more predictors depending on beeswarm plot produced without logging predictor shap values
log_vars <- intersect(c("enrollment", "density", "population"),
                      colnames(shp_rf))

for (v in log_vars) {
  X[[v]] <- log1p(X[[v]])   # log1p = log(1 + x); avoids -Inf if any value is 0
}

shp_rf_log <- shapviz(
  get_shap_values(shp_rf),
  X        = X,
  baseline = get_baseline(shp_rf)
)

# 7. Random Forest beeswarm plot
sv_importance(shp_rf_log, kind = "beeswarm", max_display = 10) +
  ggtitle("Random Forest: Common Variable Directionality") +
  theme(
    axis.text.y  = element_text(size = 13),   # feature name labels on y-axis
    axis.text.x  = element_text(size = 12),
    axis.title.x = element_text(size = 13),   # "SHAP value" axis label
    plot.title   = element_text(size = 13, face = "bold"),
    legend.text  = element_text(size = 11),   # colorbar tick labels
    legend.title = element_text(size = 12)
  )

# 8. Random Forest waterfall plots
# Waterfall plots for incorrect predictions
vect <- as.vector(as.matrix(pred_rf))   # converts entire grid into one long basic vector

# False negatives of Random Forest
fn_ids <- which(y_test == 1 & vect < cutoff)
length(fn_ids)

# One waterfall plot per false negative 
for (id in fn_ids) {
  print(
    sv_waterfall(shp_rf_log, row_id = id, max_display = 20) +
      ggtitle(sprintf("Random Forest False Negative — test row %d  (p = %.3f)",
                      id, prob_rf[id]))
  )
}

# False positives of Random Forest
fp_ids <- which(y_test == 0 & vect >= cutoff)
length(fp_ids)

# One waterfall plot per false positive 
for (id in fp_ids) {
  print(
    sv_waterfall(shp_rf_log, row_id = id, max_display = 20) +
      ggtitle(sprintf("Random Forest False Positive — test row %d  (p = %.3f)",
                      id, prob_rf[id]))
  )
}

# 9. XGBoost SHAP values
shp_xgb  <- shapviz(boost_model, X_pred = X_test, X = as.data.frame(X_test))
X        <- get_feature_values(shp_xgb)
log_vars <- intersect(c("enrollment", "density", "population"), colnames(shp_xgb))

for (v in log_vars) {
  X[[v]] <- log1p(X[[v]])   # log1p = log(1 + x); avoids -Inf if any value is 0
}

shp_xgb_log <- shapviz(
  get_shap_values(shp_xgb),
  X        = X,
  baseline = get_baseline(shp_xgb)
)

# changing feature names
# shp_log_vars <- shp_log[, vars]
# colnames(shp_log_vars) <- c("K-12 enrollment",
#                             "increase in \n overweight/obese \n from 2014",
#                             "% \"Black\" residents",
#                             "estimated % of \n multi unit housing",
#                             "% of residents \n age 65 and older",
#                             "density",
#                             "has had cancer",
#                             "population",
#                             "uninsure %",
#                             "% of housing burden",
#                             "% \"Other Race\" \n residents")

# 10. XGBoost beeswarm plot
sv_importance(shp_xgb_log, kind = "beeswarm", max_display = 15) +
  ggtitle("Boost Tree: Common Predictors Directionality") +
  theme(
    axis.text.y  = element_text(size = 13),   # feature name labels on y-axis
    axis.text.x  = element_text(size = 12),
    axis.title.x = element_text(size = 13),   # "SHAP value" axis label
    plot.title   = element_text(size = 13, face = "bold"),
    legend.text  = element_text(size = 11),   # colorbar tick labels
    legend.title = element_text(size = 12)
  )

# 11. XGBoost waterfall plots
fn_ids <- which(y_test == 1 & pred_xgb < cutoff_xgb)
length(fn_ids)

# One waterfall plot per false negative 
for (id in fn_ids) {
  print(
    sv_waterfall(shp_xgb_log, row_id = id, max_display = 20) +
      ggtitle(sprintf("Boost False Negative — test row %d  (p = %.3f)",
                      id, prob_xgb[id]))
  )
}

# False Positive - XGBoost
fp_ids <- which(y_test == 0 & pred_xgb >= cutoff_xgb)
length(fp_ids)

# One waterfall plot per false positive 
for (id in fp_ids) {
  print(
    sv_waterfall(shp_xgb_log, row_id = id, max_display = 20) +
      ggtitle(sprintf("Boost False Positive — test row %d  (p = %.3f)",
                      id, prob_xgb[id]))
  )
}
