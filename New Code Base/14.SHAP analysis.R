# SET WORKING DIRECTORY TO THE DIRECTORY WHERE THIS FILE IS STORED.
## COMMENTING ADDED BY CLAUDE.

# =============================================================================
# SHAP ANALYSIS: Random Forest and XGBoost outbreak classifiers
# -----------------------------------------------------------------------------
# Purpose:
#   1. Load the trained Random Forest (RF) and XGBoost models and the test data.
#   2. Identify the most important variables in each model and which are shared.
#   3. Re-create each model's test-set confusion matrix (sanity check).
#   4. Compute SHAP values and make (a) beeswarm plots showing the direction of
#      each variable's effect, and (b) waterfall plots that explain individual
#      misclassified counties (false negatives / false positives).
#
# SHAP-related packages used (loaded in 1.LoadLibraries.R, which must load them):
#   - treeshap  : fast, exact TreeSHAP for tree ensembles.
#                 Functions used: randomForest.unify(), treeshap()
#   - shapviz   : a common container ("shapviz" object) for SHAP values plus
#                 plotting helpers.
#                 Functions used: shapviz(), get_feature_values(),
#                 get_shap_values(), get_baseline(), sv_importance(),
#                 sv_waterfall()
#   - xgboost   : xgb.DMatrix() and predict(); shapviz() can compute SHAP values
#                 for xgboost models directly through it.
#   - randomForest : the RF model class (predict(type = "class", cutoff = ...)).
# =============================================================================

# SET WORKING DIRECTORY TO THE DIRECTORY WHERE THIS FILE IS STORED.
rm(list=ls())                      # clear the environment so nothing stale leaks in
source("1.LoadLibraries.R")        # loads all required packages (readr, randomForest,
# xgboost, treeshap, shapviz, ggplot2, ...)

# ---- Load data ---------------------------------------------------------------
test <- read_csv("intermed_class_data/testclass.csv")            # held-out test set (original class balance)
train <- read_csv("intermed_class_data/trainclass_smote.csv")    # training set after SMOTE oversampling
folds <- readRDS("intermed_class_data/folds_class.rds")          # CV folds (not used further in this script)
traincounty <- read.csv("intermed_class_data/traincounty.csv")
testcounty <- read.csv("intermed_class_data/testcounty.csv")

# ---- Loading models ----------------------------------------------------------
rforest_model <- readRDS("results/class_rf_model.rds")           # fitted randomForest object
boost_model <- readRDS("results/class_xgb_model.rds")            # fitted xgboost booster

# ---- Importance variables of the models --------------------------------------
importance_vars_rf <- read.csv("results/class_rf_important_vars.csv")
importance_vars_rf <- importance_vars_rf[1:10,1] # top 10 features in rf (first column = variable names,
                                                  # assumed already sorted by importance)
print(importance_vars_rf)

# [1] "ep_otherrace"    "enrollment"      "density"         "population"      "ep_age65"        "ep_aian"         "ep_asian"       
# [8] "ep_hburd"        "ep_crowd"        "cvd_no_pct_diff"


importance_vars_xgb <- read.csv("results/class_xgb_important_vars.csv")
importance_vars_xgb <- importance_vars_xgb$"Feature"[1:10] #top 10 features in xgb boost
print(importance_vars_xgb)

# [1] "cvd_no_pct_diff"                  "enrollment"                       "overweight_or_obese_yes_pct_diff"
# [4] "ep_otherrace"                     "ep_aian"                          "any_cancer_yes"                  
# [7] "ep_nhpi"                          "ep_age65"                         "pct_black"                       
# [10] "density"   

# Variables that appear in the top 10 of BOTH models.
combined_importance_vars <- list(importance_vars_rf, importance_vars_xgb)
common_vars <- Reduce(intersect, combined_importance_vars) # Reduce(intersect, list) = intersection of all list elements
print(common_vars)

#[1] "ep_otherrace"    "enrollment"      "density"         "ep_age65"        "ep_aian"         "cvd_no_pct_diff"

# ---- Setting up variables for SHAP analysis ----------------------------------
y_test  <- as.numeric(test$outbreak)   # true test labels as numbers (0/1)
# NOTE: if `outbreak` were a factor, as.numeric() would give 1/2, not 0/1

# ---- Random Forest: predictions on the test set ------------------------------
params_rf <- read.csv("results/class_rf_optparam.csv")  # tuned hyperparameters, including the decision cutoff
cu <- params_rf$cutoff                                   # tuned cutoff for class "0"
cutoff <- c(cu, 1-cu)                                     # randomForest wants one cutoff per class: (class 0, class 1)
# type = "class" returns the predicted class label; `cutoff` sets the vote-share
# threshold per class (class with the largest vote/cutoff ratio wins).
pred_rf <- predict(rforest_model, newdata = test, type = "class", cutoff=c(cu, 1-cu))
prob_rf <- predict(rforest_model, newdata=test, type = "prob", cutoff=c(cu, 1-cu))[,2]
rforest_table <- table(Actual = y_test, Predicted = pred_rf)   # confusion matrix
print(rforest_table)

### Confusion Matrix should match that in file 6.ClassificationRandomForestAnalysis.r
#         Predicted
# Actual  0  1
# 0       58  0
#1        3  0

# ---- XGBoost: predictions on the test set ------------------------------------
params_xgb <- read.csv("results/class_xgb_optparam.csv")  # tuned hyperparameters, including the cutoff
cutoff_xgb <- params_xgb$cutoff                           # probability threshold for predicting class 1
X_train <- as.matrix(train[, names(train) != "outbreak"]) # xgboost needs a numeric matrix of predictors
y_train <- as.numeric(train$outbreak)

X_test  <- as.matrix(test[, names(test) != "outbreak"])


dtrain  <- xgb.DMatrix(data = X_train, label = y_train)   # xgboost's optimized data container (training)
dtest   <- xgb.DMatrix(data = X_test,  label = y_test)    # same for test data
# predict() on a binary:logistic booster returns probabilities; threshold at the tuned cutoff to get 0/1 classes
pred_xgb <- as.integer(predict(boost_model, dtest) >= cutoff_xgb)
prob_xgb <- predict(boost_model, dtest)   # predicted probability of outbreak

boost_table <- table(Actual = y_test, Predicted = pred_xgb)
print(boost_table)
### Confusion Matrix should match that in file 7.ClassificationXGBoostAnalysis.R
#         Predicted
# Actual  0  1
# 0       58  0
# 1       1  2

# =============================================================================
# RANDOM FOREST SHAP
# =============================================================================
feat       <- setdiff(names(test), "outbreak")  # getting all features besides outbreak
X_train_df <- as.data.frame(train[, feat])      # predictors the forest was trained on (plain data.frame, not tibble)
X_expl     <- as.data.frame(test[, feat])       # rows to explain (test set)

# randomForest.unify() [treeshap]: converts a fitted randomForest object into
# treeshap's "unified" tree representation. It needs the TRAINING data so that
# it can compute the per-node cover (how many training rows fall in each node),
# which TreeSHAP uses to handle features that are "absent" from a coalition.
unified <- randomForest.unify(rforest_model, X_train_df)

# treeshap() [treeshap]: computes exact TreeSHAP values for every row of X_expl
# (here the test set). Each value is that feature's contribution to moving that
# county's prediction away from the average prediction. Setting
# interactions = TRUE would also compute pairwise SHAP interaction values (slower).
ts      <- treeshap(unified, X_expl)  # treeshap(unified, X_expl, interactions = TRUE)

# shapviz() [shapviz]: wraps the SHAP values in a "shapviz" object, pairing them
# with the original feature values (X) so plots can colour points by feature
# value. shapviz() has a method for treeshap objects, so the SHAP matrix and
# baseline (the expected/average model output) are pulled from `ts` automatically.
shp_rf  <- shapviz(ts, X = X_expl)

# get_feature_values() [shapviz]: extracts the feature-value data.frame stored
# in the shapviz object (used below so we can transform it).
X <- get_feature_values(shp_rf)

# Variables like enrollment/density/population are extremely right-skewed, so on
# a beeswarm plot the colour scale would be dominated by a few huge counties.
# We log-transform ONLY the feature values (colours), not the SHAP values, so the
# colour gradient is readable. The SHAP values themselves are unchanged.
# may need to add more predictors depending on beeswarm plot produced without logging predictor shap values
log_vars <- intersect(c("enrollment", "density", "population"),
                      colnames(shp_rf))   # colnames() works on shapviz objects; intersect() guards against missing columns

for (v in log_vars) {
  X[[v]] <- log1p(X[[v]])   #log1p = log(1 + x); avoids -Inf if any value is 0
}

# Rebuild a shapviz object using the ORIGINAL SHAP values and baseline
# (get_shap_values(), get_baseline() [shapviz]) but the log-transformed feature values.
shp_rf_log <- shapviz(
  get_shap_values(shp_rf),
  X        = X,
  baseline = get_baseline(shp_rf)
)

# sv_importance() [shapviz]: global importance plot. kind = "beeswarm" shows one
# dot per county per feature: x-position = SHAP value (push toward / away from
# predicting an outbreak), colour = the feature's value (low -> high). This is
# what reveals the DIRECTION of each variable's effect. (The default kind = "bar"
# would show only mean |SHAP|.) max_display limits to the top N features.
# The result is a ggplot object, so ggtitle()/theme() can be added with `+`.
p <- sv_importance(shp_rf_log, kind = "beeswarm", max_display = 10) +
  ggtitle("Random Forest: Common Variable Directionality") +
  theme(
    axis.text.y  = element_text(size = 13),   # feature name labels on y-axis
    axis.text.x  = element_text(size = 12),
    axis.title.x = element_text(size = 13),   # "SHAP value" axis label
    plot.title   = element_text(size = 13, face = "bold"),
    legend.text  = element_text(size = 11),   # colorbar tick labels
    legend.title = element_text(size = 12)
  )

ggsave("results/class_rf_beeswarm.png", plot = p, width = 8, height = 6, dpi = 300)


# ---- Waterfall plots for incorrect predictions (RF) --------------------------
# vect <- as.vector(as.matrix(pred_rf)) #converts entire grid into one long basic vector
# # NOTE: pred_rf holds predicted CLASS labels (type = "class"), not probabilities,
# # so the comparisons against `cutoff` below and the "p = %.3f" in the titles may
# # not behave as intended. Use predict(..., type = "prob")[, 2] if you want probabilities.
vect <- as.vector(as.matrix(prob_rf))

#False negatives of Random Forest (truly an outbreak, predicted no outbreak)
fn_ids <- which(y_test == 1 & vect < cu)  # row indices of false negatives
length(fn_ids)    # how many there are
### SHOULD BE TWO




#fn_id[] will need to be changed
for(idx in 1:length(fn_ids)) {
# sv_waterfall() [shapviz]: explains ONE observation (row_id). Starting from the
# baseline (average prediction), each bar shows how a feature's SHAP value pushes
# the prediction up or down, ending at this county's final prediction.
# max_display collapses less important features into one "other features" bar.
fncounty <- str_to_title(testcounty[fn_ids[idx],])
filename <- paste("results/class_rf_shapFN_", fncounty, "_plot.png", sep="")

layout(matrix(c(1, length(fn_ids)), nrow = 1))
#sv_waterfall(shp_rf_log, row_id = fn_ids[idx], max_display = 20) +
#  ggtitle(sprintf("RF Dallam False negative — test row %d  (p = %.3f)", fn_ids[idx], pred_rf[fn_ids[idx]]))
p <- sv_waterfall(shp_rf_log, row_id = fn_ids[idx], max_display = 20) +
  ggtitle(sprintf("Random Forest False Negative — %s County (p = %.3f)", fncounty, prob_rf[fn_ids[idx]]))
ggsave(filename, plot = p, width = 10, height = 6, dpi = 300)
}
#sv_waterfall(shp_rf_log, row_id = fn_ids[2], max_display = 20) +
#  ggtitle(sprintf("RF Ector False negative — test row %d  (p = %.3f)", fn_ids[2], pred_rf[fn_ids[2]]))

#False positives of Random Forest (no outbreak, predicted outbreak)
fp_ids <- which(y_test == 0 & vect >= cu)
length(fp_ids)
for(idx in 1:length(fn_ids)) {
  # sv_waterfall() [shapviz]: explains ONE observation (row_id). Starting from the
  # baseline (average prediction), each bar shows how a feature's SHAP value pushes
  # the prediction up or down, ending at this county's final prediction.
  # max_display collapses less important features into one "other features" bar.
  fpcounty <- str_to_title(testcounty[fp_ids[idx],])
  filename <- paste("results/class_rf_shapFP_", fpcounty, "_plot.png", sep="")
  p <- sv_waterfall(shp_rf_log, row_id = fp_ids[idx], max_display = 20) +
    ggtitle(sprintf("Random Forest False Positive — %s County (p = %.3f)", fpcounty, prob_rf[fp_ids[idx]]))
  ggsave(filename, plot = p, width = 10, height = 6, dpi = 300)
}

#sv_waterfall(shp_rf_log, row_id = fp_ids[idx], max_display = 20) +
#  ggtitle(sprintf("FP Moore — test row %d  (p = %.3f)", fp_ids[idx], pred_rf[fp_ids[idx]]))

# =============================================================================
# XGBOOST SHAP
# =============================================================================
# shapviz() [shapviz] has a method for xgboost boosters: it internally calls
# predict(..., predcontrib = TRUE) on X_pred to obtain the SHAP values (these are
# on the log-odds scale for a logistic objective) and extracts the baseline.
#   X_pred = numeric matrix the booster predicts on
#   X      = data.frame of feature values used for plot colouring
shp_xgb <- shapviz(boost_model, X_pred = X_test, X = as.data.frame(X_test))
X <- get_feature_values(shp_xgb)   # [shapviz] feature values, to be log-transformed below
log_vars <- intersect(c("enrollment", "density", "population"), colnames(shp_xgb))
for (v in log_vars) {
  X[[v]] <- log1p(X[[v]])   # log1p = log(1 + x); avoids -Inf if any value is 0
}

# Rebuild shapviz object: same SHAP values/baseline, log-scaled feature values for colours.
shp_xgb_log <- shapviz(
  get_shap_values(shp_xgb),   # [shapviz] SHAP matrix
  X        = X,
  baseline = get_baseline(shp_xgb)   # [shapviz] expected model output (log-odds)
)

#changing feature names (optional: relabel features for publication-quality plots)
# shp_log_vars <- shp_log[, vars]      # subsetting a shapviz object by columns keeps only those features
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

# Beeswarm importance plot for XGBoost (see the RF version above for how to read it).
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

# ---- Waterfall plots - XGB ---------------------------------------------------
#CAUTION: ids for false negatives and false positives will be different after rerunning
# NOTE: the waterfall calls below use `shp_log_vars`, which is only defined in the
# commented-out block above. Unless you un-comment that block, they will error;
# `shp_xgb_log` is probably what you want. Also, pred_xgb is a 0/1 class vector
# (not a probability), so "p = %.3f" will print 0.000 or 1.000, and comparing it to
# cutoff_xgb is equivalent to comparing the class to the cutoff.

#False Negatives - XGBoost
fn_ids <- which(y_test == 1 & pred_xgb < cutoff_xgb)  # true outbreaks that were predicted as 0
length(fn_ids)
idx <- 1

# sv_waterfall() [shapviz]: per-county explanation, as for the RF above.
sv_waterfall(shp_log_vars, row_id = fn_ids[idx], max_display = 20) +
  ggtitle(sprintf("Boost Dallam False Negative — test row %d  (p = %.3f)", fn_ids[idx], pred_xgb[fn_ids[idx]]))

sv_waterfall(shp_log_vars, row_id = fn_ids[2], max_display = 20) +
  ggtitle(sprintf("Boost Lamar False Negative — test row %d  (p = %.3f)", fn_ids[2], pred_xgb[fn_ids[2]]))

#False Positive - XGBoost
fp_ids <- which(y_test == 0 & pred_xgb >= cutoff_xgb)  # non-outbreaks that were predicted as 1
length(fp_ids)
idx <- 1

sv_waterfall(shp_log_vars, row_id = fp_ids[idx], max_display = 20) +
  ggtitle(sprintf("Boost Howard False Positive — test row %d  (p = %.3f)", fp_ids[idx], pred_xgb[fp_ids[idx]]))

sv_waterfall(shp_log_vars, row_id = fp_ids[2], max_display = 20) +
  ggtitle(sprintf("Boost Moore False Positive — test row %d  (p = %.3f)", fp_ids[2], pred_xgb[fp_ids[2]]))
