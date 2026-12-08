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
#   5. Examine variable interactions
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
# predict() on a binary:logistic booster returns probabilities; 
# threshold at the tuned cutoff to get 0/1 classes
pred_xgb <- as.integer(predict(boost_model, dtest) >= cutoff_xgb)
prob_xgb <- predict(boost_model, dtest)   # predicted probability of outbreak

boost_table <- table(Actual = y_test, Predicted = pred_xgb)
print(boost_table)
### Confusion Matrix should match that in file 7.ClassificationXGBoostAnalysis.R
#         Predicted
# Actual  0  1
# 0       58  0
# 1       1  2

# ==========================================================================
# CLEAN VARIABLE NAMES - KEEP ADDING TO THIS LIST AS NEW VARIABLES EMERGE
# +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
var_labels_all <- c(
  ep_otherrace    = "% \"Other Race\" residents",
  ep_nhpi         = "% Native Hawaiian or \nOther Pacific Islander residents",
  ep_aian         = "% American Indian /\nAlaska Native residents",
  ep_age65        = "% residents age 65\nand older",
  ep_asian        = "% Asian residents",         
  ep_hburd        = "% experiencing \nhousing cost burden",      
  ep_crowd        = "% in crowded housing",          
  enrollment      = "K-12 enrollment (log)",
  density         = "Population density (log)",
  population      = "Population (log)",
  cvd_no_pct_diff = "% change from 2014 in \n% without cardiovascular disease",
  heart_disease_no_pct_diff        = "% change from 2014 in \n% without heart disease",
  diabetes_status_yes_pct_diff     = "% change from 2014 in \n% with diabetes",
  overweight_or_obese_yes_pct_diff = "% change from 2014 in \n% overweight or obese",
  any_cancer_yes  = "% that have had cancer",             
  cve             = "Conscientious Vaccine Exemption rate",
  pct_uninsured   = "% lacking health insurance",
  pct_black       = "% Black residents",
  pct_hispanic    = "% Hispanic residents",
  ep_unemp = "% unemployed",
  ep_sngpnt = "% single-parent households\nwith children under 18",
  pct_poverty = "% living in poverty",
  ep_disabl = "% disabled",
  pct_white = "% White",
  ep_limeng = "% with limited English",
  ep_twomore = "% \"Two or More Races\" residents"
)
#var_labels_wf <- sub(" \\(log\\)$", "", var_labels_all)   # waterfalls show real (unlogged) values


# =============================================================================
# RANDOM FOREST SHAP
# =============================================================================
feat       <- setdiff(names(test), "outbreak")  # getting all features besides outbreak
X_train_df <- as.data.frame(train[, feat])      # predictors the forest was trained on (plain data.frame, not tibble)
X_expl     <- as.data.frame(test[, feat])       # rows to explain (test set)

##################################################################################
#### DEFAULT PLOTTING SETTINGS SELECTING IMPORTANT VARIABLES BASED ON SHAP 
#### VALUES CALCULATED ON TEST SET, RATHER THAN IMPORTANCE_VARS_RF WHICH WERE
#### IDENTIFIED BY RANDOM.FOREST ON THE TRAINING SET.
###################################################################################

# randomForest.unify() [treeshap]: converts a fitted randomForest object into
# treeshap's "unified" tree representation. It needs the TRAINING data so that
# it can compute the per-node cover (how many training rows fall in each node),
# which TreeSHAP uses to handle features that are "absent" from a coalition.
unified <- randomForest.unify(rforest_model, X_train_df)

# treeshap() [treeshap]: computes exact TreeSHAP values for every row of X_expl
# (here the test set). Each value is that feature's contribution to moving that
# county's prediction away from the average prediction. Setting
# interactions = TRUE would also compute pairwise SHAP interaction values (slower).
ts_rf      <- treeshap(unified, X_expl, interactions=TRUE)  # treeshap(unified, X_expl, interactions = TRUE)

# shapviz() [shapviz]: wraps the SHAP values in a "shapviz" object, pairing them
# with the original feature values (X) so plots can colour points by feature
# value. shapviz() has a method for treeshap objects, so the SHAP matrix and
# baseline (the expected/average model output) are pulled from `ts` automatically.
shp_rf  <- shapviz(ts_rf, X = X_expl)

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

Xnew <- X
for (v in log_vars) {
  Xnew[[v]] <- log1p(X[[v]])   #log1p = log(1 + x); avoids -Inf if any value is 0
}


# Rebuild a shapviz object using the ORIGINAL SHAP values and baseline
# (get_shap_values(), get_baseline() [shapviz]) but the log-transformed feature values.
# shp_rf_log <- shapviz(
#   get_shap_values(shp_rf),
#   X        = X,
#   baseline = get_baseline(shp_rf),
#   interactions = TRUE
# )


shp_rf_log   <- shp_rf
shp_rf_log$X <- Xnew


# sv_importance() [shapviz]: global importance plot. kind = "beeswarm" shows one
# dot per county per feature: x-position = SHAP value (push toward / away from
# predicting an outbreak), colour = the feature's value (low -> high). This is
# what reveals the DIRECTION of each variable's effect. (The default kind = "bar"
# would show only mean |SHAP|.) max_display limits to the top N features.
# The result is a ggplot object, so ggtitle()/theme() can be added with `+`.

imp_rf_shap <- sv_importance(shp_rf_log, kind = "no")   # mean |SHAP| per feature, sorted high to low
top10_shap <- names(imp_rf_shap)[1:10]                  # names of the top ten
print(top10_shap)

# [1] "enrollment"                       "density"                         
# [3] "ep_otherrace"                     "population"                      
# [5] "overweight_or_obese_yes_pct_diff" "cvd_no_pct_diff"                 
# [7] "ep_aian"                          "heart_disease_no_pct_diff"       
# [9] "ep_age65"                         "diabetes_status_yes_pct_diff"   


p <- sv_importance(shp_rf_log, kind = "beeswarm", max_display = 10) +
  scale_y_discrete(labels = var_labels_all) +
  ggtitle("Random Forest: Beeswarm Using SHAP Values on Testing Set") +
  theme(
    axis.text.y  = element_text(size = 13),   # feature name labels on y-axis
    axis.text.x  = element_text(size = 12),
    axis.title.x = element_text(size = 13),   # "SHAP value" axis label
    plot.title   = element_text(size = 13, face = "bold"),
    legend.text  = element_text(size = 11),   # colorbar tick labels
    legend.title = element_text(size = 12)
  )

ggsave("results/class_rf_beeswarm_SHAPtest.png", plot = p, width = 10, height = 6, dpi = 300)

# ---- Waterfall plots for incorrect predictions (RF) --------------------------
# vect <- as.vector(as.matrix(pred_rf)) #converts entire grid into one long basic vector
# # NOTE: pred_rf holds predicted CLASS labels (type = "class"), not probabilities,
# # so the comparisons against `cutoff` below and the "p = %.3f" in the titles may
# # not behave as intended. Use predict(..., type = "prob")[, 2] if you want probabilities.
vect <- as.vector(as.matrix(prob_rf))


### HELPER FUNCTIONS FOR AXIS LABELS ###
# Top-n variables for ONE row, ranked by |SHAP| (the same ten sv_waterfall displays)
top_features <- function(shp, row, n = 10) {
  s <- get_shap_values(shp)[row, ]
  names(sort(abs(s), decreasing = TRUE))[seq_len(n)]
}

# Waterfall tick labels look like "variable = value": swap only the variable part.
# The " = " anchor stops one variable name matching part of another.
make_relabel <- function(labels) {
  function(x) {
    for (v in names(labels)) {
      pre <- paste0(v, " = ")
      hit <- startsWith(x, pre)
      x[hit] <- paste0(labels[[v]], " = ", substring(x[hit], nchar(pre) + 1))
    }
    x
  }
}

# Same name-swapping relabeler as before, plus a clean label for the combined bar
make_relabel_fixed <- function(labels) {
  base <- make_relabel(labels)
  function(x) sub("^Other features = NA$", "All other features", base(x))
}

relabel_wf <- make_relabel_fixed(var_labels_all)

# Format of the value part of each label (3 significant digits, thousands separators)
fmt_feat <- function(z) {
  if (is.numeric(z)) formatC(z, digits = 3, format = "fg", big.mark = ",") else as.character(z)
}

# One waterfall; warns about any top-ten variable that has no publication label yet
wf_plot <- function(shp, row, title) {
  miss <- setdiff(top_features(shp, row), names(var_labels_all))
  if (length(miss)) message("Add labels for: ", paste(miss, collapse = ", "))
  sv_waterfall(shp, row_id = row, max_display = 10, format_feature = fmt_feat) +
    scale_y_discrete(labels = relabel_wf) +
    ggtitle(title) +
    theme(axis.text.y  = element_text(size = 12),
          axis.text.x  = element_text(size = 12),
          axis.title.x = element_text(size = 13),
          plot.title   = element_text(size = 13, face = "bold"))
}

# Loop over a set of counties, save each plot, and return each county's top-ten list
save_waterfalls <- function(ids, shp, probs, model, type, prefix, tag) {
  tops <- list()
  for (id in ids) {
    county <- str_to_title(testcounty[[1]][id])   # [[1]] returns a plain string, not a 1-row data frame
    p <- wf_plot(shp, id,
                 sprintf("%s %s: %s County (p = %.3f) \nTop SHAP Values on Test Data", model, type, county, probs[id]))
    ggsave(paste0("results/", prefix, "_shap", tag, "_", gsub(" ", "_", county), "_SHAPtest_plot.png"),
           plot = p, width = 10, height = 6, dpi = 300, bg = "white")
    tops[[county]] <- top_features(shp, id)
  }
  invisible(tops)
}







#False negatives of Random Forest (truly an outbreak, predicted no outbreak)
fn_ids <- which(y_test == 1 & vect < cu)  # row indices of false negatives
length(fn_ids)    # how many there are
### SHOULD BE TWO

if (length(fn_ids) >0) {tops_rf_fn <- save_waterfalls(fn_ids, shp_rf_log, prob_rf, "Random Forest", "False Negative", "class_rf", "FN")}


fp_ids <- which(y_test == 0 & vect >= cu); 
length(fp_ids) # SHOULD BE TWO
if(length(fp_ids)>0) {tops_rf_fp <- save_waterfalls(fp_ids, shp_rf_log, prob_rf, "Random Forest", "False Positive", "class_rf", "FP")}


##################################################################################
# =============================================================================
# RANDOM FOREST SHAP CONTINUED -- WATERFALLS OF FALSE CLASSIFICATIONS
# =============================================================================
#### SELECTING IMPORTANT VARIABLES BASED ON IMPORTANCE_VARS_RF WHICH WERE
#### IDENTIFIED BY RANDOM.FOREST ON THE TRAINING SET.
###################################################################################

# Waterfalls restricted to a FIXED set of variables.
# sv_waterfall() always picks the top ten by |SHAP| for that row, so it can't be told
# which variables to show. Instead we build a one-row shapviz holding only `vars`
# plus one "Other features" column that sums the dropped contributions. The plot
# then still starts at the baseline and ends at the model's prediction.
subset_shp <- function(shp, row, vars) {
  S     <- get_shap_values(shp)
  X     <- get_feature_values(shp)
  other <- setdiff(colnames(S), vars)
  S_i   <- cbind(S[row, vars, drop = FALSE], `Other features` = sum(S[row, other]))
  X_i   <- X[row, vars, drop = FALSE]
  X_i[["Other features"]] <- NA            # no single value to display for this bar
  shapviz(S_i, X = X_i, baseline = get_baseline(shp))
}



wf_plot_fixed <- function(shp, row, vars, labels, title) {
  suppressMessages(                        # hides "Scale for y is already present"
    sv_waterfall(subset_shp(shp, row, vars), row_id = 1,
                 max_display = length(vars) + 1) +
      scale_y_discrete(labels = make_relabel_fixed(labels)) +
      ggtitle(title) +
      theme(axis.text.y  = element_text(size = 12),
            axis.text.x  = element_text(size = 12),
            axis.title.x = element_text(size = 13),
            plot.title   = element_text(size = 13, face = "bold"))
  )
}

save_waterfalls_fixed <- function(ids, shp, vars, labels, probs, model, type, prefix, tag) {
  for (id in ids) {
    county <- str_to_title(testcounty[[1]][id])
    p <- wf_plot_fixed(shp, id, vars, labels,
                       sprintf("%s %s: %s County (p = %.3f) \nSHAP on Test Data using Important Variables from Training", model, type, county, probs[id]))
    ggsave(paste0("results/", prefix, "_shap", tag, "_", gsub(" ", "_", county),
                  "_SHAPtest_trainimp_plot.png"),
           plot = p, width = 10, height = 6, dpi = 300, bg = "white")
  }
}




# Beeswarm: only the ten variables the forest ranked highest on the TRAINING data.
# shapviz objects can be subset by column; features are still ordered by mean |SHAP|.
p <- sv_importance(shp_rf_log[, importance_vars_rf], kind = "beeswarm", max_display = 10) +
  scale_y_discrete(labels = var_labels_all) +
  ggtitle("Random Forest: Beeswarm of Training-Set Important Variables (SHAP on Testing Set)") +
  theme(axis.text.y  = element_text(size = 13),
        axis.text.x  = element_text(size = 12),
        axis.title.x = element_text(size = 13),
        plot.title   = element_text(size = 13, face = "bold"),
        legend.text  = element_text(size = 11),
        legend.title = element_text(size = 12))
ggsave("results/class_rf_beeswarm_SHAPtest_trainimp.png", plot = p,
       width = 10, height = 6, dpi = 300, bg = "white")

# Waterfalls for the same misclassified counties
fn_ids <- which(y_test == 1 & vect < cu)
fp_ids <- which(y_test == 0 & vect >= cu)
if (length(fn_ids) > 0) save_waterfalls_fixed(fn_ids, shp_rf_log, importance_vars_rf, var_labels_all,
                                              prob_rf, "Random Forest", "False Negative", "class_rf", "FN")
if (length(fp_ids) > 0) save_waterfalls_fixed(fp_ids, shp_rf_log, importance_vars_rf, var_labels_all,
                                              prob_rf, "Random Forest", "False Positive", "class_rf", "FP")

# ==============================================================================
# RANDOM FOREST SHAP CONTINUED: INTERACTIONS
# ==============================================================================


m  <- sv_interaction(shp_rf_log, kind = "no")

# diagonal = each feature's own main effect; re-attach names that diag() strips
md <- setNames(diag(m), rownames(m))

# keep one copy of each unique off-diagonal pair (matrix is symmetric)
m2 <- m
m2[lower.tri(m2, diag = TRUE)] <- NA

pairs <- as.data.frame(as.table(m2))
pairs <- pairs[!is.na(pairs$Freq), ]
names(pairs) <- c("feature_a", "feature_b", "interaction")

# judge each pair against the larger of its two main effects
pairs$own_main <- pmax(md[as.character(pairs$feature_a)],
                       md[as.character(pairs$feature_b)])
pairs$vs_own   <- round(pairs$interaction / pairs$own_main, 3)
pairs$worth    <- ifelse(pairs$vs_own >= 0.1, 1, 0)

print(table(pairs$worth))
#0        1 
#31034    91


pairs <- pairs[order(-pairs$vs_own), ]

worth_pairs <- pairs[which(pairs$worth == 1), ]
print(head(worth_pairs))  # FOR REPRODUCIBILITY
#                     feature_a                                                      feature_b        interaction    own_main   vs_own  worth
#feature_a                                        feature_b  interaction     own_main vs_own worth
#41407                   frequency_of_smoking_every_day                              asthma_status_never 1.693312e-04 0.0004289541  0.395     1
#39118                     general_health_fair_pct_diff                   frequency_of_smoking_every_day 3.181351e-04 0.0009322653  0.341     1
#33617                          all_teeth_removed_65_no                                    arthritis_yes 2.463665e-04 0.0007261317  0.339     1
#51448 last_dentist_visit_within_the_past_year_pct_diff                      binge_drinking_yes_pct_diff 8.725984e-05 0.0002684723  0.325     1
#56471                            ever_had_hiv_test_yes                      current_smoker_yes_pct_diff 7.728176e-05 0.0002388961  0.323     1
#49443                       sexualorientation_straight last_dentist_visit_within_the_past_year_pct_diff 8.992114e-05 0.0002905427  0.309     1


# Shortlist = worth==1, de-duplicated, ranked by vs_own
candidates <- worth_pairs %>%
  #filter(worth == 1) %>%
  mutate(a = as.character(feature_a), b = as.character(feature_b),
         pair = paste(pmin(a, b), pmax(a, b), sep = " <-> ")) %>%
  distinct(pair, .keep_all = TRUE) %>%
  arrange(desc(vs_own))

## STEP 1 — dependence plot per candidate pair
for (i in seq_len(nrow(candidates))) {
  p <- sv_dependence(shp_rf_log, v = candidates$a[i], color_var = candidates$b[i]) +
      ggtitle(candidates$pair[i])
  ggsave(paste0("results/class_rf_SHAPinter_", gsub(" <-> ", "___", candidates$pair[i]), ".png", sep=""),
         plot = p, width = 10, height = 6, dpi = 300, bg = "white")
}

## STEP 2 — flag correlation-induced "interactions"
# X_expl = the test-set predictor data frame built in the treeshap setup cell
feats <- unique(c(candidates$a, candidates$b))
corr  <- cor(X_expl[, feats], use = "pairwise.complete.obs")
candidates <- candidates %>%
  rowwise() %>% mutate(abs_corr = abs(corr[a, b])) %>% ungroup()

print(candidates %>%
        select(pair, vs_own, abs_corr) %>%
        arrange(desc(abs_corr)))   # high abs_corr rows are the suspects

# OLD
# pairs_looked_at <- list(
#   c("bmi_5_categories_obese",        "health_care_coverage_age_18_yes_pct_diff"),
#   c("flu_shot_18_64_yes_pct_diff",   "col_past_10_yrs_50_75_yes_pct_diff"),    
#   c("advised_to_cut_down_salt_yes",  "difficulty_concentrating_yes"),           
#   c("sigm_past_10_yrs_age_50_75_no", "flu_shot_18_64_yes_pct_diff"),              
#   c("v_col_5_yrs_50_75_ia_no",       "ever_smoked_yes_pct_diff"),             
#   c("col_past_10_yrs_50_75_yes",     "poor_physical_health_5_days_none_to_less_than_5_days_pct_diff"),
#   c("reg_bp_check_yes",              "general_health_good_pct_diff"),            
#   c("teeth_removed_yes",             "current_smoker_no_pct_diff"),              
#   c("binge_drinking_yes_pct_diff",   "all_teeth_removed_65_no"),                  
#   c("sigm_past_10_yrs_50_75_ia_no",  "bmi_5_categories_obese"),                    
#   c("teeth_removed_yes",             "cervical_cancer_screening_hp_yes"),       
#   c("copd_no",                       "health_care_coverage_age_18_yes_pct_diff"), 
#   c("health_care_coverage_age_18_no_pct_diff", "heart_disease_no"),             
#   c("ever_had_blood_stool_test_yes", "general_health_fair_pct_diff")              
# )

# IT seems like we would want the high-interaction but low-correlation pairs to focus on
# The code below retrieves the lowest 10% correlated pairs, and separately
# retrieves the highest 10% correlated pairs.
x <- 0.10   # keep the lowest 10% most correlated pairs

cutoff_lo <- quantile(candidates$abs_corr, probs = x, na.rm = TRUE)
cutoff_hi <- quantile(candidates$abs_corr, probs = 1-x, na.rm = TRUE)

sel_hi <- candidates %>%
  filter(!is.na(abs_corr), abs_corr > cutoff_hi) %>%
  arrange(desc(abs_corr))

sel_lo <- candidates %>%
  filter(!is.na(abs_corr), abs_corr <= cutoff_lo) %>%
  arrange(desc(abs_corr))

pairs_looked_at_lo <- Map(c, sel_lo$a, sel_lo$b)   # list of c(a, b) vectors
names(pairs_looked_at_lo) <- NULL            # drop names so the list matches your hand-typed one

for (p in pairs_looked_at_lo) {
  pl <- sv_dependence(shp_rf_log, v = p[1], color_var = p[2]) +
    ggtitle(paste(p[1], "<->", p[2]))
  ggsave(paste0("results/class_rf_SHAPinter_locorr_", p[1], "___", p[2], ".png", sep=""),
         plot = pl, width = 10, height = 6, dpi = 300, bg = "white")
}

pairs_looked_at_hi <- Map(c, sel_hi$a, sel_hi$b)   # list of c(a, b) vectors
names(pairs_looked_at_hi) <- NULL            # drop names so the list matches your hand-typed one

for (p in pairs_looked_at_hi) {
  pl <- sv_dependence(shp_rf_log, v = p[1], color_var = p[2]) +
    ggtitle(paste(p[1], "<->", p[2]))
  ggsave(paste0("results/class_rf_SHAPinter_hicorr_", p[1], "___", p[2], ".png", sep=""),
         plot = pl, width = 10, height = 6, dpi = 300, bg = "white")
}

write.csv(candidates, "results/class_rf_SHAPinter_candidates.csv")

# =============================================================================
# XGBOOST SHAP
# =============================================================================
# shapviz() [shapviz] has a method for xgboost boosters: it internally calls
# predict(..., predcontrib = TRUE) on X_pred to obtain the SHAP values (these are
# on the log-odds scale for a logistic objective) and extracts the baseline.
#   X_pred = numeric matrix the booster predicts on
#   X      = data.frame of feature values used for plot colouring
shp_xgb <- shapviz(boost_model, X_pred = X_test, X = as.data.frame(X_test), interactions=TRUE)
X <- get_feature_values(shp_xgb)   # [shapviz] feature values, to be log-transformed below
log_vars <- intersect(c("enrollment", "density", "population"), colnames(shp_xgb))
Xnew <- X
for (v in log_vars) {
  Xnew[[v]] <- log1p(X[[v]])   # log1p = log(1 + x); avoids -Inf if any value is 0
}

shp_xgb_log   <- shp_xgb
shp_xgb_log$X <- Xnew



imp_xgb_shap <- sv_importance(shp_xgb_log, kind = "no")   # mean |SHAP| per feature, sorted high to low
top10_shap <- names(imp_xgb_shap)[1:10]                  # names of the top ten
print(top10_shap)

# [1] "ep_otherrace"                     "ep_nhpi"                          "enrollment"                      
# [4] "cvd_no_pct_diff"                  "ep_aian"                          "cve"                             
# [7] "overweight_or_obese_yes_pct_diff" "pct_uninsured"                    "pct_black"                       
# [10] "pct_hispanic"      


p <- sv_importance(shp_xgb_log, kind = "beeswarm", max_display = 10) +
  scale_y_discrete(labels = var_labels_all) +
  ggtitle("XGBoost: Beeswarm Using SHAP Values on Testing Set") +
  theme(
    axis.text.y  = element_text(size = 13),   # feature name labels on y-axis
    axis.text.x  = element_text(size = 12),
    axis.title.x = element_text(size = 13),   # "SHAP value" axis label
    plot.title   = element_text(size = 13, face = "bold"),
    legend.text  = element_text(size = 11),   # colorbar tick labels
    legend.title = element_text(size = 12)
  )


ggsave("results/class_xgb_beeswarm_SHAPtest.png", plot = p, width = 10, height = 6, dpi = 300)


# ---- Waterfall plots - XGB ---------------------------------------------------
#CAUTION: ids for false negatives and false positives will be different after rerunning
# NOTE: the waterfall calls below use `shp_log_vars`, which is only defined in the
# commented-out block above. Unless you un-comment that block, they will error;
# `shp_xgb_log` is probably what you want. Also, pred_xgb is a 0/1 class vector
# (not a probability), so "p = %.3f" will print 0.000 or 1.000, and comparing it to
# cutoff_xgb is equivalent to comparing the class to the cutoff.

#False Negatives - XGBoost

fn_ids <- which(y_test == 1 & prob_xgb < cutoff_xgb)
length(fn_ids)   # SHOULD BE 1
if(length(fn_ids)>0) {tops_xgb_fn <- save_waterfalls(fn_ids, shp_xgb_log, prob_xgb, "XGBoost", "False Negative", "class_xgb", "FN")}

fp_ids <- which(y_test == 0 & prob_xgb >= cutoff_xgb); 
length(fp_ids)
if(length(fp_ids)>0) {tops_xgb_fp <- save_waterfalls(fp_ids, shp_xgb_log, prob_xgb, "XGBoost", "False Positive", "class_xgb", "FP")}

###################################################################################
##### USING IMPORTANT VARIABLES IDENTIFIED IN MODEL FITTING ON TRAINING DATA  #####
#####################################################################################
p <- sv_importance(shp_xgb_log[, importance_vars_xgb], kind = "beeswarm", max_display = 10) +
  scale_y_discrete(labels = var_labels_all) +
  ggtitle("XGBoost: Beeswarm of Training-Set Important Variables (SHAP on Testing Set)") +
  theme(axis.text.y  = element_text(size = 13),
        axis.text.x  = element_text(size = 12),
        axis.title.x = element_text(size = 13),
        plot.title   = element_text(size = 13, face = "bold"),
        legend.text  = element_text(size = 11),
        legend.title = element_text(size = 12))
ggsave("results/class_xgb_beeswarm_SHAPtest_trainimp.png", plot = p,
       width = 10, height = 6, dpi = 300, bg = "white")

fn_ids <- which(y_test == 1 & prob_xgb <  cutoff_xgb)
fp_ids <- which(y_test == 0 & prob_xgb >= cutoff_xgb)
if (length(fn_ids) > 0) save_waterfalls_fixed(fn_ids, shp_xgb_log, importance_vars_xgb, var_labels_all,
                                              prob_xgb, "XGBoost", "False Negative", "class_xgb", "FN")
if (length(fp_ids) > 0) save_waterfalls_fixed(fp_ids, shp_xgb_log, importance_vars_xgb, var_labels_all,
                                              prob_xgb, "XGBoost", "False Positive", "class_xgb", "FP")

##############################################################################
####################### INTERACTIONS ANALYSIS - XGBoost ########################
##############################################################################

m  <- sv_interaction(shp_xgb_log, kind = "no")

# diagonal = each feature's own main effect; re-attach names that diag() strips
md <- setNames(diag(m), rownames(m))

# keep one copy of each unique off-diagonal pair (matrix is symmetric)
m2 <- m
m2[lower.tri(m2, diag = TRUE)] <- NA

pairs <- as.data.frame(as.table(m2))
pairs <- pairs[!is.na(pairs$Freq), ]
names(pairs) <- c("feature_a", "feature_b", "interaction")

# judge each pair against the larger of its two main effects
pairs$own_main <- pmax(md[as.character(pairs$feature_a)],
                       md[as.character(pairs$feature_b)])
pairs$vs_own   <- round(pairs$interaction / pairs$own_main, 3)
pairs$worth    <- ifelse(pairs$vs_own >= 0.1, 1, 0)

print(table(pairs$worth))
# 0     1 
# 13517    30 


pairs <- pairs[order(-pairs$vs_own), ]

worth_pairs <- pairs[which(pairs$worth == 1), ]
print(head(worth_pairs))  # FOR REPRODUCIBILITY
#                                       feature_a                feature_b interaction  own_main vs_own worth
# 10275                                  density    pneumonia_shot_65_yes  0.07069684 0.1393164  0.507     1
# 6523                   depressive_disorder_yes                ep_limeng  0.10832349 0.2175128  0.498     1
# 753                                 enrollment          cvd_no_pct_diff  0.34118116 1.0014333  0.341     1
# 2752                                   ep_nhpi               ep_twomore  0.28436016 0.9455385  0.301     1
# 7276                                 ep_groupq              pct_poverty  0.04097570 0.1700508  0.241     1
# 9270  flu_vaccine_location_doctor_s_office_hmo chest_ct_or_cat_scan_yes  0.06340236 0.2845292  0.223     1

# Shortlist = worth==1, de-duplicated, ranked by vs_own
candidates <- worth_pairs %>%
  #filter(worth == 1) %>%
  mutate(a = as.character(feature_a), b = as.character(feature_b),
         pair = paste(pmin(a, b), pmax(a, b), sep = " <-> ")) %>%
  distinct(pair, .keep_all = TRUE) %>%
  arrange(desc(vs_own))

## STEP 1 — dependence plot per candidate pair
for (i in seq_len(nrow(candidates))) {
  p <- sv_dependence(shp_xgb_log, v = candidates$a[i], color_var = candidates$b[i]) +
    ggtitle(candidates$pair[i])
  ggsave(paste0("results/class_xgb_SHAPinter_", gsub(" <-> ", "___", candidates$pair[i]), ".png", sep=""),
         plot = p, width = 10, height = 6, dpi = 300, bg = "white")
}

## STEP 2 — flag correlation-induced "interactions"
# X_expl = the test-set predictor data frame built in the treeshap setup cell
feats <- unique(c(candidates$a, candidates$b))
corr  <- cor(X_expl[, feats], use = "pairwise.complete.obs")
candidates <- candidates %>%
  rowwise() %>% mutate(abs_corr = abs(corr[a, b])) %>% ungroup()

print(candidates %>%
        select(pair, vs_own, abs_corr) %>%
        arrange(desc(abs_corr)))   # high abs_corr rows are the suspects

# IT seems like we would want the high-interaction but low-correlation pairs to focus on
# The code below retrieves the lowest 10% correlated pairs, and separately
# retrieves the highest 10% correlated pairs.
x <- 0.10   # keep the lowest 10% most correlated pairs

cutoff_lo <- quantile(candidates$abs_corr, probs = x, na.rm = TRUE)
cutoff_hi <- quantile(candidates$abs_corr, probs = 1-x, na.rm = TRUE)

sel_hi <- candidates %>%
  filter(!is.na(abs_corr), abs_corr > cutoff_hi) %>%
  arrange(desc(abs_corr))

### REPRODUCIBILITY ###
# # A tibble: 3 × 10
# feature_a                                feature_b                      interaction own_main vs_own worth a             b     pair  abs_corr
# <fct>                                    <fct>                                <dbl>    <dbl>  <dbl> <dbl> <chr>         <chr> <chr>    <dbl>
#   1 flu_vaccine_location_doctor_s_office_hmo chest_ct_or_cat_scan_yes            0.0634    0.285  0.223     1 flu_vaccine_… ches… ches…    0.588
# 2 cve                                      pct_college                         0.0912    0.719  0.127     1 cve           pct_… cve …    0.518
# 3 population                               mammogram_past_2_yrs_50_ia_yes      0.0453    0.423  0.107     1 population    mamm… mamm…    0.495


sel_lo <- candidates %>%
  filter(!is.na(abs_corr), abs_corr <= cutoff_lo) %>%
  arrange(desc(abs_corr))

#### REPRODUCIBILITY ####
# feature_a                                                     feature_b         interaction own_main vs_own worth a     b     pair  abs_corr
# <fct>                                                         <fct>                   <dbl>    <dbl>  <dbl> <dbl> <chr> <chr> <chr>    <dbl>
#   1 poor_mental_health_14_days_none_to_less_than_14_days_pct_diff ep_groupq              0.0373    0.309  0.121     1 poor… ep_g… ep_g…  0.0425 
# 2 ep_nhpi                                                       pct_uninsured          0.125     0.946  0.132     1 ep_n… pct_… ep_n…  0.0310 
# 3 population                                                    flu_vaccine_loca…      0.0786    0.423  0.186     1 popu… flu_… flu_…  0.00834

pairs_looked_at_lo <- Map(c, sel_lo$a, sel_lo$b)   # list of c(a, b) vectors
names(pairs_looked_at_lo) <- NULL            # drop names so the list matches your hand-typed one

for (p in pairs_looked_at_lo) {
  pl <- sv_dependence(shp_xgb_log, v = p[1], color_var = p[2]) +
    ggtitle(paste(p[1], "<->", p[2]))
  ggsave(paste0("results/class_xgb_SHAPinter_locorr_", p[1], "___", p[2], ".png", sep=""),
         plot = pl, width = 10, height = 6, dpi = 300, bg = "white")
}

pairs_looked_at_hi <- Map(c, sel_hi$a, sel_hi$b)   # list of c(a, b) vectors
names(pairs_looked_at_hi) <- NULL            # drop names so the list matches your hand-typed one

for (p in pairs_looked_at_hi) {
  pl <- sv_dependence(shp_xgb_log, v = p[1], color_var = p[2]) +
    ggtitle(paste(p[1], "<->", p[2]))
  ggsave(paste0("results/class_xgb_SHAPinter_hicorr_", p[1], "___", p[2], ".png", sep=""),
         plot = pl, width = 10, height = 6, dpi = 300, bg = "white")
}

write.csv(candidates, "results/class_xgb_SHAPinter_candidates.csv")


############# OLD ####################################
# # No plotting code here — these are observations recorded while reviewing the
# # (since-removed) sv_dependence(shp_xgb, v = "enrollment", color_var = "auto") plot:
# # 1. fix the axis so you can see the bulk instead of the one outlier
# # lots of high enrollment statistics are in the lower part
# # potential significant weight on population
# # All the false negatives are smaller counties, suggesting model is not great
# # at predicting outbreak counties with small datasets
# 
# # Full interaction matrix + named main effects
# # Compute the mean absolute SHAP interaction matrix (features x features).
# # kind = "no" returns the raw numbers instead of a plot.
# # Diagonal = each feature's main effect; off-diagonal = pairwise interaction strength.
# m  <- sv_interaction(shp_xgb, kind = "no")
# 
# # Pull out the diagonal (each feature's own main effect) as a vector, and
# # re-attach the feature names — diag() strips names, which would break the
# # lookups in step 4 (this was the bug that produced all-NA output).
# md <- setNames(diag(m), rownames(m))
# 
# 
# # Rank EVERY pair
# # Copy the matrix so we can blank out the half we don't need without touching m.
# m2 <- m
# 
# # The matrix is symmetric, so each pair appears twice. Set the lower triangle
# # AND the diagonal to NA, leaving only one copy of each unique off-diagonal pair.
# m2[lower.tri(m2, diag = TRUE)] <- NA
# 
# # Flatten the matrix into a long data frame: one row per cell, with the two
# # feature names and the interaction value.
# pairs <- as.data.frame(as.table(m2))
# 
# # Drop the cells we blanked out (the NA lower triangle + diagonal), leaving
# # only the unique feature pairs.
# pairs <- pairs[!is.na(pairs$Freq), ]
# 
# # Give the columns readable names (as.table defaults to Var1/Var2/Freq).
# names(pairs) <- c("feature_a", "feature_b", "interaction")
# 
# 
# # Judge against each pair's OWN main effects
# # For each pair, look up both features' main effects and keep the larger one.
# # Benchmarking against the pair's own features (not a global average) avoids
# # being skewed by the many weak features in the model.
# pairs$own_main <- pmax(md[as.character(pairs$feature_a)],
#                        md[as.character(pairs$feature_b)])
# 
# # Express the interaction as a fraction of that main effect: "how big is this
# # interaction relative to what these features do on their own?"
# pairs$vs_own   <- round(pairs$interaction / pairs$own_main, 3)
# 
# # Flag pairs whose interaction is at least 10% of the bigger main effect as
# # potentially worth a closer look (threshold lowered from 0.25 to 0.1).
# pairs$worth    <- ifelse(pairs$vs_own >= 0.1, 1, 0)
# 
# # Sort strongest-to-weakest by absolute interaction magnitude.
# pairs <- pairs[order(-pairs$interaction), ]
# 
# 
# # Print only the worth-keeping pairs (which() ignores any NA)
# worth_pairs <- pairs[which(pairs$worth == 1), ]
# #worth_pairs
# 
# # Your feature data, as a data.frame (X_test is the matrix used to build shp)
# Xdf <- as.data.frame(X_test)
# 
# # Shortlist = worth==1, de-duplicated, ranked by vs_own
# candidates <- worth_pairs %>%
#   filter(worth == 1) %>%
#   mutate(a = as.character(feature_a), b = as.character(feature_b),
#          pair = paste(pmin(a, b), pmax(a, b), sep = " <-> ")) %>%
#   distinct(pair, .keep_all = TRUE) %>%
#   arrange(desc(vs_own))
# 
# ## STEP 1 — dependence plot per candidate pair
# for (i in seq_len(nrow(candidates))) {
#   print(
#     sv_dependence(shp_xgb, v = candidates$a[i], color_var = candidates$b[i]) +
#       ggtitle(candidates$pair[i])
#   )
# }
# 
# ## STEP 2 — flag correlation-induced "interactions"
# feats <- unique(c(candidates$a, candidates$b))
# corr  <- cor(Xdf[, feats], use = "pairwise.complete.obs")
# candidates <- candidates %>%
#   rowwise() %>% mutate(abs_corr = abs(corr[a, b])) %>% ungroup()
# 
# print(candidates %>%
#         select(pair, vs_own, abs_corr) %>%
#         arrange(desc(abs_corr)))   # high abs_corr rows are the suspects
# 
# pairs_looked_at <- list(
#   c("ep_nhpi",          "heated_tbco_products_yes"),
#   c("ep_nhpi",          "bmi_3_categories_recommended_range"),
#   c("ep_hburd",         "mammogram_past_2_yrs_50_74_i_yes"),
#   c("ep_hburd",         "provided_care_past_30_days_yes"),     # table pair (you wrote ep_hburd)
#   c("ep_nohsdp",        "provided_care_past_30_days_yes"),
#   c("cvd_no_pct_diff",  "pct_college"),
#   c("cvd_no_pct_diff",  "ep_munit"),
#   c("ep_groupq",        "any_drinking_past_month_no_pct_diff"),
#   c("cve",              "pct_college"),
#   c("cve",              "ep_age65"),
#   c("cvd_no_pct_diff",  "pct_black"),
#   c("cvd_no_pct_diff",  "ep_age65")
# )
# 
# for (p in pairs_looked_at) {
#   print(
#     sv_dependence(shp_xgb, v = p[1], color_var = p[2]) +
#       ggtitle(paste(p[1], "<->", p[2])))
# }
# 
# #feat       <- setdiff(names(test), "outbreak")
# #X_train_df <- as.data.frame(train_balanced[, feat])   # predictors the forest was trained on
# #X_expl     <- as.data.frame(test[, feat])             # rows to explain (test set)
# 
