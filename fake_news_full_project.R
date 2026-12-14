# =====================================================================
# FAKE NEWS DETECTION - ALL MODELS IN ONE SCRIPT
#   Part A (Member 2) : Naive Bayes + Decision Tree        (lab models)
#   Part B (Member 3) : Random Forest + SVM                (AI-assisted models)
#   Part C (Bonus)    : XGBoost + LightGBM
# Input : train and test CSV files produced by Member 1 (same 80/20 split)
# Output: metrics tables, confusion matrices, Decision Tree plot, comparison plots
#
# HOW TO RUN: keep this script and the train/test files in ONE folder,
#             open it in RStudio and click "Source".
#             Missing packages are installed automatically (needs internet).
#             Running time: about 3-6 minutes.
# =====================================================================

# ---- 0. Setup --------------------------------------------------------
# SWITCHES
save_plots  <- FALSE   # FALSE = plots only appear in RStudio | TRUE = also save PNG files
save_tables <- TRUE    # TRUE  = save the results tables as CSV files

# 0.1 Work in the folder where this script is saved
get_script_dir <- function() {
  for (i in rev(seq_len(sys.nframe()))) {          # works with source("path/script.R")
    of <- sys.frame(i)$ofile
    if (!is.null(of)) return(dirname(normalizePath(of)))
  }
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
    p <- tryCatch(rstudioapi::getSourceEditorContext()$path, error = function(e) "")
    if (nzchar(p)) return(dirname(p))              # works with the Source button
  }
  NULL
}
sd <- get_script_dir()
if (!is.null(sd)) setwd(sd)
cat("Working folder:", getwd(), "\n")

# 0.2 Install missing packages automatically, then load them
need <- function(p) {
  if (!requireNamespace(p, quietly = TRUE)) {
    cat("Installing package:", p, "...\n")
    tryCatch(install.packages(p, repos = "https://cloud.r-project.org"),
             error = function(e) NULL, warning = function(w) NULL)
  }
  requireNamespace(p, quietly = TRUE)
}
core_pkgs <- c("tm", "e1071", "rpart", "rpart.plot", "caret",
               "randomForest", "ggplot2")
for (p in core_pkgs) if (!need(p)) stop("Could not install package '", p, "'. Please install it manually.")
suppressPackageStartupMessages({
  library(tm); library(e1071); library(rpart); library(rpart.plot)
  library(caret); library(randomForest); library(ggplot2)
})
# XGBoost and LightGBM: if one cannot be installed, the script skips it and continues
have_xgb <- need("xgboost")
have_lgb <- need("lightgbm")
if (!have_xgb) cat("WARNING: 'xgboost' could not be installed -> XGBoost will be skipped.\n")
if (!have_lgb) cat("WARNING: 'lightgbm' could not be installed -> LightGBM will be skipped.\n")

# 0.3 Find the train/test files (any name starting with train / test)
find_file <- function(prefix) {
  f <- list.files(pattern = paste0("^", prefix, ".*\\.(csv|xls)"), ignore.case = TRUE)
  if (length(f)) f[1] else NA_character_
}
train_file <- find_file("train")
test_file  <- find_file("test")
if (is.na(train_file) || is.na(test_file)) {
  cat("Files R can see in this folder:\n"); print(list.files())
  stop("Could not find the train/test files in: ", getwd())
}
set.seed(123)

# ---- 1. Load data ----------------------------------------------------
cat("\nLoading", train_file, "and", test_file, "\n")
train <- read.csv(train_file, stringsAsFactors = FALSE)
test  <- read.csv(test_file,  stringsAsFactors = FALSE)
train$label <- factor(train$label, levels = c("FAKE", "REAL"))
test$label  <- factor(test$label,  levels = c("FAKE", "REAL"))
y_train <- train$label
y_test  <- test$label
cat("Train:", dim(train), "| Test:", dim(test), "\n")
print(table(train$label)); print(table(test$label))

# ---- 2. Text pre-processing -----------------------------------------
# merge title + text, lowercase, remove punctuation/numbers/stop-words
make_corpus <- function(df) {
  corp <- VCorpus(VectorSource(paste(df$title, df$text)))
  corp <- tm_map(corp, content_transformer(tolower))
  corp <- tm_map(corp, removePunctuation)
  corp <- tm_map(corp, removeNumbers)
  corp <- tm_map(corp, removeWords, stopwords("english"))
  corp <- tm_map(corp, stripWhitespace)
  corp
}
train_corpus <- make_corpus(train)
test_corpus  <- make_corpus(test)

# ---- 3. Features -----------------------------------------------------
# bag-of-words: keep words that appear in at least 5% of TRAIN articles
dtm_train <- DocumentTermMatrix(train_corpus)
dtm_train <- removeSparseTerms(dtm_train, 0.95)
vocab <- Terms(dtm_train)
cat("Number of word features:", length(vocab), "\n")

# test set must use exactly the same vocabulary as train (no data leakage)
dtm_test <- DocumentTermMatrix(test_corpus, control = list(dictionary = vocab))

train_df <- as.data.frame(as.matrix(dtm_train))
test_df  <- as.data.frame(as.matrix(dtm_test))
colnames(train_df) <- make.names(colnames(train_df), unique = TRUE)
colnames(test_df)  <- colnames(train_df)

# extra engineered features
add_feats <- function(df, raw) {
  df$title_length <- nchar(raw$title)
  df$text_length  <- nchar(raw$text)
  df$excl_marks   <- lengths(regmatches(raw$text, gregexpr("!", raw$text)))
  df
}
train_df <- add_feats(train_df, train)
test_df  <- add_feats(test_df,  test)

# Member 3's models (RF, SVM) use the same features without 'excl_marks'
# (exactly as in the original ai_models.R, so their numbers stay unchanged)
x_train_ai <- train_df[, setdiff(colnames(train_df), "excl_marks")]
x_test_ai  <- test_df [, setdiff(colnames(test_df),  "excl_marks")]

cms <- list()   # confusion matrices of all models are collected here

# =====================================================================
# PART A - MEMBER 2: NAIVE BAYES + DECISION TREE
# =====================================================================
cat("\n[A] Naive Bayes and Decision Tree ...\n")

# ---- A1. Naive Bayes (e1071) ----------------------------------------
# words converted to Yes/No (present/absent); Laplace smoothing = 1
to_yesno <- function(x) factor(ifelse(x > 0, "Yes", "No"), levels = c("No", "Yes"))
nb_train <- as.data.frame(lapply(train_df[, 1:length(vocab)], to_yesno))
nb_test  <- as.data.frame(lapply(test_df [, 1:length(vocab)], to_yesno))
nb_model <- naiveBayes(x = nb_train, y = y_train, laplace = 1)
nb_pred  <- predict(nb_model, nb_test)
cms[["Naive Bayes"]] <- confusionMatrix(nb_pred, y_test, positive = "FAKE")

# ---- A2. Decision Tree (rpart) --------------------------------------
dt_train <- cbind(train_df, label = y_train)
dt_model <- rpart(label ~ ., data = dt_train, method = "class",
                  control = rpart.control(cp = 0.005, minsplit = 20, maxdepth = 6))
dt_pred  <- predict(dt_model, test_df, type = "class")
cms[["Decision Tree"]] <- confusionMatrix(dt_pred, y_test, positive = "FAKE")

# =====================================================================
# PART B - MEMBER 3: RANDOM FOREST + SVM
# =====================================================================
cat("[B] Random Forest and SVM (this part takes the longest) ...\n")

# ---- B1. Random Forest ----------------------------------------------
set.seed(123)
rf_model <- randomForest(x = x_train_ai, y = y_train, ntree = 100)
rf_pred  <- predict(rf_model, newdata = x_test_ai)
cms[["Random Forest"]] <- confusionMatrix(rf_pred, y_test, positive = "FAKE")

# ---- B2. SVM (linear kernel) ----------------------------------------
svm_model <- svm(x = x_train_ai, y = y_train, kernel = "linear", cost = 1)
svm_pred  <- predict(svm_model, newdata = x_test_ai)
cms[["SVM"]] <- confusionMatrix(svm_pred, y_test, positive = "FAKE")

# =====================================================================
# PART C - BONUS: XGBOOST + LIGHTGBM
# =====================================================================
y_train01 <- as.numeric(y_train == "FAKE")        # 1 = FAKE, 0 = REAL
to_label  <- function(p) factor(ifelse(p > 0.5, "FAKE", "REAL"), levels = c("FAKE", "REAL"))
X_train_m <- as.matrix(train_df)
X_test_m  <- as.matrix(test_df)

# ---- C1. XGBoost -----------------------------------------------------
xgb_model <- NULL
if (have_xgb) {
  cat("[C] XGBoost ...\n")
  tryCatch({
    dtrain <- xgboost::xgb.DMatrix(data = X_train_m, label = y_train01)
    dtest  <- xgboost::xgb.DMatrix(data = X_test_m)
    xgb_params <- list(objective = "binary:logistic", eval_metric = "logloss",
                       eta = 0.1, max_depth = 6, subsample = 0.8,
                       colsample_bytree = 0.8, seed = 123)
    xgb_model <- xgboost::xgb.train(params = xgb_params, data = dtrain,
                                    nrounds = 200, verbose = 0)
    xgb_pred  <- to_label(predict(xgb_model, dtest))
    cms[["XGBoost"]] <- confusionMatrix(xgb_pred, y_test, positive = "FAKE")
  }, error = function(e) cat("XGBoost failed and was skipped:", conditionMessage(e), "\n"))
}

# ---- C2. LightGBM ----------------------------------------------------
lgb_model <- NULL
if (have_lgb) {
  cat("[C] LightGBM ...\n")
  tryCatch({
    ltrain <- lightgbm::lgb.Dataset(data = X_train_m, label = y_train01)
    lgb_params <- list(objective = "binary", learning_rate = 0.1, num_leaves = 31,
                       min_data_in_leaf = 20, feature_fraction = 0.8,
                       bagging_fraction = 0.8, bagging_freq = 1,
                       seed = 123, verbose = -1)
    lgb_model <- lightgbm::lgb.train(params = lgb_params, data = ltrain,
                                     nrounds = 200, verbose = -1)
    lgb_pred  <- to_label(predict(lgb_model, X_test_m))
    cms[["LightGBM"]] <- confusionMatrix(lgb_pred, y_test, positive = "FAKE")
  }, error = function(e) cat("LightGBM failed and was skipped:", conditionMessage(e), "\n"))
}

# =====================================================================
# 4. EVALUATION - results of all models on the test set
# =====================================================================
for (m in names(cms)) { cat("\n=====", m, "=====\n"); print(cms[[m]]) }

get_metrics <- function(cm, name) {
  data.frame(Model       = name,
             Accuracy    = round(unname(cm$overall["Accuracy"])      * 100, 2),
             Precision   = round(unname(cm$byClass["Precision"])     * 100, 2),
             Recall      = round(unname(cm$byClass["Recall"])        * 100, 2),
             F1          = round(unname(cm$byClass["F1"])            * 100, 2),
             Specificity = round(unname(cm$byClass["Specificity"])   * 100, 2))
}
all_results <- do.call(rbind, lapply(names(cms), function(m) get_metrics(cms[[m]], m)))
all_results <- all_results[order(-all_results$Accuracy), ]       # best model first
rownames(all_results) <- NULL
cat("\n===== ALL MODELS, ranked by accuracy (%, positive class = FAKE) =====\n")
print(all_results)

part_table <- function(models) all_results[all_results$Model %in% models, ]
if (save_tables) {
  write.csv(all_results, "all_models_results.csv", row.names = FALSE)
  write.csv(part_table(c("Naive Bayes", "Decision Tree")),                          "model_metrics.csv", row.names = FALSE)
  write.csv(part_table(c("Random Forest", "SVM", "XGBoost", "LightGBM")), "ai_results.csv", row.names = FALSE)
}

# =====================================================================
# 5. PLOTS - shown in RStudio's Plots tab (saved as PNG only if save_plots = TRUE)
# =====================================================================
graphics.off()   # close any plot windows left open by earlier errors

show_and_save <- function(draw, file, width, height, res) {
  draw()                                              # shows in the Plots pane
  if (save_plots) {                                   # saved only if the switch is TRUE
    png(file, width = width, height = height, res = res)
    draw()
    dev.off()
  }
}
model_order <- all_results$Model

# 5.1 Decision Tree (high resolution)
draw_tree <- function() {
  rpart.plot(dt_model, type = 4, extra = 104, fallen.leaves = TRUE,
             box.palette = c("tomato", "seagreen3"),   # FAKE = red, REAL = green
             main = "Decision Tree - Fake vs Real News")
}
show_and_save(draw_tree, "decision_tree_plot.png", 3000, 2000, 300)

# 5.2 Accuracy ranking of all models
draw_rank <- function() {
  d <- all_results; d$Model <- factor(d$Model, levels = rev(model_order))
  print(ggplot(d, aes(x = Model, y = Accuracy, fill = Model)) +
          geom_col(width = 0.65) + coord_flip() +
          geom_text(aes(label = paste0(Accuracy, "%")), hjust = -0.1, size = 4) +
          scale_y_continuous(limits = c(0, 105)) +
          labs(title = "Accuracy of all models (test set)", x = NULL, y = "Accuracy (%)") +
          theme_minimal() + theme(legend.position = "none"))
}
show_and_save(draw_rank, "accuracy_ranking.png", 2000, 1400, 250)

# 5.3 Accuracy / Precision / Recall / F1 of all models
draw_compare <- function() {
  long <- do.call(rbind, lapply(c("Accuracy", "Precision", "Recall", "F1"), function(mt)
    data.frame(Model = all_results$Model, Metric = mt, Value = all_results[[mt]])))
  long$Model  <- factor(long$Model,  levels = model_order)
  long$Metric <- factor(long$Metric, levels = c("Accuracy", "Precision", "Recall", "F1"))
  print(ggplot(long, aes(x = Model, y = Value, fill = Metric)) +
          geom_col(position = "dodge", width = 0.8) +
          scale_fill_manual(values = c("steelblue", "orange", "seagreen3", "tomato")) +
          scale_y_continuous(limits = c(0, 100)) +
          labs(title = "All models: Accuracy, Precision, Recall and F1", x = NULL, y = "Score (%)") +
          theme_minimal() + theme(axis.text.x = element_text(angle = 30, hjust = 1),
                                  legend.position = "top"))
}
show_and_save(draw_compare, "model_comparison.png", 2400, 1500, 250)

# 5.4 Confusion matrices of all models (one panel)
draw_cms <- function() {
  d <- do.call(rbind, lapply(names(cms), function(m) {
    t <- as.data.frame(cms[[m]]$table); t$Model <- m; t }))
  d$Model <- factor(d$Model, levels = model_order)
  d$Correct <- as.character(d$Prediction) == as.character(d$Reference)
  print(ggplot(d, aes(x = Reference, y = Prediction, fill = Correct)) +
          geom_tile(colour = "white", linewidth = 1.5) +
          geom_text(aes(label = Freq), size = 5) +
          scale_fill_manual(values = c("TRUE" = "seagreen3", "FALSE" = "tomato"), guide = "none") +
          facet_wrap(~ Model, nrow = 2) +
          labs(title = "Confusion matrices (test set)", x = "Actual", y = "Predicted") +
          theme_minimal())
}
show_and_save(draw_cms, "confusion_matrices.png", 2600, 1500, 250)

# 5.5 Most important variables (Decision Tree, XGBoost, LightGBM)
draw_imp <- function(values, names_, title) {
  top <- head(sort(setNames(values, names_), decreasing = TRUE), 15)
  op <- par(mar = c(5, 8, 4, 2))
  barplot(rev(top), horiz = TRUE, las = 1, col = "steelblue", main = title, xlab = "Importance")
  par(op)
}
imp_dt <- dt_model$variable.importance
show_and_save(function() draw_imp(imp_dt, names(imp_dt), "Top 15 variables - Decision Tree"),
              "importance_decision_tree.png", 1800, 1500, 250)
if (!is.null(xgb_model)) {
  ix <- as.data.frame(xgboost::xgb.importance(model = xgb_model))
  show_and_save(function() draw_imp(ix$Gain, ix$Feature, "Top 15 variables - XGBoost"),
                "importance_xgboost.png", 1800, 1500, 250)
}
if (!is.null(lgb_model)) {
  il <- as.data.frame(lightgbm::lgb.importance(lgb_model, percentage = TRUE))
  show_and_save(function() draw_imp(il$Gain, il$Feature, "Top 15 variables - LightGBM"),
                "importance_lightgbm.png", 1800, 1500, 250)
}

cat("\nTop 15 important variables in the Decision Tree:\n"); print(round(head(sort(imp_dt, decreasing = TRUE), 15), 2))
cat("\nALL DONE. Output files are in:", getwd(), "\n")
cat("Plots appear in the RStudio 'Plots' tab (use the arrows to flip through them).\n")
