library(pROC)
# Run from the folder containing mymain.R, train.tsv, test.tsv and test_y.tsv
source("mymain.R")
# move "test_y.tsv" to this directory
test.y <- read.table("test_y.tsv", header = TRUE)
pred <- read.table("mysubmission.txt", header = TRUE)
pred <- merge(pred, test.y, by="id")
roc_obj <- roc(pred$sentiment, pred$prob)
pROC::auc(roc_obj)