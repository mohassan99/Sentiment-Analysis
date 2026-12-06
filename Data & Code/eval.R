library(pROC)
setwd("~/Dropbox/MSCS-DS/Assignments/P3_project")
source("mymain.R")
# move "test_y.tsv" to this directory
test.y <- read.table("test_y.tsv", header = TRUE)
pred <- read.table("mysubmission.txt", header = TRUE)
pred <- merge(pred, test.y, by="id")
roc_obj <- roc(pred$sentiment, pred$prob)
pROC::auc(roc_obj)