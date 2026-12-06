#####################################
# Load libraries
library(pROC)
library(stopwords)
library(text2vec)
library(glmnet)

# Load your vocabulary and training data
#####################################
myvocab <- scan(file = "myvocab.txt", what = character())
train <- read.table("train.tsv", stringsAsFactors = FALSE,
                    header = TRUE)

#####################################
# Train a binary classification model
#####################################

#record processing start time
start_time <- Sys.time()

# load and pre-process training data

train$review <- gsub('<.*?>', ' ', train$review)

stop_words <- stopwords("en")

it_train = itoken(train$review,
                  ids = train$id,
                  preprocessor = tolower,
                  tokenizer = word_tokenizer)
vectorizer <- vocab_vectorizer(create_vocabulary(myvocab, ngram = c(1L, 2L)))
dtm_train = create_dtm(it_train, vectorizer)

#### fit lasso logistic regression model

tmpfit = glmnet(x = dtm_train,
                y = train$sentiment, 
                alpha = 1,
                family = "binomial")

#####################################
# Load test data, and 
# Compute prediction
#####################################

# load test data
test <- read.table("test.tsv", stringsAsFactors = FALSE,
                   header = TRUE)

# pre-process test data
test$review <- gsub('<.*?>', ' ', test$review)

# remove words
stop_words <- stopwords("en")

#create iterator
it_test = itoken(test$review,
                 ids = test$id,
                 preprocessor = tolower,
                 tokenizer = word_tokenizer)

# create Document Term Matrix
test = create_dtm(it_test, vectorizer)

#predict sentiment using the smallest lambda in the glmnet object
pred <- predict(tmpfit, type = "response", newx = test, s=min(tmpfit$lambda)) 
# need to use lambda.min here


#####################################
# Store your prediction for test data in a data frame
# "output": col 1 is test$id
#           col 2 is the predicted probs
#####################################

newpred <- data.frame(id = row.names(pred), prob = pred[,1])

end_time <- Sys.time()
end_time - start_time

output <- data.frame(id = newpred$id, prob = newpred$prob)
write.table(output, file = "mysubmission.txt", 
            row.names = FALSE, sep='\t')
