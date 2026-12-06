# Vocabulary Selection Methodology

### Part of Project 3: Movie Review Sentiment Analysis.

``` r
library(stopwords)
library(text2vec)
library(glmnet)
```

    ## Loading required package: Matrix

    ## Loaded glmnet 4.1-4

``` r
library(slam)
```

### Team members:

**Jason Young Net ID: jasony6**  
**Mohammad Hassanpour Net ID: mh57**  
**Unnati Narang Net ID: unnati**

We are provided with a data set consisting of 50,000 IMDB movie reviews,
where each review is labelled as positive or negative. The goal is to
build a binary classification model to predict the sentiment of a movie
review.

### Movie Review Data

### Dataset

The data set,
\[[alldata.tsv](https://liangfgithub.github.io//Data/alldata.tsv)\], has
50,000 rows each corresponding to a review and four columns.

| Column Number | Field Name | Field Description                                                                                                                                                                                                                         |
|---------------|------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1             | id         | Identification number.                                                                                                                                                                                                                    |
| 2             | sentiment  | 0 = negative and 1 = positive.                                                                                                                                                                                                            |
| 3             | score      | This is assigned by the reviewer and is based on a ten-point scale with scores 1-4 corresponding to negative sentiment and scores 7-10 corresponding to positive sentiment. This data set does not contain reviews with scores of 5 or 6. |
| 4             | review     |                                                                                                                                                                                                                                           |

Generate the five training/test splits, each stored in a subdirectory
containing train.tsv, test.tsv, and test_y.tsv).

We read the data and the test IDs and run a loop the executes five
times. In each loop a directory is created, three subsets are created,
and each subset is written to a file.

``` r
data <- read.table("alldata.tsv", stringsAsFactors = FALSE,
                   header = TRUE)

testIDs <- read.csv("project3_splits.csv", header = TRUE)

for(j in 1:5){
  
  dir.create(paste("split_", j, sep=""))
  train <- data[-testIDs[,j], c("id", "sentiment", "review") ]
  test <- data[testIDs[,j], c("id", "review")]
  test.y <- data[testIDs[,j], c("id", "sentiment", "score")]
  
  tmp_file_name <- paste("split_", j, "/", "train.tsv", sep="")
  write.table(train, file=tmp_file_name, 
              quote=TRUE, 
              row.names = FALSE,
              sep='\t')
  
  tmp_file_name <- paste("split_", j, "/", "test.tsv", sep="")
  write.table(test, file=tmp_file_name, 
              quote=TRUE, 
              row.names = FALSE,
              sep='\t')
  
  tmp_file_name <- paste("split_", j, "/", "test_y.tsv", sep="")
  write.table(test.y, file=tmp_file_name, 
              quote=TRUE, 
              row.names = FALSE,
              sep='\t')
}
```

    ## Warning in dir.create(paste("split_", j, sep = "")): 'split_1' already exists

    ## Warning in dir.create(paste("split_", j, sep = "")): 'split_2' already exists

    ## Warning in dir.create(paste("split_", j, sep = "")): 'split_3' already exists

    ## Warning in dir.create(paste("split_", j, sep = "")): 'split_4' already exists

    ## Warning in dir.create(paste("split_", j, sep = "")): 'split_5' already exists

Read all data, remove certain terms and characters, create a vocabulary
meeting certain characteristics, a create a document term matrix with
rows corresponding to reviews and columns corresponding to terms.

``` r
# read data
data <- read.table("alldata.tsv", stringsAsFactors = FALSE, header = TRUE)

# replace a period followed by any 0 or more spaces in the review with a space
data$review <- gsub('<.*?>', ' ', data$review)

stop_words <- stopwords("en")

# create iterators over the input objects in in the following functions
it_all = itoken(data$review,
                  preprocessor = tolower,
                  tokenizer = word_tokenizer)
# collect unique terms and corresponding statistics
# remove stopwords
# allow from one to 4 items per continuous sequence

tmp.vocab = create_vocabulary(it_all,
                              stopwords = stop_words,
                              ngram = c(1, 4))

# Trim vocabulary according to the provided, minimum number of occurrences over all documents, and maximum and minimum proportion of documents which should contain term.

tmp.vocab = prune_vocabulary(tmp.vocab,
                             term_count_min = 10,
                             doc_proportion_max = 0.8, 
                             # if .5 then 1834 words remain
                             doc_proportion_min = 0.001)

# create document term matrix
dtm_all = create_dtm(it_all, vocab_vectorizer(tmp.vocab))
```

    ## as(<dgTMatrix>, "dgCMatrix") is deprecated since Matrix 1.5-0; do as(., "CsparseMatrix") instead

We use lasso logistic regression to fit a model with sentiment as the
response variable and terms as the explanatory variables to trim the
terms in the vocabulary.

The glmnet output contains 100 sets of estimated beta values
corresponding 100 different lambda values. The glmnet object value df
tells us the number of non-zero beta values (i.e., df) for each of the
sets of betas corresponding to each lambda value. We picked the largest
df among those less than 1000 and store the corresponding words in
myvocab.

``` r
set.seed(3920)

tmpfit = glmnet(x = dtm_all,
                y = data$sentiment, 
                alpha = 1,
                family = "binomial")

# extract the column with the maximum number of significant betas less than 1000 
k <- which(tmpfit$df == max(tmpfit$df[which(tmpfit$df <  1000)]))

# create myvocab from the terms corresponding to the non-zero betas in that column
myvocab = colnames(dtm_all)[which(tmpfit$beta[,k] != 0)]
```

Export vocabulary.

``` r
# Export vocab
write.table(myvocab, "myvocab.txt", col.names = FALSE, row.names = FALSE)
```
