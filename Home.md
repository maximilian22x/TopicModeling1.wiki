# Executive Summary
In this study, I employ a topic modelling technique, namely **Latent Dirichlet Allocation (LDA)** and **Non-negative matrix factorization (NMF)** from the sklearn packages, to analyse and extract topics from the reviews text. Topic modelling is a technique that enables the identification of the principal themes and subjects that people discuss in their reviews. Once the topics have been extracted, they are visualised in order to facilitate a deeper comprehension of the common themes and opinions expressed by the reviewers. This visualisation provides insights into the subjects under discussion, thus enabling the identification of trends, common concerns and popular features mentioned in the reviews. Due to the limited CPU power available, only 100000 samples were used for this analysis. 

**The observation with LDA:** The dataset was analyzed with a focus on ten distinct topics. Each of the ten topics is distinct and exhibits a moderate degree of separation from the others. pyLDAvis is a highly beneficial tool for comprehending and elucidating the nuances of topics derived from topic modelling for clients. 
Topic 1 is primarily concerned with food and the locations in which it is consumed, rather than a specific cuisine. The reviewers tend to focus on the location of the restaurant, which is a key aspect of Topic 2. However, there is no clear consensus on how to define this topic. Topics 3, 6 and 9 are clearly related to Mexican cuisine, with words such as salsa, Mexican and taco. Topic 4 is more indicative of Indian cuisine. However, the primary focus of Topic 1 is on food-related locations. 

**The observation with NMF:** The topics are distributed more widely and are of a similar size. Topic 1 is focused on Mexican food. Topic 2 appears to focus more on the location and its appearance. Topics 4 and 6 are more focused on the shortcomings of the restaurants. Topics 7 and 8 are more focused on the order and waiting time procedures. Topic 9 focuses on the positive aspects of the locations, and Topic 10 on wine and cheese, which seem to be related. 

![image](https://github.com/user-attachments/assets/8d9355a8-300b-4d9c-bfb6-5a33f894f556)

# Implementation
```python
import pandas as pd
import numpy 
import matplotlib
from sklearn import preprocessing
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn import model_selection, preprocessing, linear_model, naive_bayes, svm, metrics 
from sklearn.decomposition import NMF, LatentDirichletAllocation, MiniBatchNMF
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk
import re
import string
from nltk.tokenize import RegexpTokenizer
from sklearn.decomposition import LatentDirichletAllocation
from gensim import corpora
from gensim.models import LdaModel
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning) 
warnings.filterwarnings('ignore', category=FutureWarning) 
warnings.filterwarnings('ignore', category=UserWarning)
import pyLDAvis
import pyLDAvis.lda_model
pyLDAvis.enable_notebook()
```