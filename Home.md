**Topic Modeling Report:**
In this study, I employ a topic modelling technique, namely Latent Dirichlet Allocation (LDA) from the sklearn packages, to analyse and extract topics from the review texts. Topic modelling is a technique that enables the identification of the principal themes and subjects that people discuss in their reviews. Once the topics have been extracted, they are visualised in order to facilitate a deeper comprehension of the common themes and opinions expressed by the reviewers. This visualisation provides insights into the subjects under discussion, thus enabling the identification of trends, common concerns and popular features mentioned in the reviews. Due to the limited CPU power available, only 10,000 samples were used for this analysis. 

![image](https://github.com/user-attachments/assets/8d9355a8-300b-4d9c-bfb6-5a33f894f556)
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