import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re # re mean Regular Expression

warnings.filterwarnings('ignore')

# Read CSV File
df = pd.read_csv('movies_metadata.csv')

# See Basic information about dataset
print("Head \n",df.head())
print("Columns \n",df.columns)
print("Information \n",df.info())
print("Shape of Dataset \n",df.shape)

# Check Null values
print("Null Values \n",df.isnull().sum())

# Find Duplicated
print("Find Dublicates \n", df.duplicated().sum())

# Removing Duplicates
df = df.drop_duplicates().reset_index(drop = True)
print("After Remove all Duplicates \n", df.duplicated().sum())



# Selecting the coloumn which we want to work on
df = df[['title','overview','genres','tagline','vote_average','popularity']]
print("Dataset \n", df.head())

# Drop All null values
print("Null Values \n", df.isnull().sum())

# Remove Empty Titles
df = df.dropna(subset=['title'])

# Fill null values with empty space in overview
df['overview'] = df['overview'].fillna(' ')

# Genres
print("Genres \n", df.iloc[0]['genres'])
import ast
df['genres'] = df['genres'].apply(lambda x:" ".join([i['name'] for i in ast.literal_eval(x)]))
print("Head \n", df.head())

# Drop Null Values in tagline
df['tagline'] = df['tagline'].fillna(' ')


# Combining three thing tagline overview genres
df['tags'] = df['overview'] + " " + df['genres'] + " " + df['tagline']
print("Head \n", df.head())



# Applying Natural Language Processing NLP
# Removing Stopwords, Punctuation Remove
# Download Stopwords
nltk.download('stopwords')
nltk.download('wordnet')
# nltk.download('omw-1.4')
# create objects 
stop_words = set(stopwords.words('english'))
lematizer = WordNetLemmatizer()

# Function for removing Stopwords or for Lematizer
def preprocess_text(text):
    text = str(text).lower()
    # remove punctuation
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()
    # Remove Stopwords 
    words = [word for word in words if word not in stop_words]

    # Lematize
    words = [lematizer.lemmatize(word) for word in words]

    return " ".join(words)

# Apply function on tags
df['tags'] = df['tags'].apply(preprocess_text)
print(df['tags'][1])


# Vectorization
# Reset Index
df = df.reset_index(drop = True)

# Making serires creating index with Series 
indices  = pd.Series(df.index, index = df['title']).drop_duplicates()
print("Indices \n", indices)


# Apply the Vectorization
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(max_features= 50000, ngram_range=(1,2), stop_words= 'english')

tfidf_matrix = tfidf.fit_transform(df['tags'])
print("Matrix", tfidf_matrix)


# Applying Machine Learning Cosine Similiraty Algorithm
from sklearn.metrics.pairwise import cosine_similarity
def recommend(title, n = 10):  # we need 10 movies just in recomendation
    #if there is no similar movie exist
    if title not in indices:
        return ["Movie not found"]
    
    idx = indices[title]
    sim_score = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()  # flatten it removes layers and puts everything in one line.
    similar_index = sim_score.argsort()[::-1][1:n+1] #Argsor sort on the basis of index top 10 index
    return df['title'].iloc[similar_index]

result = recommend('Avatar',5)
print(result)


# Creating Pickle files
import pickle
pickle.dump(tfidf_matrix,open('tfidf_matrix.pkl','wb'))

pickle.dump(indices,open('indices.pkl','wb'))

df.to_pickle('df.pkl')

pickle.dump(tfidf,open('tfidf.pkl','wb'))

# 6286dd7271def7079d537988271713d1