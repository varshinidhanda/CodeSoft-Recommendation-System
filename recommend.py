import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample dataset
data = {
    'movie': [
        'Iron Man',
        'Iron Man 2',
        'Iron Man 3',
        'Avengers',
        'Avengers Age of Ultron',
        'Captain America',
        'Thor',
        'Hulk',
        'Doctor Strange',
        'Black Panther'
    ]
}

df = pd.DataFrame(data)

# Convert text into vectors
vectorizer = CountVectorizer()
vectors = vectorizer.fit_transform(df['movie'])

# Compute similarity
similarity = cosine_similarity(vectors)

def recommend(movie):
    movie = movie.lower()

    if movie not in df['movie'].str.lower().values:
        print("Movie not found in dataset")
        return

    index = df[df['movie'].str.lower() == movie].index[0]

    distances = list(enumerate(similarity[index]))
    sorted_movies = sorted(distances, key=lambda x: x[1], reverse=True)

    print("\nRecommended Movies:")
    for i in sorted_movies[1:6]:
        print("-", df.iloc[i[0]].movie)

# Run system
print("=== MOVIE RECOMMENDATION SYSTEM ===")
user_input = input("Enter movie name: ")
recommend(user_input)
