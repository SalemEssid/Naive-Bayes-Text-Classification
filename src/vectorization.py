from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

def bow_vectorizer(texts, fit=True, vectorizer=None):
    if vectorizer is None:
        vectorizer = CountVectorizer()
    if fit:
        return vectorizer.fit_transform(texts), vectorizer
    else:
        return vectorizer.transform(texts), vectorizer

def tfidf_vectorizer(texts, fit=True, vectorizer=None):
    if vectorizer is None:
        vectorizer = TfidfVectorizer()
    if fit:
        return vectorizer.fit_transform(texts), vectorizer
    else:
        return vectorizer.transform(texts), vectorizer

def ngram_vectorizer(texts, n=(1,2), fit=True, vectorizer=None):
    if vectorizer is None:
        vectorizer = CountVectorizer(ngram_range=n)
    if fit:
        return vectorizer.fit_transform(texts), vectorizer
    else:
        return vectorizer.transform(texts), vectorizer
