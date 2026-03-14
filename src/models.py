from sklearn.naive_bayes import MultinomialNB, BernoulliNB, ComplementNB

def train_multinomial(X_train, y_train):
    model = MultinomialNB()
    model.fit(X_train, y_train)
    return model

def train_bernoulli(X_train, y_train):
    model = BernoulliNB()
    model.fit(X_train, y_train)
    return model

def train_complement(X_train, y_train):
    model = ComplementNB()
    model.fit(X_train, y_train)
    return model
