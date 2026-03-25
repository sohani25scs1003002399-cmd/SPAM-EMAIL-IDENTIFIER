from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

emails = [
    "Win a free lottery now",
    "Get free money offer",
    "Hello friend how are you",
    "Let's meet tomorrow",
    "Claim your prize now",
    "Important update about your account",
    "Congratulations you won a car",
    "Are you coming to class today"
]


labels = [1, 1, 0, 0, 1, 0, 1, 0]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.25)

model = MultinomialNB()


model.fit(X_train, y_train)


accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)


new_email = ["You have won free tickets"]
new_email_vector = vectorizer.transform(new_email)

prediction = model.predict(new_email_vector)

if prediction[0] == 1:
    print("Spam Mail")
else:
    print("Not Spam Mail")