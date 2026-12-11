"""Topic modeling of Citi tweets by year (LDA).

Install once:  pip install pandas numpy nltk gensim wordcloud matplotlib
Run:           python citi_topic_modeling.py
"""
import re
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import nltk
import pandas as pd
from gensim import corpora, models
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from wordcloud import WordCloud

# ---------- Settings ----------
FOLDER = Path(__file__).resolve().parent
BANKS = ["americanexpress", "bankofamerica", "wellsfargo", "capitalone", "chase", "citi"]
DATA_URL = "https://raw.githubusercontent.com/adb8/Bank-Data/main/"
GLOVE_URL = "https://nlp.stanford.edu/data/glove.6B.zip"  # large download, first run only
YEARS = range(2023, 2012, -1)

MIN_TWEET_LENGTH = 80
FREQUENCY_REQUIREMENT = 5
NUMBER_OF_TOPICS = 3
MINIMUM_WORD_LENGTH = 3
PRINT_NUMBER_WORDS = 30
SAVE_WORD_CLOUDS = True

REMOVE_WORDS = {"acct", "pls", "citi", "citibank", "thx", "thank", "thanks", "please",
                "let", "hi", "ap", "id", "vm", "may", "via", "back", "would", "need",
                "like", "using", "day", "know", "heard", "twitter", "tweeting", "dm",
                "jg", "phn"}


def load_english_words():
    """Returns the GloVe vocabulary, used to filter out non-English words."""
    glove_file = FOLDER / "glove.6B.100d.txt"
    if not glove_file.exists():
        zip_path = FOLDER / "glove.6B.zip"
        if not zip_path.exists():
            print("Downloading GloVe (this takes a while)...")
            partial = FOLDER / "glove.partial"
            urllib.request.urlretrieve(GLOVE_URL, partial)
            partial.rename(zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extract(glove_file.name, FOLDER)
    with open(glove_file, encoding="utf-8") as f:
        return {line.split(" ", 1)[0] for line in f}


def load_bank(bank, stopwords, lemmatizer):
    """Loads one bank's tweets and cleans them. Uses a local CSV if there is one."""
    filename = f"{bank}_data.csv"
    local = FOLDER / filename
    df = pd.read_csv(local if local.exists() else DATA_URL + filename)

    df = df.replace("", float("nan")).dropna()
    df = df[df["Tweet"].str.len() >= MIN_TWEET_LENGTH].reset_index(drop=True)

    def clean(tweet):
        text = " ".join(w for w in tweet.split() if "@" not in w)  # drop handles and emails
        text = re.sub(r"[^a-z ]", "", text.lower())
        words = (w for w in word_tokenize(text) if w not in stopwords)
        return [lemmatizer.lemmatize(w) for w in words]

    df["tokens"] = df["Tweet"].apply(clean)
    return df


def model_year(df, year, english_words):
    """Runs LDA on one year of tweets and prints the topics."""
    rows = df[df["Timestamp"].astype(str).str.contains(str(year))]
    documents = [[w for w in tokens
                  if w in english_words
                  and len(w) >= MINIMUM_WORD_LENGTH
                  and w not in REMOVE_WORDS]
                 for tokens in rows["tokens"]]

    frequency = defaultdict(int)
    for document in documents:
        for word in document:
            frequency[word] += 1
    documents = [[w for w in d if frequency[w] > FREQUENCY_REQUIREMENT] for d in documents]

    dictionary = corpora.Dictionary(documents)
    print(f"\n===== {year}: {len(rows)} tweets =====")
    if len(dictionary) == 0:
        print("Not enough data for this year, skipping.")
        return

    corpus = [dictionary.doc2bow(d) for d in documents]
    lda = models.LdaMulticore(corpus=corpus, id2word=dictionary,
                              num_topics=NUMBER_OF_TOPICS, random_state=100)

    for number, words in lda.print_topics(num_words=PRINT_NUMBER_WORDS):
        print(f"\nTopic {number + 1}: {words}")

    if SAVE_WORD_CLOUDS:
        save_word_clouds(lda, year)


def save_word_clouds(lda, year):
    """Saves one image per year, with a word cloud for each topic."""
    fig, axes = plt.subplots(1, NUMBER_OF_TOPICS, figsize=(6 * NUMBER_OF_TOPICS, 4),
                             squeeze=False)
    topics = lda.show_topics(num_topics=NUMBER_OF_TOPICS, num_words=50, formatted=False)
    for ax, (number, words) in zip(axes[0], topics):
        cloud = WordCloud(background_color="white", width=700, height=400)
        weights = {word: float(weight) for word, weight in words}
        ax.imshow(cloud.generate_from_frequencies(weights))
        ax.set_title(f"{year} - Topic {number + 1}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FOLDER / f"topics_{year}.png")
    plt.close(fig)


def main():
    for resource in ("punkt", "punkt_tab", "wordnet", "stopwords"):
        nltk.download(resource, quiet=True)
    stopwords = set(nltk.corpus.stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    print("Loading tweets...")
    data = {bank: load_bank(bank, stopwords, lemmatizer) for bank in BANKS}
    print(f"Total tweets after filtering: {sum(len(df) for df in data.values())}")

    english_words = load_english_words()
    for year in YEARS:
        model_year(data["citi"], year, english_words)


if __name__ == "__main__":
    main()
