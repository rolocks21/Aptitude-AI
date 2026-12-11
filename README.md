# Citi Tweet Topic Modeling

Finds recurring themes in tweets about Citi, year by year from 2013 to 2023, using Latent Dirichlet Allocation (LDA).

This work began in the Aptitude and Citi summer program (June to August 2023), as part of a 5-person team. The script was later cleaned up into a single runnable file.

## How it works

1. **Load** tweet data for six financial companies: American Express, Bank of America, Wells Fargo, Capital One, Chase and Citi.
2. **Filter** out incomplete rows and tweets shorter than 80 characters.
3. **Clean** the text: remove handles, emails, punctuation and stopwords, then tokenize and lemmatize.
4. **Keep English words** found in the GloVe vocabulary, and drop rare or uninformative words.
5. **Model** three topics for each year of Citi tweets with Gensim's LDA.
6. **Visualize** each year's topics as word clouds.

All six datasets are cleaned and counted. Topic modeling is run on the Citi data only.

## Setup

```bash
pip install pandas numpy nltk gensim wordcloud matplotlib
python citi_topic_modeling.py
```

The first run downloads the NLTK resources and the GloVe vectors, which are a large download.

## Data

The tweet data is not included in this repository. Place these files next to the script:

- `americanexpress_data.csv`
- `bankofamerica_data.csv`
- `wellsfargo_data.csv`
- `capitalone_data.csv`
- `chase_data.csv`
- `citi_data.csv`

Each file needs a `Tweet` column and a `Timestamp` column that includes the year.

## Output

- Total number of tweets remaining after filtering
- The top 30 words in each topic, for each year
- One word cloud image per year (`topics_<year>.png`)

## Settings

These can be changed at the top of the script.

| Setting | Default | Meaning |
|---|---|---|
| `NUMBER_OF_TOPICS` | 3 | Topics per year |
| `MIN_TWEET_LENGTH` | 80 | Minimum tweet length in characters |
| `MINIMUM_WORD_LENGTH` | 3 | Minimum word length |
| `FREQUENCY_REQUIREMENT` | 5 | A word must appear more than this many times in a year |
| `PRINT_NUMBER_WORDS` | 30 | Words shown per topic |
| `SAVE_WORD_CLOUDS` | True | Whether to save word cloud images |

## Limitations

- The number of topics was set by hand and not tuned with coherence scores.
- GloVe is used only as a word list, not as input to the model.
- Topics are modeled separately for each year, so topic numbers don't match across years.
