# AI Recommendation Assistant

A beginner-friendly Flask web app that recommends useful content from a local CSV knowledge base. The user enters a message such as "I feel sad", "I am stressed", "sad Hindi song", or "I want to study better", and the app returns recommendations from four categories: Quotes, Music, Movies, and Tips.

## Features

- Single-page Flask interface
- TF-IDF and cosine similarity recommendation engine
- Structured CSV schema for cleaner matching
- One featured result from each category by default
- Category buttons to view more results from one category
- Mood labels: `sad`, `stressed`, `motivated`, `distracted`, or `neutral`
- Local CSV dataset, so no database is required
- Optional JSON API endpoint at `/api/recommend`

## Project Structure

```text
AI Recommendation Assistant/
|-- app.py
|-- recommender.py
|-- requirements.txt
|-- README.md
|-- data/
|   |-- recommendations_structured.csv
|   `-- recommendations_v2.csv
|-- static/
|   `-- style.css
`-- templates/
    `-- index.html
```

## Setup

1. Open a terminal in the project folder.

```bash
cd "D:\New project"
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Run the app.

```bash
python app.py
```

4. Open the website.

```text
http://127.0.0.1:5000/
```

## Dataset Schema

The app now uses a structured CSV file:

```text
data/recommendations_structured.csv
```

The columns are:

```csv
category,title,intent,mood,language,tags,text,link
```

Column meaning:

- `category`: Main output group, such as `quotes`, `music`, `movies`, or `tips`.
- `title`: Recommendation title shown on the card.
- `intent`: What kind of request the row answers, such as `song`, `movie`, `quote`, `study_tip`, `stress_tip`, or `focus_tip`.
- `mood`: Emotional or need-based labels, such as `sad`, `romantic`, `motivational`, `stress`, `calm`, or `study`.
- `language`: Used mainly for songs, such as `hindi`, `english`, `marathi`, `punjabi`, or `any`.
- `tags`: Extra short matching words, such as artist name, topic, or special context.
- `text`: Recommendation message displayed to the user.
- `link`: External resource link opened by the button.

Example row:

```csv
music,Channa Mereya (Hindi),song,"sad, heartbreak",hindi,"bollywood, breakup, arijit","For a Hindi lyrical song when you feel emotional or heartbroken, Channa Mereya is a strong pick.",https://www.youtube.com/results?search_query=Channa+Mereya+lyrics
```

## How Recommendations Work

1. The user enters a message.
2. Flask sends the message to `recommender.py`.
3. The recommender detects structured signals like category, intent, mood, and language.
4. TF-IDF converts the structured dataset text into vectors.
5. Cosine similarity compares the user query with dataset rows.
6. Extra structured bonuses improve ranking for exact mood, intent, and language matches.
7. The app returns the best results category-wise.

## Why The Structured Schema Helps

The older CSV used one large `keywords` column. That made the recommender confused because category words, mood words, language words, and topic words were all mixed together.

The new schema separates them into:

- `intent`
- `mood`
- `language`
- `tags`

This makes prompts like `sad Hindi song`, `romantic Punjabi song`, `I am stressed`, and `I want to study better` rank more correctly.

## Main Files

### `app.py`

- Starts the Flask app
- Loads `recommendations_structured.csv`
- Handles the home page route `/`
- Handles the API route `/api/recommend`

### `recommender.py`

- Loads the structured CSV data
- Builds the TF-IDF matrix
- Detects intent, mood, language, and category signals
- Uses cosine similarity and structured scoring
- Returns ranked recommendations

### `templates/index.html`

- Builds the webpage layout
- Shows input box, buttons, mood label, and recommendation cards
- Contains small JavaScript for category filtering

### `static/style.css`

- Contains the dark modern UI design
- Styles cards, buttons, layout, and category filters

## How To Add More Data Later

Add a new row in `data/recommendations_structured.csv` using this format:

```csv
category,title,intent,mood,language,tags,text,link
```

Example:

```csv
tips,Quick Walk Break,stress_tip,"stress, relax",any,"walk, reset, recharge","Take a 5-minute walk away from your screen to reset your mind and body.",https://www.mayoclinic.org/healthy-lifestyle/stress-management
```

After editing the CSV, stop and restart Flask so the app reloads the data.

## Example Inputs

- `I feel sad`
- `I am stressed`
- `Motivate me`
- `sad Hindi song`
- `romantic Punjabi song`
- `I want to study better`
- `Suggest a movie`

## Future Improvements

- Add more songs and more languages
- Add more movie and quote entries
- Deploy the app online
- Add user favorites or search history
- Use embeddings or advanced NLP models later