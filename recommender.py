import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class JarvisRecommender:
    def __init__(self, data_file):
        self.data_file = Path(data_file)
        self.display_categories = ["quotes", "music", "movies", "tips"]
        self.records = self._load_data()
        self.categories = self.display_categories.copy()
        self.vectorizer = TfidfVectorizer(stop_words="english")

        # These dictionaries convert normal user words into structured search signals.
        self.category_triggers = {
            "quotes": ["quote", "quotes", "motivate", "motivation", "inspire", "line"],
            "music": ["music", "song", "songs", "lyrics", "lyrical", "listen", "playlist"],
            "movies": ["movie", "movies", "film", "films", "watch", "cinema"],
            "tips": ["tip", "tips", "advice", "study", "stress", "focus", "help"],
        }
        self.language_triggers = {
            "hindi": ["hindi", "bollywood"],
            "english": ["english"],
            "marathi": ["marathi"],
            "punjabi": ["punjabi"],
        }
        self.mood_triggers = {
            "sad": ["sad", "down", "upset", "cry", "lonely", "hurt"],
            "heartbreak": ["heartbreak", "breakup", "broken"],
            "romantic": ["romantic", "love", "crush", "relationship"],
            "motivational": ["motivate", "motivated", "motivation", "inspire", "inspiring"],
            "confidence": ["confidence", "confident", "self belief", "courage"],
            "stress": ["stress", "stressed", "anxious", "anxiety", "worried", "pressure"],
            "calm": ["calm", "relax", "peaceful", "soft", "gentle"],
            "study": ["study", "exam", "revision", "homework", "learn"],
            "focus": ["focus", "distracted", "unfocused", "productivity"],
            "party": ["party", "dance", "celebration", "fun"],
            "energy": ["energy", "energetic", "power", "gym"],
        }
        self.intent_triggers = {
            "quote": ["quote", "quotes", "line", "motivation", "motivate"],
            "song": ["song", "songs", "music", "lyrics", "lyrical", "listen"],
            "movie": ["movie", "movies", "film", "watch"],
            "study_tip": ["study", "exam", "revision", "homework", "learn"],
            "stress_tip": ["stress", "stressed", "anxious", "relax", "calm", "breathing"],
            "focus_tip": ["focus", "distracted", "productivity", "procrastinating"],
        }

        # TF-IDF uses structured fields only, so generic words in the final display text do not confuse ranking.
        searchable_text = [record["search_text"] for record in self.records]
        self.tfidf_matrix = self.vectorizer.fit_transform(searchable_text)

    def _load_data(self):
        records = []

        with self.data_file.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)

            for row in reader:
                cleaned_row = {
                    (key or "").strip().lstrip("\ufeff"): (value or "").strip()
                    for key, value in row.items()
                }

                if not cleaned_row.get("category"):
                    continue

                intent_list = self._split_field(cleaned_row.get("intent", cleaned_row.get("keywords", "")))
                mood_list = self._split_field(cleaned_row.get("mood", ""))
                tag_list = self._split_field(cleaned_row.get("tags", cleaned_row.get("keywords", "")))
                language = cleaned_row.get("language", "any").lower() or "any"

                search_text = " ".join(
                    [
                        cleaned_row.get("category", ""),
                        cleaned_row.get("title", ""),
                        " ".join(intent_list),
                        " ".join(mood_list),
                        language,
                        " ".join(tag_list),
                    ]
                ).lower()

                records.append(
                    {
                        "category": cleaned_row["category"].lower(),
                        "title": cleaned_row.get("title", ""),
                        "intent_list": intent_list,
                        "mood_list": mood_list,
                        "language": language,
                        "tag_list": tag_list,
                        "text": cleaned_row.get("text", ""),
                        "link": cleaned_row.get("link", ""),
                        "search_text": search_text,
                    }
                )

        return records

    def _split_field(self, value):
        return [part.strip().lower() for part in value.split(",") if part.strip()]

    def _get_adjusted_scores(self, query):
        query_text = query.lower().strip()
        query_vector = self.vectorizer.transform([query_text])
        similarity_scores = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        query_features = self._extract_query_features(query_text)

        adjusted_scores = []
        for index, score in enumerate(similarity_scores):
            bonus = self._calculate_structured_bonus(self.records[index], query_features, query_text)
            adjusted_scores.append(score + bonus)

        return adjusted_scores

    def _extract_query_features(self, query_text):
        moods = self._find_matches(query_text, self.mood_triggers)

        # Friendly fallback mapping: stressed/study queries should prefer calm songs over random songs.
        if "stress" in moods or "study" in moods or "focus" in moods:
            moods.add("calm")
        if "heartbreak" in moods:
            moods.add("sad")
        if "motivational" in moods:
            moods.add("energy")

        return {
            "categories": self._find_matches(query_text, self.category_triggers),
            "languages": self._find_matches(query_text, self.language_triggers),
            "moods": moods,
            "intents": self._find_matches(query_text, self.intent_triggers),
        }

    def _find_matches(self, query_text, trigger_map):
        matches = set()

        for label, triggers in trigger_map.items():
            if any(trigger in query_text for trigger in triggers):
                matches.add(label)

        return matches

    def _calculate_structured_bonus(self, record, query_features, query_text):
        bonus = 0.0

        if record["category"] in query_features["categories"]:
            bonus += 0.25

        matched_intents = query_features["intents"].intersection(record["intent_list"])
        bonus += min(len(matched_intents) * 0.30, 0.45)

        matched_moods = query_features["moods"].intersection(record["mood_list"])
        bonus += min(len(matched_moods) * 0.35, 0.55)

        if query_features["languages"] and record["category"] == "music":
            if record["language"] in query_features["languages"]:
                bonus += 0.45
            else:
                bonus -= 0.20

        tag_hits = sum(1 for tag in record["tag_list"] if tag in query_text)
        bonus += min(tag_hits * 0.07, 0.21)

        return bonus

    def _get_ranked_indexes_for_category(self, category, adjusted_scores, limit):
        category_indexes = [
            index for index, record in enumerate(self.records) if record["category"] == category
        ]

        ranked_indexes = sorted(
            category_indexes,
            key=lambda index: adjusted_scores[index],
            reverse=True,
        )

        return ranked_indexes[:limit]

    def _build_result(self, index, adjusted_scores, rank_in_category):
        record = self.records[index]
        return {
            "category": record["category"],
            "title": record["title"],
            "text": record["text"],
            "link": record["link"],
            "score": float(adjusted_scores[index]),
            "rank_in_category": rank_in_category,
            "show_in_default": rank_in_category == 1,
        }

    def get_recommendations(self, query, top_n=4):
        if not query.strip():
            return []

        adjusted_scores = self._get_adjusted_scores(query)
        recommendations = []
        requested_categories = self.display_categories[:top_n]

        # API/default lightweight view: one best result per category.
        for category in requested_categories:
            ranked_indexes = self._get_ranked_indexes_for_category(category, adjusted_scores, limit=1)
            for rank, index in enumerate(ranked_indexes, start=1):
                recommendations.append(self._build_result(index, adjusted_scores, rank))

        return recommendations

    def get_display_results(self, query, per_category_limit=4):
        if not query.strip():
            return []

        adjusted_scores = self._get_adjusted_scores(query)
        results = []

        # UI view: keep extra results hidden so category buttons can reveal more items.
        for category in self.display_categories:
            ranked_indexes = self._get_ranked_indexes_for_category(
                category,
                adjusted_scores,
                limit=per_category_limit,
            )

            for rank, index in enumerate(ranked_indexes, start=1):
                results.append(self._build_result(index, adjusted_scores, rank))

        return results

    def get_categories(self):
        return self.categories

    def predict_mood(self, query):
        query_text = query.lower()

        mood_keywords = {
            "sad": ["sad", "down", "upset", "lonely", "hurt", "cry", "heartbreak", "breakup"],
            "stressed": ["stressed", "stress", "anxious", "worried", "tired", "overwhelmed"],
            "motivated": ["motivate", "motivated", "inspired", "confident", "ready", "energy"],
            "distracted": ["distracted", "unfocused", "procrastinating", "study", "focus", "lazy"],
        }

        # This is a simple rule-based label so beginners can understand it easily.
        for mood, keywords in mood_keywords.items():
            if any(keyword in query_text for keyword in keywords):
                return mood

        return "neutral"