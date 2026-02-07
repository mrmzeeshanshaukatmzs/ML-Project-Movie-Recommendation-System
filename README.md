# 🎬 Movie Recommendation System

A full-stack movie recommendation system built with Streamlit (frontend), FastAPI (backend), and TF-IDF machine learning for intelligent movie suggestions.

---

## 📋 Project Overview

This project consists of three main Python files that work together to create a complete movie recommendation application:

- **movies.py** - Data preprocessing and ML model training
- **main.py** - FastAPI backend server with REST API endpoints
- **app.py** - Streamlit web interface for users

---

## 🗂️ File Descriptions

### 1. movies.py - Machine Learning Pipeline

**Purpose:** Processes raw movie data and creates recommendation models

**What it does:**

- Loads movie metadata from CSV file (`movies_metadata.csv`)
- Cleans the dataset (removes duplicates, handles null values)
- Selects relevant columns: `title`, `overview`, `genres`, `tagline`, `vote_average`, `popularity`
- Processes genre data from JSON format to readable text
- Combines `overview`, `genres`, and `tagline` into a single `tags` field
- Applies NLP preprocessing:
  - Converts text to lowercase
  - Removes punctuation using regex
  - Removes stopwords (common English words like "the", "a", "is")
  - Applies lemmatization (converts words to root form)
- Creates TF-IDF vectors from processed text using scikit-learn
- Builds a title-to-index mapping for fast lookups
- Implements cosine similarity algorithm for recommendations
- Saves trained models as pickle files

**Output files generated:**
- `df.pkl` - Processed movie DataFrame
- `indices.pkl` - Title-to-index mapping
- `tfidf_matrix.pkl` - TF-IDF feature matrix
- `tfidf.pkl` - Fitted TF-IDF vectorizer

**Key Function:**
```python
recommend(title, n=10)  # Returns top 10 similar movies
```

---

### 2. main.py - FastAPI Backend Server

**Purpose:** REST API server that handles all backend logic

**What it does:**

- Loads pickle files created by `movies.py` on startup
- Initializes async TMDB API client with timeout configuration
- Provides multiple API endpoints for frontend consumption
- Handles errors gracefully with try-catch blocks
- Implements CORS middleware for cross-origin requests

**API Endpoints:**

1. **GET /health**
   - Simple health check endpoint
   - Returns: `{"status": "ok"}`

2. **GET /home**
   - Provides home feed movies from TMDB
   - Parameters: `category` (trending/popular/top_rated/now_playing/upcoming), `limit`
   - Returns: List of movie cards with posters

3. **GET /tmdb/search**
   - Searches TMDB database by keyword
   - Parameters: `query` (search term), `page` (pagination)
   - Returns: Raw TMDB response with multiple movie results

4. **GET /movie/id/{tmdb_id}**
   - Fetches complete details for a specific movie
   - Returns: Movie details (title, overview, poster, backdrop, genres, release date)

5. **GET /recommend/genre**
   - Genre-based recommendations using TMDB discover API
   - Parameters: `tmdb_id`, `limit`
   - Returns: Similar movies in the same genre

6. **GET /recommend/tfidf**
   - Content-based recommendations using local TF-IDF model
   - Parameters: `title`, `top_n`
   - Returns: Similar movies based on text similarity

7. **GET /movie/search**
   - Bundle endpoint combining multiple recommendation types
   - Parameters: `query`, `tfidf_top_n`, `genre_limit`
   - Returns: Movie details + TF-IDF recommendations + Genre recommendations

**Key Features:**
- Async TMDB API calls for better performance
- Fallback mechanisms if TF-IDF model doesn't find matches
- Combines local ML model with real-time TMDB data
- Attaches movie posters to TF-IDF recommendations

---

### 3. app.py - Streamlit Frontend

**Purpose:** User-facing web application interface

**What it does:**

- Creates a modern, responsive web interface using Streamlit
- Manages application state and navigation
- Handles user interactions (search, click, navigation)
- Communicates with FastAPI backend via HTTP requests

**Main Components:**

1. **Configuration & Styling**
   - Sets page config (title, icon, wide layout)
   - Custom CSS for modern look (card design, grid layout)
   - Defines API base URL for backend communication

2. **State Management**
   - Tracks current view: `home` or `details`
   - Stores selected movie ID
   - Syncs with URL query parameters for shareable links

3. **Navigation Functions**
   - `goto_home()` - Returns to home page
   - `goto_details(tmdb_id)` - Opens movie details page

4. **API Helpers**
   - `api_get_json()` - Makes HTTP requests to backend with caching
   - `poster_grid()` - Displays movies in adjustable grid layout
   - `parse_tmdb_search_to_cards()` - Processes search results for display

5. **Sidebar Controls**
   - Home button
   - Category selector (trending, popular, etc.)
   - Grid column slider (4-8 columns)

6. **Home View**
   - Search box with autocomplete dropdown
   - Displays matching movies in grid
   - Shows home feed based on selected category
   - Handles both search mode and browse mode

7. **Details View**
   - Movie poster on left side
   - Movie information on right (title, release date, genres, overview)
   - Backdrop image
   - Two recommendation sections:
     - TF-IDF based (similar content)
     - Genre based (same category)

**User Flow:**
1. User types keyword → sees dropdown suggestions + grid results
2. User selects movie → navigates to details page
3. Details page shows movie info + recommendations
4. User can click on recommended movies → repeat cycle

---

## 🔧 How The System Works Together

### Data Flow:

```
1. movies.py (Run Once)
   ↓
   Generates pickle files (df.pkl, indices.pkl, tfidf_matrix.pkl, tfidf.pkl)
   
2. main.py (Backend Server)
   ↓
   Loads pickle files on startup
   Provides REST API endpoints
   
3. app.py (Frontend)
   ↓
   Makes HTTP requests to main.py
   Displays results to user
```

### Recommendation Logic:

**TF-IDF Method:**
- User selects a movie (e.g., "Avatar")
- System finds movie's TF-IDF vector in the matrix
- Calculates cosine similarity with all other movies
- Returns top N most similar movies
- Enriches results with TMDB posters and metadata

**Genre Method:**
- Fetches movie details from TMDB
- Extracts primary genre
- Queries TMDB for popular movies in same genre
- Filters out the original movie

---

## 📦 Required Files & Setup

**Files you need to provide:**
- `movies_metadata.csv` - Movie dataset (download separately)
- `.env` file with: `TMDB_API_KEY=your_api_key`

**Files generated by movies.py:**
- `df.pkl`
- `indices.pkl`
- `tfidf_matrix.pkl`
- `tfidf.pkl`

**Installation Steps:**
1. Install dependencies: `pip install fastapi streamlit pandas numpy scikit-learn nltk httpx requests python-dotenv uvicorn`
2. Download NLTK data: `python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"`
3. Run `movies.py` once to generate pickle files
4. Start backend: `uvicorn main:app --reload`
5. Start frontend: `streamlit run app.py`

---

## 🎯 Key Technologies Used

- **Streamlit** - Web UI framework
- **FastAPI** - Backend API framework
- **Pandas** - Data manipulation
- **NumPy** - Numerical operations
- **Scikit-learn** - TF-IDF vectorization and cosine similarity
- **NLTK** - Text preprocessing (stopwords, lemmatization)
- **HTTPX** - Async HTTP client for TMDB API
- **TMDB API** - Movie database for posters and metadata

---

## 🔍 Technical Details

**Machine Learning Approach:**
- Content-based filtering using TF-IDF
- Measures similarity between movie descriptions
- Cosine similarity score range: 0 (different) to 1 (identical)

**Text Processing:**
- Combines overview + genres + tagline
- Removes noise (stopwords, punctuation)
- Lemmatizes words to root form
- Converts to numerical vectors using TF-IDF

**Frontend Features:**
- Session state management
- URL-based navigation
- Responsive grid layout
- Caching for performance
- Error handling with user-friendly messages

**Backend Features:**
- Async operations
- Multiple recommendation strategies
- Fallback mechanisms
- CORS enabled for web access
- Comprehensive error handling

---

## 📝 Notes

- The system uses a hybrid approach: local ML model + TMDB API
- Search works even if movie isn't in local dataset (uses TMDB)
- TF-IDF recommendations only work for movies in the local dataset
- Genre recommendations always work (uses TMDB)
- The bundle endpoint provides both recommendation types together