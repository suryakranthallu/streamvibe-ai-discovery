import streamlit as st
import pandas as pd
import requests
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- API CONFIGURATION ---
# 🚨 PASTE YOUR TMDB API KEY HERE 🚨
TMDB_API_KEY = "995dda37399315b3ed4b7a3093740aca"

def fetch_movie_details(movie_id):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}&language=en-US"
    try:
        response = requests.get(url, timeout=5)
        data = response.json()
        release_date = data.get('release_date', '')
        year = release_date.split('-')[0] if release_date else 'N/A'
        return {
            'poster': f"https://image.tmdb.org/t/p/w500{data.get('poster_path')}" if data.get('poster_path') else "https://upload.wikimedia.org/wikipedia/commons/6/65/No-Image-Placeholder.svg",
            'backdrop': f"https://image.tmdb.org/t/p/w1280{data.get('backdrop_path')}" if data.get('backdrop_path') else None,
            'rating': round(data.get('vote_average', 0), 1),
            'year': year
        }
    except:
        return {'poster': "https://upload.wikimedia.org/wikipedia/commons/6/65/No-Image-Placeholder.svg", 'backdrop': None, 'rating': 0.0, 'year': 'N/A'}

def robust_parse(text):
    try:
        items = ast.literal_eval(text)
        return [item['name'] for item in items] if isinstance(items, list) else []
    except:
        return []

# --- PAGE CONFIG & VIBRANT CSS ---
st.set_page_config(page_title="StreamVibe AI", page_icon="🍿", layout="wide")

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;900&display=swap');
    #MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; background-color: #0b0f19; color: #ffffff; }
    
    /* Search Bar Styling */
    div[data-baseweb="select"] > div { background-color: rgba(255,255,255,0.05); color: white; border: 1px solid rgba(255,255,255,0.2); border-radius: 8px; font-size: 1.1rem; }
    
    /* Glowing Movie Cards */
    @keyframes fadeInUp { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }
    .movie-card { 
        background-color: #151a27; 
        border-radius: 10px; 
        padding: 10px; 
        box-shadow: 0 4px 15px rgba(0,0,0,0.5); 
        transition: all 0.3s ease; 
        margin-bottom: 20px; 
        animation: fadeInUp 0.5s ease-out forwards; 
        text-align: center;
        border-top: 3px solid transparent;
    }
    .movie-card:hover { 
        transform: translateY(-8px); 
        box-shadow: 0 20px 30px rgba(229, 9, 20, 0.2); 
        border-top: 3px solid #e50914; /* Red accent on hover */
    }
    .card-title { font-size: 1.05rem; font-weight: 800; margin-top: 12px; margin-bottom: 5px; line-height: 1.2; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
    .card-match { color: #10b981; font-weight: 800; font-size: 0.9rem; background: rgba(16, 185, 129, 0.1); padding: 4px 8px; border-radius: 6px; display: inline-block; margin-bottom: 10px;}
    
    /* Mini Genre Pills for Bottom Cards */
    .mini-genres { display: flex; justify-content: center; gap: 4px; margin-bottom: 15px; flex-wrap: wrap;}
    .mini-pill { background-color: #2a3144; color: #9ca3af; font-size: 0.65rem; padding: 2px 6px; border-radius: 4px; font-weight: 600; text-transform: uppercase;}

    /* Hero Banner */
    .hero-container { position: relative; width: 100%; height: 60vh; min-height: 500px; border-radius: 16px; background-size: cover; background-position: center 15%; margin-bottom: 30px; box-shadow: 0 10px 40px rgba(0,0,0,0.8); overflow: hidden; border: 1px solid rgba(255,255,255,0.05);}
    .hero-overlay { position: absolute; bottom: 0; left: 0; width: 100%; height: 100%; background: linear-gradient(90deg, rgba(11,15,25,0.95) 0%, rgba(11,15,25,0.6) 50%, transparent 100%), linear-gradient(to top, #0b0f19 0%, rgba(11,15,25,0.2) 40%, transparent 100%); display: flex; flex-direction: column; justify-content: flex-end; padding: 50px; }
    .hero-title { font-size: 4.5rem; font-weight: 900; text-shadow: 2px 2px 4px rgba(0,0,0,0.8); margin: 0; line-height: 1.1; max-width: 70%;}
    .hero-desc { font-size: 1.15rem; max-width: 55%; margin-top: 15px; color: #d1d5db; text-shadow: 1px 1px 3px rgba(0,0,0,0.8); line-height: 1.5; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }
    .logo-text { text-align: center; font-size: 3.5rem; font-weight: 900; letter-spacing: -1px; margin-bottom: 0; background: linear-gradient(to right, #ff2a2a, #b20710); -webkit-background-clip: text; -webkit-text-fill-color: transparent; cursor: pointer;}
    
    /* Guide Banner */
    .guide-box { background: linear-gradient(135deg, #151a27, #1a2035); border-left: 4px solid #e50914; padding: 20px; border-radius: 8px; margin-top: 20px; margin-bottom: 30px; box-shadow: 0 4px 10px rgba(0,0,0,0.3);}
    .guide-step { font-size: 1.05rem; color: #e5e7eb; margin-bottom: 8px;}
    .guide-icon { font-size: 1.2rem; margin-right: 8px;}
    </style>
""", unsafe_allow_html=True)

# --- ML CORE ENGINE ---
@st.cache_resource
def initialize_ai_engine():
    data = pd.read_csv("tmdb_updated_2026.csv")
    data = data[['id', 'title', 'genres', 'overview', 'keywords']].fillna('')
    data['clean_genres'] = data['genres'].apply(robust_parse)
    data['clean_keywords'] = data['keywords'].apply(robust_parse)
    data['metadata_soup'] = data.apply(lambda x: str(x['overview']) + " " + " ".join(x['clean_genres']) + " " + " ".join(x['clean_keywords']), axis=1).str.lower()
    
    tfidf_model = TfidfVectorizer(stop_words='english', max_features=10000)
    tfidf_matrix = tfidf_model.fit_transform(data['metadata_soup'])
    return data, tfidf_model, tfidf_matrix

try:
    df, tfidf_model, tfidf_matrix = initialize_ai_engine()
except FileNotFoundError:
    st.error("🚨 Dataset Not Found! Make sure your CSV is in the folder.")
    st.stop()

# --- STATE MANAGEMENT ---
if 'active_movie' not in st.session_state:
    st.session_state.active_movie = None

def set_active_movie(movie_name):
    st.session_state.active_movie = movie_name

def clear_active_movie():
    st.session_state.active_movie = None

# --- HEADER LOGO ---
st.markdown("<p class='logo-text'>STREAMVIBE</p>", unsafe_allow_html=True)

# --- SEARCH BAR ---
movie_options = [""] + list(df['title'].values)
search_selection = st.selectbox(
    "Search or type to autocomplete:", 
    movie_options, 
    index=0, 
    key="search_bar",
    label_visibility="collapsed",
    placeholder="Search for any movie to begin..."
)

if search_selection != "" and search_selection != st.session_state.active_movie:
    set_active_movie(search_selection)
    st.rerun()

# ==========================================
# VIEW 1: THE DISCOVER HOME PAGE & GUIDE
# ==========================================
if st.session_state.active_movie is None:
    
    # 🌟 NEW USER GUIDE 🌟
    st.markdown("""
        <div class="guide-box">
            <h3 style="margin-top: 0; color: #ffffff; font-weight: 800;">Welcome to the AI Discovery Engine</h3>
            <div class="guide-step"><span class="guide-icon">🔍</span> <b>Search:</b> Type any movie title into the bar above.</div>
            <div class="guide-step"><span class="guide-icon">🧠</span> <b>Analyze:</b> The AI instantly reads the plot, tone, and keywords.</div>
            <div class="guide-step"><span class="guide-icon">🎯</span> <b>Discover:</b> It mathematically calculates the 5 closest cinematic matches in our database.</div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<h2 style='margin-top: 10px; font-weight: 800;'>🎲 Explore Random Titles</h2>", unsafe_allow_html=True)
    
    random_movies = df.sample(5)
    cols = st.columns(5)
    
    for i, (_, row) in enumerate(random_movies.iterrows()):
        details = fetch_movie_details(row['id'])
        # Extract top 2 genres for the mini-pills
        card_genres = row['clean_genres'][:2]
        genre_html = "".join([f'<span class="mini-pill">{g}</span>' for g in card_genres])
        
        with cols[i]:
            st.markdown('<div class="movie-card">', unsafe_allow_html=True)
            st.image(details['poster'], use_container_width=True)
            st.markdown(f'<div class="card-title" title="{row["title"]}">{row["title"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="mini-genres">{genre_html}</div>', unsafe_allow_html=True)
            
            if st.button("Find Similar", key=f"btn_{row['id']}", use_container_width=True):
                set_active_movie(row['title'])
                st.rerun()
                
            st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# VIEW 2: THE RECOMMENDATION ENGINE
# ==========================================
else:
    active_title = st.session_state.active_movie
    st.button("← Back to Home", on_click=clear_active_movie)
    
    with st.spinner("Calculating vector geometry..."):
        idx = df[df['title'] == active_title].index[0]
        target_id = df['id'].iloc[idx]
        target_overview = df['overview'].iloc[idx]
        target_genres = df['clean_genres'].iloc[idx]
        
        target_details = fetch_movie_details(target_id)
        hero_genres_str = " • ".join(target_genres[:3]) if target_genres else "Cinematic Event"
        
        if target_details['backdrop']:
            st.markdown(f"""
                <div class="hero-container" style="background-image: url('{target_details['backdrop']}');">
                    <div class="hero-overlay">
                        <h1 class="hero-title">{active_title}</h1>
                        <p style="color: #10b981; font-weight: bold; font-size: 1.1rem; margin-bottom: 10px;">⭐ {target_details['rating']}/10 Rating • {target_details['year']} • {hero_genres_str}</p>
                        <p class="hero-desc">{target_overview}</p>
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        similarity_scores = list(enumerate(cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()))
        sorted_matches = sorted(similarity_scores, key=lambda x: x[1], reverse=True)[1:6]
        
        st.markdown(f"<h3 style='margin-bottom: 15px; font-weight: 800;'>More like {active_title}</h3>", unsafe_allow_html=True)
        
        cols = st.columns(5)
        
        for i, (match_idx, score) in enumerate(sorted_matches):
            movie_id = df['id'].iloc[match_idx]
            title = df['title'].iloc[match_idx]
            card_genres = df['clean_genres'].iloc[match_idx][:2]
            
            details = fetch_movie_details(movie_id)
            genre_html = "".join([f'<span class="mini-pill">{g}</span>' for g in card_genres])
            
            with cols[i]:
                st.markdown('<div class="movie-card">', unsafe_allow_html=True)
                st.image(details['poster'], use_container_width=True)
                st.markdown(f"""
                    <div class="card-title" title="{title}">{title}</div>
                    <div class="card-match">{int(score * 100)}% Vector Match</div>
                    <div class="mini-genres">{genre_html}</div>
                """, unsafe_allow_html=True)
                
                if st.button("Explore This", key=f"rec_btn_{movie_id}", use_container_width=True):
                    set_active_movie(title)
                    st.rerun()
                    
                st.markdown('</div>', unsafe_allow_html=True)