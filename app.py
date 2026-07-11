
import streamlit as st
import pickle
import matplotlib.pyplot as plt

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Netflix Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# ------------------ LOAD DATA ------------------
try:
    df = pickle.load(open("netflix_df.pkl", "rb"))
    similarity = pickle.load(open("similarity.pkl", "rb"))
except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()

# ------------------ CSS ------------------
st.markdown("""
<style>

.stApp{
    background-color:#141414;
    color:white;
}

.main-title{
    text-align:center;
    color:#E50914;
    font-size:60px;
    font-weight:bold;
}

.sub-title{
    text-align:center;
    color:#cccccc;
    font-size:20px;
    margin-bottom:30px;
}

.movie-card{
    background-color:#222222;
    padding:20px;
    border-radius:15px;
    text-align:center;
    margin-bottom:15px;
    border:1px solid #333333;
}

.movie-card:hover{
    border:1px solid #E50914;
}

.stButton>button{
    background-color:#E50914;
    color:white;
    width:100%;
    height:50px;
    border-radius:10px;
    font-size:18px;
    font-weight:bold;
}
[data-testid="stMetricValue"] {
    color: white !important;
    font-size: 45px !important;
    font-weight: bold !important;
}

[data-testid="stMetricLabel"] {
    color: #E50914 !important;
    font-size: 18px !important;
}

</style>
""", unsafe_allow_html=True)
#------------------SIDEBAR------------------
st.sidebar.title("🎬 Netflix Recommender")

st.sidebar.info(
    """
    AI-powered Movie Recommendation System

    Features:
    ✔ Content-Based Filtering
    ✔ TF-IDF Vectorization
    ✔ Similarity Search
    ✔ Netflix Analytics Dashboard
    """
)

# ------------------ HEADER ------------------
st.markdown(
    '<div class="main-title">🎬 NETFLIX RECOMMENDER</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">AI Powered Movie Recommendation System</div>',
    unsafe_allow_html=True
)

# ------------------ STATS ------------------
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div style='background:#222;padding:20px;border-radius:15px;text-align:center'>
    <h3 style='color:#E50914'>🎬 Movies</h3>
    <h1 style='color:white'>8807</h1>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div style='background:#222;padding:20px;border-radius:15px;text-align:center'>
    <h3 style='color:#E50914'>⭐ Recommendations</h3>
    <h1 style='color:white'>10</h1>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div style='background:#222;padding:20px;border-radius:15px;text-align:center'>
    <h3 style='color:#E50914'>🤖 Model</h3>
    <h1 style='color:white'>TF-IDF</h1>
    </div>
    """, unsafe_allow_html=True)

# ------------------ SELECT MOVIE ------------------
movie_name = st.selectbox(
    "🍿 Select a Movie",
    df["title"].values
)

# ------------------ RECOMMEND FUNCTION ------------------
def recommend(movie):

    idx = df[df["title"] == movie].index[0]

    distances = similarity[idx]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:11]

    recommendations = []

    for i in movie_list:
        recommendations.append(
            df.iloc[i[0]]["title"]
        )

    return recommendations

# ------------------ BUTTON ------------------
if st.button("🚀 Get Recommendations"):

    movies = recommend(movie_name)

    st.subheader("🎯 Recommended For You")

    cols = st.columns(5)

    for index, movie in enumerate(movies):

      movie_data = df[df["title"] == movie].iloc[0]

      year = movie_data.get("release_year", "N/A")
      rating = movie_data.get("rating", "N/A")
      genre = str(movie_data.get("listed_in", "N/A"))[:35]

      with cols[index % 5]:

        st.markdown(
            f"""
            <div class="movie-card">
                <h3>{movie}</h3>
                <hr>
                <p>📅 {year}</p>
                <p>⭐ {rating}</p>
                <p>🎭 {genre}</p>
            </div>
            """,
            unsafe_allow_html=True
        )
#  Analytics Dashboard----------------------------
st.markdown("---")

st.header("📊 Netflix Insights Dashboard")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Movies vs TV Shows")

    fig, ax = plt.subplots()

    df["type"].value_counts().plot(
        kind="bar",
        ax=ax
    )

    st.pyplot(fig)

with col2:

    st.subheader("Top Ratings")

    fig, ax = plt.subplots()

    df["rating"].value_counts().head(10).plot(
        kind="bar",
        ax=ax
    )

    st.pyplot(fig)

st.subheader("Top Genres")

fig, ax = plt.subplots(figsize=(10,5))

df["listed_in"].value_counts().head(10).plot(
    kind="bar",
    ax=ax
)

st.pyplot(fig)


# ------------------ FOOTER ------------------
st.markdown("---")
st.caption("Built with Python • Machine Learning • Streamlit")
