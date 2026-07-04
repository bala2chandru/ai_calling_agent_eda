import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Calling Agent EDA",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #f5f7fa; color: #1a1a2e; }
    [data-testid="stSidebar"] { background-color: #eef1f8; border-right: 1px solid #dde2ef; }
    [data-testid="stSidebar"] * { color: #2c3060 !important; }

    .kpi-card {
        background: #ffffff;
        border: 1px solid #dde2ef;
        border-top: 4px solid #5b6af0;
        border-radius: 12px;
        padding: 18px 20px;
        text-align: center;
        box-shadow: 0 2px 10px rgba(91,106,240,0.08);
    }
    .kpi-value { font-size: 2rem; font-weight: 800; color: #5b6af0; margin: 0; }
    .kpi-label { font-size: 0.75rem; color: #6b7280; margin-top: 4px;
                 letter-spacing: 0.5px; text-transform: uppercase; }

    .section-header {
        font-size: 1.2rem; font-weight: 700; color: #2c3060;
        border-left: 4px solid #5b6af0; padding-left: 10px;
        margin: 22px 0 14px 0;
    }
    .stTabs [data-baseweb="tab"] { color: #6b7280; font-weight: 500; }
    .stTabs [data-baseweb="tab"][aria-selected="true"] { color: #5b6af0; font-weight: 700; }
    h1, h2, h3 { color: #2c3060; }
</style>
""", unsafe_allow_html=True)

# ── Colors ────────────────────────────────────────────────────────────────────
COLORS = ['#5b6af0','#f0834a','#2ecc71','#e74c3c','#9b59b6','#1abc9c']
INTENT_PALETTE = {
    'greeting':    '#5b6af0',
    'order':       '#f0834a',
    'query':       '#2ecc71',
    'reservation': '#e74c3c',
    'cancel':      '#9b59b6',
    'complaint':   '#1abc9c'
}
PT = 'plotly_white'

# ── Load Data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('ai_calling_agent_dataset_1000.csv')
    df['text_length'] = df['text'].str.len()
    df['word_count']  = df['text'].str.split().str.len()
    return df

df = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📞 AI Calling Agent")
    st.markdown("**EDA Dashboard**")
    st.markdown("---")
    st.markdown("### 🔎 Filters")

    intent_filter = st.multiselect("Intent", df['intent'].unique().tolist(),
                                   default=df['intent'].unique().tolist())
    location_filter = st.multiselect("Location", df['location'].unique().tolist(),
                                     default=df['location'].unique().tolist())
    food_filter = st.multiselect("Food Item", df['food_item'].unique().tolist(),
                                 default=df['food_item'].unique().tolist())
    time_filter = st.multiselect("Time", df['time'].unique().tolist(),
                                 default=df['time'].unique().tolist())

    st.markdown("---")
    st.markdown("**📊 Dataset:** AI Calling Agent")
    st.markdown("**🗃️ Rows:** 1,200 | **Cols:** 5")
    st.markdown("**🎯 Intents:** 6 | **🍕 Foods:** 5")

# ── Filter ────────────────────────────────────────────────────────────────────
fdf = df[
    df['intent'].isin(intent_filter) &
    df['location'].isin(location_filter) &
    df['food_item'].isin(food_filter) &
    df['time'].isin(time_filter)
]

if fdf.empty:
    st.warning("⚠️ No data for selected filters. Please adjust.")
    st.stop()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("<h1 style='color:#5b6af0;'>📞 AI Calling Agent — EDA Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#6b7280;'>Analyzing intent patterns, food preferences, location trends & time-based behavior of an AI-powered calling agent.</p>", unsafe_allow_html=True)
st.markdown("---")

# ── KPIs ──────────────────────────────────────────────────────────────────────
top_intent = fdf['intent'].value_counts().idxmax()
top_food   = fdf['food_item'].value_counts().idxmax()
top_loc    = fdf['location'].value_counts().idxmax()
peak_time  = fdf['time'].value_counts().idxmax()
avg_words  = fdf['word_count'].mean()

k1, k2, k3, k4, k5 = st.columns(5)
for col, val, label in zip(
    [k1, k2, k3, k4, k5],
    [f"{len(fdf):,}", top_intent, top_food, top_loc, peak_time],
    ["Total Calls", "Top Intent", "Top Food", "Busiest Location", "Peak Time"]
):
    with col:
        st.markdown(f"""<div class='kpi-card'>
            <p class='kpi-value'>{val}</p>
            <p class='kpi-label'>{label}</p>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Intent Analysis",
    "🍕 Food & Location",
    "🕐 Time Patterns",
    "🔀 Cross Analysis",
    "💬 Text Analysis"
])

# ── Tab 1: Intent ─────────────────────────────────────────────────────────────
with tab1:
    st.markdown("<div class='section-header'>Intent Distribution</div>", unsafe_allow_html=True)
    ic = fdf['intent'].value_counts().reset_index()
    ic.columns = ['Intent', 'Count']

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure(go.Pie(
            labels=ic['Intent'], values=ic['Count'],
            marker_colors=COLORS, hole=0.42,
            textinfo='label+percent+value'
        ))
        fig.update_layout(title='Intent Breakdown', template=PT, height=390,
                          paper_bgcolor='#ffffff')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.bar(ic, x='Count', y='Intent', orientation='h',
                     color='Intent', color_discrete_sequence=COLORS,
                     text='Count', title='Intent Count (Sorted)',
                     template=PT)
        fig.update_traces(textposition='outside')
        fig.update_layout(height=390, showlegend=False,
                          paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb',
                          yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Sample Data</div>", unsafe_allow_html=True)
    st.dataframe(fdf[['text','intent','food_item','location','time']].sample(min(10,len(fdf))).reset_index(drop=True),
                 use_container_width=True)

# ── Tab 2: Food & Location ────────────────────────────────────────────────────
with tab2:
    st.markdown("<div class='section-header'>Food Item Popularity</div>", unsafe_allow_html=True)
    fc = fdf['food_item'].value_counts().reset_index()
    fc.columns = ['Food Item', 'Count']
    lc = fdf['location'].value_counts().reset_index()
    lc.columns = ['Location', 'Count']

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(fc, x='Food Item', y='Count', color='Food Item',
                     color_discrete_sequence=COLORS, text='Count',
                     title='Food Item Frequency', template=PT)
        fig.update_traces(textposition='outside')
        fig.update_layout(height=390, showlegend=False,
                          paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = go.Figure(go.Pie(
            labels=fc['Food Item'], values=fc['Count'],
            marker_colors=COLORS, hole=0.42, textinfo='label+percent'
        ))
        fig.update_layout(title='Food Item Share', template=PT, height=390,
                          paper_bgcolor='#ffffff')
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Location Analysis</div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(lc, x='Location', y='Count', color='Location',
                     color_discrete_sequence=COLORS, text='Count',
                     title='Call Volume by Location', template=PT)
        fig.update_traces(textposition='outside')
        fig.update_layout(height=380, showlegend=False,
                          paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        # Food × Location
        fl = fdf.groupby(['location','food_item']).size().reset_index(name='count')
        fig = px.bar(fl, x='location', y='count', color='food_item',
                     barmode='group', color_discrete_sequence=COLORS,
                     title='Food Orders by Location', template=PT)
        fig.update_layout(height=380, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)

# ── Tab 3: Time ───────────────────────────────────────────────────────────────
with tab3:
    st.markdown("<div class='section-header'>Call Volume by Time Slot</div>", unsafe_allow_html=True)
    tc = fdf['time'].value_counts().reset_index()
    tc.columns = ['Time', 'Count']
    tc = tc.sort_values('Time')

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(tc, x='Time', y='Count', color='Time',
                     color_discrete_sequence=COLORS, text='Count',
                     title='Calls per Time Slot', template=PT)
        fig.update_traces(textposition='outside')
        fig.update_layout(height=390, showlegend=False,
                          paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        ti = fdf.groupby(['time','intent']).size().reset_index(name='count')
        fig = px.line(ti, x='time', y='count', color='intent',
                      color_discrete_map=INTENT_PALETTE,
                      markers=True, title='Intent Trend by Time',
                      template=PT)
        fig.update_layout(height=390, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Time × Intent Heatmap</div>", unsafe_allow_html=True)
    pivot = fdf.groupby(['time','intent']).size().unstack(fill_value=0)
    fig = px.imshow(pivot, text_auto=True, color_continuous_scale='Blues',
                    title='Heatmap: Time × Intent', template=PT)
    fig.update_layout(height=380, paper_bgcolor='#ffffff')
    st.plotly_chart(fig, use_container_width=True)

# ── Tab 4: Cross Analysis ─────────────────────────────────────────────────────
with tab4:
    st.markdown("<div class='section-header'>Intent × Location</div>", unsafe_allow_html=True)
    il = fdf.groupby(['location','intent']).size().reset_index(name='count')
    fig = px.bar(il, x='location', y='count', color='intent',
                 barmode='group', color_discrete_map=INTENT_PALETTE,
                 text='count', title='Intent Distribution by Location', template=PT)
    fig.update_traces(textposition='outside')
    fig.update_layout(height=440, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Food Item × Intent (Stacked)</div>", unsafe_allow_html=True)
    fi = fdf.groupby(['food_item','intent']).size().reset_index(name='count')
    fig = px.bar(fi, x='food_item', y='count', color='intent',
                 barmode='stack', color_discrete_map=INTENT_PALETTE,
                 title='Intent Breakdown per Food Item', template=PT)
    fig.update_layout(height=420, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Location × Intent Heatmap</div>", unsafe_allow_html=True)
    pivot2 = fdf.groupby(['location','intent']).size().unstack(fill_value=0)
    fig = px.imshow(pivot2, text_auto=True, color_continuous_scale='Purples',
                    title='Location × Intent Heatmap', template=PT)
    fig.update_layout(height=380, paper_bgcolor='#ffffff')
    st.plotly_chart(fig, use_container_width=True)

# ── Tab 5: Text Analysis ──────────────────────────────────────────────────────
with tab5:
    st.markdown("<div class='section-header'>Text & Word Count by Intent</div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        fig = px.box(fdf, x='intent', y='text_length', color='intent',
                     color_discrete_map=INTENT_PALETTE,
                     title='Text Length (chars) by Intent', template=PT)
        fig.update_layout(height=400, showlegend=False,
                          paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.histogram(fdf, x='word_count', color='intent',
                           nbins=15, barmode='overlay', opacity=0.7,
                           color_discrete_map=INTENT_PALETTE,
                           title='Word Count Distribution by Intent', template=PT)
        fig.update_layout(height=400, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Average Text Stats per Intent</div>", unsafe_allow_html=True)
    text_stats = fdf.groupby('intent')[['text_length','word_count']].mean().round(2).reset_index()
    text_stats.columns = ['Intent', 'Avg Char Length', 'Avg Word Count']
    st.dataframe(text_stats, use_container_width=True)

    st.markdown("<div class='section-header'>Word Count by Location</div>", unsafe_allow_html=True)
    fig = px.violin(fdf, x='location', y='word_count', color='location',
                    box=True, color_discrete_sequence=COLORS,
                    title='Word Count Distribution by Location', template=PT)
    fig.update_layout(height=400, showlegend=False,
                      paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
    st.plotly_chart(fig, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#9ca3af; font-size:0.8rem;'>"
    "Built with ❤️ using Streamlit & Plotly | AI Calling Agent EDA | Portfolio Project"
    "</p>",
    unsafe_allow_html=True
)
