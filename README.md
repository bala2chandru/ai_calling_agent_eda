# 📞 AI Calling Agent — EDA Dashboard

End-to-end Exploratory Data Analysis on an AI Calling Agent dataset with 1,200 call records across 6 intent categories.

## 📊 Dataset
- **Rows:** 1,200 | **Columns:** 5
- **Features:** text, intent, time, food_item, location
- **Intents:** greeting, order, query, reservation, cancel, complaint
- **Food Items:** sandwich, burger, pasta, biryani, pizza
- **Locations:** city center, main road, downtown, near mall

## 🔍 Analysis Sections
- Intent distribution (pie + bar)
- Food item popularity
- Location-wise call volume
- Time-based call patterns & heatmap
- Intent × Location cross analysis
- Food Item × Intent stacked analysis
- Text length & word count analysis

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 🛠️ Tech Stack
Python · Pandas · NumPy · Plotly · Matplotlib · Seaborn · Streamlit

## 👤 Author
[bala2chandru](https://github.com/bala2chandru)
