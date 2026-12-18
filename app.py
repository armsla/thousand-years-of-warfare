import joblib
import pandas as pd
import streamlit as st
from data.masking import mask

st.title("THOUSAND YEARS OF WARFARE PREDICTOR")
st.write(
    "Describe a war-related event anywhere from year 1000 to 2026 and two models "
    "will estimate when it happened. Encyclopedia-style descriptions are "
    "closest to training data."
)

@st.cache_resource
def load_models():
    return (joblib.load("model/artifacts/ridge.joblib"),
            joblib.load("model/artifacts/logreg.joblib"))

ridge, logreg = load_models()

EXAMPLES = {
    "Grunwald, 1410": (
        "A royal army allied with the grand duchy fought a crusader order in "
        "a large battle. The order's grand master was killed and its army was "
        "destroyed after hours of clashing swords. "
    ),
    "Vienna, 1848": (
        "Students and workers put up barricades across the capital. Part of the "
        "National Guard joined the insurgents, who seized the arsenal. The "
        "emperor fled the city while a committee demanded a constitution and "
        "the abolition of feudal dues."
    ),
    "Stalingrad, 1942-43": (
        "German forces attacked an industrial city on the Volga. After months "
        "of street fighting, a Soviet counteroffensive surrounded the German "
        "Sixth Army, which surrendered."
    ),
}

def use_example(example):
    st.session_state["text"] = example

st.write("Try an example based on real events:")
for col, (name, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    col.button(name, on_click=use_example, args=(example,))

text = st.text_area("Event description", height=180, key="text")

if st.button("Predict year", type="primary"):
    if not text.strip():
        st.warning("Enter a description first.")
    else:
        masked = mask(text)
        ridge_year = ridge["model"].predict(ridge["vec"].transform([masked]))[0]
        proba = logreg["model"].predict_proba(logreg["vec"].transform([masked]))[0]

        col1, col2 = st.columns(2)
        col1.metric("Ridge", f"{ridge_year:.0f}")
        col2.metric("Logistic Regression", f"{proba @ logreg['mids']:.0f}")

        bins = logreg["bins"]
        top = proba.argmax()
        st.write(
            f"Most likely period: **{bins[top]}-{bins[top + 1]}** "
            f"({proba[top]:.0%} probability)"
        )
        st.caption(
            "The Logistic Regression year is an average over all periods, so it "
            "can fall outside the most likely one when the model is unsure."
        )

        st.subheader("Logistic Regression: probability per period")
        chart = pd.DataFrame({
            "Period": [f"{a}-{b}" for a, b in zip(bins, bins[1:])],
            "Probability": proba,
        })
        st.bar_chart(chart, x="Period", y="Probability")

        st.caption("Years and centuries in your text are hidden from the models.")

st.caption("[Code and details on GitHub](https://github.com/armsla/thousand-years-of-warfare)")