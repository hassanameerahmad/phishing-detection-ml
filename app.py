# ---------------------------------------------------------------
# Phishing Website Detector (Module 6 demo app)
# Run with:  streamlit run app.py
# Needs in the same folder: phishing_model.joblib (made by the notebook)
# ---------------------------------------------------------------
import joblib                       # loads the saved model file
import pandas as pd                 # small tables
import streamlit as st              # the web app framework
import xgboost as xgb               # used to explain a single prediction

# Page title and icon shown in the browser tab
st.set_page_config(page_title="Phishing Website Detector", page_icon="🛡️")

# Load the saved model bundle once (cached so the app stays fast)
@st.cache_resource
def load_bundle():
    return joblib.load("phishing_model.joblib")

bundle = load_bundle()                      # the saved file from the notebook
model = bundle["model"]                     # the trained XGBoost model
features = bundle["features"]               # the 30 feature names in the right order
defaults = bundle["defaults"]               # the most common value of each feature
values = bundle["values"]                   # the allowed values of each feature
top_features = bundle["top_features"]       # the 8 most important features (by SHAP)
examples = bundle["examples"]               # two ready-made example websites

# How the values -1, 0, 1 are shown on screen
LABELS = {-1: "-1  (phishing-like)", 0: "0  (suspicious)", 1: "1  (legitimate-like)"}

# A short plain-English meaning for each feature
DESCRIPTIONS = {
    "having_ip_address": "URL uses an IP address instead of a name",
    "url_length": "length of the URL",
    "shortining_service": "URL shortening service used",
    "having_at_symbol": "'@' symbol inside the URL",
    "double_slash_redirecting": "'//' redirect inside the URL",
    "prefix_suffix": "'-' inside the domain name",
    "having_sub_domain": "number of sub-domains",
    "sslfinal_state": "HTTPS / SSL certificate status",
    "domain_registration_length": "how long the domain is registered for",
    "favicon": "site icon loaded from another domain",
    "port": "unusual port used",
    "https_token": "word 'https' inside the domain name",
    "request_url": "images/objects loaded from other domains",
    "url_of_anchor": "page links point to other domains",
    "links_in_tags": "links in script/meta tags go to other domains",
    "sfh": "where the page's forms are sent",
    "submitting_to_email": "form submits to an email address",
    "abnormal_url": "host name missing from the URL",
    "redirect": "number of redirects",
    "on_mouseover": "status bar changes on mouse-over",
    "rightclick": "right-click is disabled",
    "popupwindow": "pop-up window asks for information",
    "iframe": "hidden iframe used",
    "age_of_domain": "age of the domain",
    "dnsrecord": "DNS record exists",
    "web_traffic": "popularity (traffic) of the site",
    "page_rank": "PageRank of the site",
    "google_index": "site is indexed by Google",
    "links_pointing_to_page": "number of links pointing to the page",
    "statistical_report": "matches reported phishing domains/IPs",
}

# Title and short instructions
st.title("🛡️ Phishing Website Detector")
st.caption("Group 9 · Information Security Lab · XGBoost model trained on the UCI Phishing Websites dataset")
st.write("Choose the website's warning signs, then press **Check website**. "
         "Values: **-1** = phishing-like, **0** = suspicious, **1** = legitimate-like.")

# Let the user start from the average website or from a ready-made example
start = st.selectbox("Start from", ["Average website (defaults)"] + list(examples.keys()))
base = defaults if start.startswith("Average") else examples[start]

# One drop-down box for one feature
def feature_input(name):
    options = values[name]                                           # allowed values for this feature
    index = options.index(base[name]) if base[name] in options else 0   # pre-select the starting value
    return st.selectbox(f"{name}: {DESCRIPTIONS.get(name, '')}", options, index=index,
                        format_func=lambda v: LABELS[v], key=f"{start}_{name}")

# The 8 most important features are shown first
st.subheader("Main signs (the 8 most important features)")
chosen = {}
for name in top_features:
    chosen[name] = feature_input(name)

# The remaining features are hidden in an expander
with st.expander("Other features (optional)"):
    for name in features:
        if name not in top_features:
            chosen[name] = feature_input(name)

# When the button is pressed, predict and explain
if st.button("Check website", type="primary"):
    row = pd.DataFrame([[chosen[f] for f in features]], columns=features)   # one-row table in the right order
    prob = float(model.predict_proba(row)[0, 1])                            # probability of phishing

    if prob >= 0.5:                                                         # phishing verdict
        st.error(f"⚠️ Likely PHISHING ({prob:.1%} phishing probability)")
    else:                                                                   # legitimate verdict
        st.success(f"✅ Likely LEGITIMATE ({1 - prob:.1%} legitimate probability)")
    st.progress(min(max(prob, 0.0), 1.0))                                   # bar showing the phishing probability

    # Explain this one prediction: how much each feature pushed the result
    contribs = model.get_booster().predict(xgb.DMatrix(row), pred_contribs=True)[0][:-1]
    why = pd.DataFrame({"feature": features, "value": row.iloc[0].values, "push": contribs})
    why["pushes the result"] = why["push"].apply(lambda v: "towards PHISHING" if v > 0 else "towards LEGITIMATE")
    why = why.reindex(why["push"].abs().sort_values(ascending=False).index).head(5)
    st.subheader("Top 5 reasons")
    st.dataframe(why[["feature", "value", "pushes the result"]].reset_index(drop=True), hide_index=True)

# Honest note about the limits of the demo
st.caption("Demo only: the model reads 30 pre-extracted features (UCI dataset, 2015), not a pasted URL. "
           "Do not use it as a real security tool.")
