# classify untagged comments script 
# sorts into positive, curriculum, pd, student tools, teaching tools, website/ux, and international


import pandas as pd 
import numpy as np
import nltk
from textblob import TextBlob
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression 
from sklearn.utils.class_weight import compute_class_weight 
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, classification_report, roc_auc_score
from sklearn.utils import resample
import re
import os


# Read in training data
file_path = "training_data.csv"

if os.path.exists(file_path):
    try:
        df = pd.read_csv(file_path)
        df.columns = df.columns.str.strip()
        df = df.fillna(0)
        print("✅ Training file loaded successfully. Shape:", df.shape)
    except Exception as e:
        print(f"❌ Error loading file: {e}")
else:
    print(F"❌ File {file_path} not found. Please check the file path and try again.")


###
# positive sentiment model 
###
nltk.download('vader_lexicon')
sia = SentimentIntensityAnalyzer()
res = {}


#run vader numbers
for i, row in df.iterrows():
    text = row['comment']  
    res[i] = sia.polarity_scores(text)  
vaders = pd.DataFrame(res).T
df['vader_sentiment'] = df.index.map(lambda i: res[i]['compound'])
res = {}

#run textblob results
for i, row in df.iterrows():
    text = row['comment']
    blob = TextBlob(text)
    res[i] = blob.sentiment


wordblobresults = pd.DataFrame(res).T
df['textblob_sentiment'] = df.index.map(lambda i: res[i].polarity)
df['Positive Comment'] = df['Positive Comment'].fillna(0)
df['vader_sentiment'] = df['vader_sentiment'].fillna(0)

df['vader_label'] = df['vader_sentiment'].apply(lambda x: 1 if x > 0.41 else 0)
#threshold should be set at 0.41 for textblob

y_true = df['Positive Comment']
y_pred = df['vader_label']

df['Positive Comment'] = df['Positive Comment'].fillna(0)
df['textblob_sentiment'] = df['textblob_sentiment'].fillna(0)

df['textblob_label'] = df['textblob_sentiment'].apply(lambda x: 1 if x > 0.25 else 0)
#threshold should be set at 0.25 for textblob

y_true = df['Positive Comment']
y_pred = df['textblob_label']

analyzer = SentimentIntensityAnalyzer()

df['vader_compound'] = df['comment'].apply(lambda x: analyzer.polarity_scores(str(x))['compound'])
df['textblob_polarity'] = df['comment'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)

y_true = df['Positive Comment'].values

# Individual model predictions
vader_pred = (df['vader_compound'] > 0.45).astype(int)
textblob_pred = (df['textblob_polarity'] > 0.25).astype(int)

# Combined: positive only if BOTH say positive
combined_pred = ((vader_pred == 1) & (textblob_pred == 1)).astype(int)

acc = accuracy_score(y_true, combined_pred)
f1 = f1_score(y_true, combined_pred)
train_df, test_df = train_test_split(df, test_size=0.15, random_state=42, stratify=df['Positive Comment'])
vader_thresh = 0.41
textblob_thresh = 0.25
test_vader = test_df['vader_compound'].values
test_blob = test_df['textblob_polarity'].values
y_test = test_df['Positive Comment'].values

combined_pred = ((test_vader > vader_thresh) & (test_blob > textblob_thresh)).astype(int)

acc = accuracy_score(y_test, combined_pred)
f1 = f1_score(y_test, combined_pred)

X = df['comment']
y = df['Curriculum content']

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

vectorizer_curriculum = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000)
X_train_vec = vectorizer_curriculum.fit_transform(X_train)
X_test_vec = vectorizer_curriculum.transform(X_test)

log_model_curr = LogisticRegression(solver='liblinear', class_weight='balanced')
log_model_curr.fit(X_train_vec, y_train)

y_pred = log_model_curr.predict(X_test_vec)

################
#curriculum model
X = df['comment']
y = df['Curriculum content']

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

vectorizer_curriculum = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000)
X_train_vec = vectorizer_curriculum.fit_transform(X_train)
X_test_vec = vectorizer_curriculum.transform(X_test)

#log regression curriculum
log_model_curr = LogisticRegression(solver='liblinear', class_weight='balanced')
log_model_curr.fit(X_train_vec, y_train)

y_pred = log_model_curr.predict(X_test_vec)

#pd model#

# Combine PD columns
df['PD_related'] = ((df['PD for teachers'] == 1) | (df['Other - PD'] == 1)).astype(int)

X_pd = df['comment']
y_pd = df['PD_related']

X_train_pd, X_test_pd, y_train_pd, y_test_pd = train_test_split(
    X_pd, y_pd, test_size=0.2, random_state=42, stratify=y_pd
)
vectorizer_pd = TfidfVectorizer(max_features=5000)
X_train_vec_pd = vectorizer_pd.fit_transform(X_train_pd)
X_test_vec_pd = vectorizer_pd.transform(X_test_pd)

X_train_dense_pd = X_train_vec_pd.toarray()
X_test_dense_pd = X_test_vec_pd.toarray()

class_weights_array = compute_class_weight(class_weight='balanced',
                                           classes=np.unique(y_train_pd),
                                           y=y_train_pd)
class_weights_pd = {0: class_weights_array[0], 1: class_weights_array[1]}


log_model_pd = LogisticRegression(
    penalty='l1',
    solver='liblinear',  
    class_weight={0: 1.0, 1: 8.0},  #weighted towards PD related, not many train comments 
    max_iter=1000
)

log_model_pd.fit(X_train_vec_pd, y_train_pd)
y_pred_log = log_model_pd.predict(X_test_vec_pd)

#student tools model#

df['Tools_related'] = ((df['Differentiation: More support for different student abilities and skill levels'] == 1) | 
                       (df['Other - Student-facing tools and content (incl. videos)'] == 1)).astype(int)

X_tools = df['comment'].astype(str)
y_tools = df['Tools_related']

X_train_tools, X_test_tools, y_train_tools, y_test_tools = train_test_split(
    X_tools, y_tools, test_size=0.2, random_state=42, stratify=y_tools
)

train_df_tools = pd.DataFrame({'text': X_train_tools, 'label': y_train_tools})

majority = train_df_tools[train_df_tools['label'] == 0]
minority = train_df_tools[train_df_tools['label'] == 1]

minority_upsampled = resample(minority,
                              replace=True,
                              n_samples=len(majority),
                              random_state=42)

balanced_df_tools = pd.concat([majority, minority_upsampled]).sample(frac=1, random_state=42)

X_train_bal_tools = balanced_df_tools['text']
y_train_bal = balanced_df_tools['label']

vectorizer_tools = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1,2))
X_train_vec_tools = vectorizer_tools.fit_transform(X_train_bal_tools)
X_test_vec_tools = vectorizer_tools.transform(X_test_tools)
#log regression student tools
log_model_tools = LogisticRegression(
    penalty='l1',
    solver='liblinear',
    class_weight={0: 1.0, 1: 5.0},
    max_iter=1000
)


log_model_tools.fit(X_train_vec_tools, y_train_bal)
y_pred_log = log_model_tools.predict(X_test_vec_tools)
y_prob_log = log_model_tools.predict_proba(X_test_vec_tools)[:, 1]

#teaching tools model
df['teaching_tools'] = (
    df["Assessing student learning, grading and giving feedback"].fillna(0).astype(bool) |
    df["Integration with LMS"].fillna(0).astype(bool) |
    df["Resources to support teachers in tool  (e.g. lesson plans, curriculum resources, standards)"].fillna(0).astype(bool) |
    df["Track student progress/assign coursework/keep students on track"].fillna(0).astype(bool) |
    df["Other - Teaching tools"].fillna(0).astype(bool)
).astype(int)

X_tt = df['comment'].astype(str)
y_tt = df['teaching_tools']

X_train_tt, X_test_tt, y_train_tt, y_test_tt = train_test_split(
    X_tt, y_tt, stratify=y_tt, test_size=0.2, random_state=42
)

train_df_tt = pd.DataFrame({'text': X_train_tt, 'label': y_train_tt})
majority = train_df_tt[train_df_tt['label'] == 0]
minority = train_df_tt[train_df_tt['label'] == 1]

minority_upsampled = resample(
    minority,
    replace=True,
    n_samples=len(majority),
    random_state=42
)

balanced_df_tt = pd.concat([majority, minority_upsampled]).sample(frac=1, random_state=42)
X_train_bal_tt = balanced_df_tt['text']
y_train_bal_tt = balanced_df_tt['label']

vectorizer_tt = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000)
X_train_vec_tt = vectorizer_tt.fit_transform(X_train_bal_tt)
X_test_vec_tt = vectorizer_tt.transform(X_test_tt)

#log regression teaching tools
log_model_tt = LogisticRegression(
    class_weight={0: 1.0, 1: 1.5},  # You can tune this!
    solver='liblinear',
    max_iter=1000
)
log_model_tt.fit(X_train_vec_tt, y_train_bal_tt)

#website/ux
df['website_ux'] = (
    df["Fix bugs or improve website performance"].fillna(False).astype(bool) |
    df["Navigating or finding things on the website"].fillna(False).astype(bool) |
    df["Sign-in & section set-up"].fillna(False).astype(bool) |
    df["Other - Website/ UX / HOC"].fillna(False).astype(bool)
).astype(int)
X_ux = df['comment'].astype(str)
y_ux = df['website_ux']

X_train_ux, X_test_ux, y_train_ux, y_test_ux = train_test_split(
    X_ux, y_ux, stratify=y_ux, test_size=0.2, random_state=42
)

train_df_ux = pd.DataFrame({'text': X_train_ux, 'label': y_train_ux})
majority = train_df_ux[train_df_ux['label'] == 0]
minority = train_df_ux[train_df_ux['label'] == 1]
minority_upsampled = resample(minority, replace=True, n_samples=len(majority), random_state=42)
balanced_df_ux = pd.concat([majority, minority_upsampled]).sample(frac=1, random_state=42)

X_train_bal_ux = balanced_df_ux['text']
y_train_bal_ux = balanced_df_ux['label']

vectorizer_ux = TfidfVectorizer(ngram_range=(1, 3), max_features=10000, min_df=2)

X_train_vec_ux = vectorizer_ux.fit_transform(X_train_bal_ux)
X_test_vec_ux = vectorizer_ux.transform(X_test_ux)
# log regression website
log_model_ux = LogisticRegression(
    class_weight={0: 1.0, 1: 1.5},
    penalty='l2',
    solver='liblinear',
    max_iter=1000
)
log_model_ux.fit(X_train_vec_ux, y_train_bal_ux)



# international model 

df['international_language'] = df["International/Language settings"].fillna(0).astype(bool).astype(int)

X_lang = df['comment'].astype(str)
y_lang = df["International/Language settings"].fillna(0).astype(int)


# function to detect true international language context
def is_true_language_context(text):
    text = text.lower()
    programming_terms = ['python', 'c++', 'programming language', 'programming languages', 'coding language', 'java', 'javascript']
    
    if any(term in text for term in programming_terms):
        return 0  # Override if programming terms are found

# keywords the international model looks for
    if re.search(r'\b(spanish|bilingual|ESL|dual language|language)\b', text, re.I):
        return 1

    return 0

df['lang_keyword'] = df['comment'].apply(is_true_language_context)

X = df[['comment', 'lang_keyword']]
y = df['International/Language settings'].fillna(0).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

maj = pd.DataFrame({'text': X_train['comment'], 'label': y_train})
maj = maj[maj['label'] == 0]
min_ = maj.copy()
min_['label'] = 1
min_['text'] = df[df['International/Language settings'] == 1]['comment'].sample(len(maj), replace=True, random_state=42).values
train_df_bal = pd.concat([maj, min_]).sample(frac=1, random_state=42)

train_df_bal = train_df_bal.dropna(subset=['text'])
train_df_bal = train_df_bal[train_df_bal['text'].str.strip() != '']
train_df_bal['text'] = train_df_bal['text'].str.strip().str.lower()

vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_vec = vectorizer.fit_transform(train_df_bal['text'])
X_test_vec = vectorizer.transform(X_test['comment'].fillna("").str.strip().str.lower())

lang_keyword_train = df.loc[train_df_bal.index, 'lang_keyword'].values.reshape(-1, 1)
lang_keyword_test = df.loc[X_test.index, 'lang_keyword'].values.reshape(-1, 1)
X_train_combined = hstack([X_train_vec, lang_keyword_train])
X_test_combined = hstack([X_test_vec, lang_keyword_test])

#random forest model
model_rf = RandomForestClassifier(class_weight='balanced', random_state=42)
model_rf.fit(X_train_combined, train_df_bal['label'])

lang_probs = model_rf.predict_proba(X_test_combined)[:, 1]




## classify untagged comments ##

print("starting classifaction")
# Initialize once
vader = SentimentIntensityAnalyzer()

# Thresholds for model decision
thresholds = {
    'curriculum': 0.5,
    'pd': 0.5,
    'tools': 0.85,
    'website_ux': 0.5,
    'teaching': 0.6,
    'international': 0.12
}

vader_thresh = 0.41
textblob_thresh = 0.25

def classify_comments_from_csv(input_path, output_path):
    df = pd.read_csv(input_path)

    results = {
        'curriculum': [], 'curriculum_conf': [],
        'pd': [], 'pd_conf': [],
        'student tools': [], 'student_tools_conf': [],
        'website_ux': [], 'website_ux_conf': [],
        'international': [], 'international_conf': [],
        'teaching': [], 'teaching_conf': [],
        'positive': [], 'positive_conf': []
    }

    # Programming-related terms to exclude from international
    programming_terms = ['python', 'c++', 'programming language', 'programming languages', 'coding language', 'java', 'javascript']

    for sentence in df['comment'].fillna('').astype(str):
        sentence_clean = sentence.strip().lower()

        # Curriculum
        vec_curr = vectorizer_curriculum.transform([sentence])
        prob_curr = log_model_curr.predict_proba(vec_curr)[0][1]
        pred_curr = int(prob_curr >= thresholds['curriculum'])

        # PD
        vec_pd = vectorizer_pd.transform([sentence])
        prob_pd = log_model_pd.predict_proba(vec_pd)[0][1]
        pred_pd = int(prob_pd >= thresholds['pd'])

        # Tools
        vec_tools = vectorizer_tools.transform([sentence])
        prob_tools = log_model_tools.predict_proba(vec_tools)[0][1]
        pred_tools = int(prob_tools >= thresholds['tools'])

        # Website/UX
        vec_ux = vectorizer_ux.transform([sentence])
        prob_ux = log_model_ux.predict_proba(vec_ux)[0][1]
        pred_ux = int(prob_ux >= thresholds['website_ux'])

        # Positivity
        vader_score = vader.polarity_scores(sentence)['compound']
        blob_score = TextBlob(sentence).sentiment.polarity
        pred_pos = int(vader_score > vader_thresh and blob_score > textblob_thresh)
        avg_pos_conf = (vader_score + blob_score) / 2

        # International w/ Override for programming terms
        if any(term in sentence_clean for term in programming_terms):
            prob_intl = 0.0
            pred_intl = 0
        else:
            lang_keyword_val = int(bool(re.search(r'spanish|bilingual|ESL|dual language|language', sentence, re.I)))
            vec_lang_text = vectorizer.transform([sentence_clean])
            lang_keyword_sparse = csr_matrix([[lang_keyword_val]])
            lang_features = hstack([vec_lang_text, lang_keyword_sparse])
            prob_intl = model_rf.predict_proba(lang_features)[0][1]
            pred_intl = int(prob_intl >= thresholds['international'])

        # Teaching Tools
        vec_tt = vectorizer_tt.transform([sentence])
        prob_tt = log_model_tt.predict_proba(vec_tt)[0][1]
        pred_tt = int(prob_tt >= thresholds['teaching'])

        # Store all predictions and confidences
        results['curriculum'].append(pred_curr)
        results['curriculum_conf'].append(round(prob_curr, 3))

        results['pd'].append(pred_pd)
        results['pd_conf'].append(round(prob_pd, 3))

        results['student tools'].append(pred_tools)
        results['student_tools_conf'].append(round(prob_tools, 3))

        results['website_ux'].append(pred_ux)
        results['website_ux_conf'].append(round(prob_ux, 3))

        results['international'].append(pred_intl)
        results['international_conf'].append(round(prob_intl, 3))

        results['teaching'].append(pred_tt)
        results['teaching_conf'].append(round(prob_tt, 3))

        results['positive'].append(pred_pos)
        results['positive_conf'].append(round(avg_pos_conf, 3))

    for col in results:
        df[col] = results[col]

    df.to_csv(output_path, index=False)
    print(f"✅ Done! Output saved to: {output_path}")

#untagged comment input and tagged comments output
classify_comments_from_csv(
    "untagged_comments.csv",
    "classified_comments_output.csv"
)