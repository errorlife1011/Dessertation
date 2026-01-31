from src.preprocessing import load_and_clean_data, create_session_level_data
from src.features import create_user_features
from src.models import create_churn_label, train_logistic_regression, train_decision_tree

# Load & preprocess
df = load_and_clean_data("data/raw/ecommerce_clickstream_transactions.csv")
session_df = create_session_level_data(df)

# Feature engineering
user_df = create_user_features(session_df)

# Churn labeling
user_df = create_churn_label(user_df)

# Prepare data
X = user_df.drop(columns=['UserID', 'churn'])
y = user_df['churn']

# Train models
lr_results = train_logistic_regression(X, y)
dt_results = train_decision_tree(X, y)

print("Logistic Regression:", lr_results)
print("Decision Tree:", dt_results)
